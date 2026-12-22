"""FastAPI backend for the live web table.

Serves the single-page table UI and streams a game over a WebSocket. The game loop is
synchronous (and an LLM seat can block on the network), so it runs in a background
thread and pushes events onto an asyncio queue that the socket drains. The browser
renders the table from those events.

    uvicorn pokersim.server:app --reload
    # then open http://localhost:8000

Not imported by the rest of the package, so FastAPI stays an optional extra.
"""

from __future__ import annotations

import asyncio
import os
import queue
import random
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .agents import LLMSeat, ToolCallingSeat
from .agents.llm import PROVIDERS, LLMClient, LLMConfig
from .chat import TableChat
from .commentary import LLMCommentator, TemplateCommentator
from .live import HUMAN, equity_seats, iter_session, parse_config, personas_payload
from .memory import TableMemory
from .personas import get
from .seats import HumanSeat

app = FastAPI(title="pokersim")

# Each session holds a thread and may call a model, so the number at once is capped.
MAX_SESSIONS = int(os.environ.get("POKERSIM_MAX_SESSIONS", "20"))
_session_slots = threading.BoundedSemaphore(MAX_SESSIONS)
_WEB = Path(__file__).resolve().parent.parent / "web"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_WEB / "index.html")


@app.get("/personas")
def personas() -> dict:
    return personas_payload()


# A few good free-tier hosted models, offered when the matching API key is present.
_HOSTED_MODELS = {
    "groq": ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"],
    "gemini": ["gemini-2.0-flash", "gemini-1.5-flash"],
    "cerebras": ["llama-3.3-70b", "llama3.1-8b"],
    "openrouter": ["meta-llama/llama-3.1-70b-instruct"],
    "together": ["meta-llama/Llama-3.3-70B-Instruct-Turbo"],
}


@app.get("/health")
def health() -> dict:
    """Report available engines: a local Ollama server and any hosted providers whose
    API key is set in the environment (e.g. GROQ_API_KEY for Groq's free tier)."""
    import json
    import urllib.request

    ollama, models = False, []
    try:
        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=1.5) as r:
            data = json.loads(r.read())
        ollama, models = True, [m["name"] for m in data.get("models", [])]
    except Exception:
        pass

    hosted = {}
    for provider, offered in _HOSTED_MODELS.items():
        if os.environ.get(f"{provider.upper()}_API_KEY"):
            hosted[provider] = offered
    return {"ollama": ollama, "models": models, "hosted": hosted}


def _check_spec(spec: str, *, allow_react: bool) -> None:
    """Accept only the engines the page offers: the free equity bots, a local Ollama
    model, or one of the hosted models above whose API key is set. Anything else
    (another provider, an arbitrary model id) is refused before a seat is built."""
    if allow_react and spec.startswith("react:"):
        spec = spec[len("react:"):]
    provider, _, model = spec.partition(":")
    if provider == "ollama" and model:
        return
    if model in _HOSTED_MODELS.get(provider, ()) and os.environ.get(f"{provider.upper()}_API_KEY"):
        return
    raise ValueError(f"engine not available: {spec}")


def check_engines(cfg: dict) -> None:
    """Raise ValueError unless the session's engine and commentary are on offer."""
    if cfg["engine"] != "eq":
        _check_spec(cfg["engine"], allow_react=True)
    if cfg["commentary"] not in ("", "template"):
        _check_spec(cfg["commentary"], allow_react=False)


_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def origin_allowed(origin: str | None, server_port: int | None) -> bool:
    """Cross-site WebSocket check. Browsers always send Origin on a WebSocket upgrade,
    so a page on another site gets refused; clients that send none (scripts, tests)
    are allowed. By default only this server's own localhost page is accepted; set
    POKERSIM_ALLOWED_ORIGINS (comma-separated, e.g. https://example.com) to add more."""
    if not origin:
        return True
    extra = {o.strip().rstrip("/") for o in os.environ.get("POKERSIM_ALLOWED_ORIGINS", "").split(",")}
    if origin.rstrip("/") in extra - {""}:
        return True
    try:
        u = urlsplit(origin)
        port = u.port or {"http": 80, "https": 443}.get(u.scheme)
    except ValueError:
        return False
    return u.scheme in ("http", "https") and u.hostname in _LOCAL_HOSTS and port == server_port


def _build_seats(persona_keys, engine, memory, chat):
    if engine == "eq":
        return equity_seats(persona_keys, memory)
    seats = []
    for i, key in enumerate(persona_keys):
        p = get(key)
        rng = random.Random(i + 1)
        # "react:PROVIDER:MODEL" runs the tool-calling agent; "PROVIDER:MODEL" the plain one.
        spec = engine
        react = spec.startswith("react:")
        if react:
            spec = spec[len("react:"):]
        provider, _, model = spec.partition(":")
        cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS.get(provider, ""),
                        api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
        if react:
            seats.append(ToolCallingSeat(p.name, LLMClient(cfg), persona=p.prompt,
                                         iters=250, memory=memory, rng=rng))
        else:
            # Sharing `memory` and `chat` lets agents read opponents and both hear and
            # speak table talk, so the persuasive personas actually interact.
            seats.append(LLMSeat(p.name, LLMClient(cfg), persona=p.prompt, iters=250,
                                 memory=memory, chat=chat, rng=rng))
    return seats


def _build_commentator(spec: str):
    if not spec or spec == "template":
        return TemplateCommentator()
    provider, _, model = spec.partition(":")
    cfg = LLMConfig(model=model or "llama3.1", base_url=PROVIDERS.get(provider, ""),
                    api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=60)
    return LLMCommentator(LLMClient(cfg), persona="You love a big bluff and a cooler.")


def _wait_for_human(human_actions: queue.Queue, stop: threading.Event) -> dict | None:
    """Block (in the game thread) until the browser sends a move, or the session stops."""
    while not stop.is_set():
        try:
            return human_actions.get(timeout=0.5)
        except queue.Empty:
            continue
    return None


def _drain(human_actions: queue.Queue) -> None:
    """Throw away clicks sent while it wasn't the human's turn, so a stale or
    double-clicked move can't answer the next prompt."""
    while True:
        try:
            human_actions.get_nowait()
        except queue.Empty:
            return


def _run_session(cfg: dict, emit, stop, human_actions=None) -> None:
    """Play a session in a worker thread. Always ends the stream: if the game
    fails (an LLM seat's network error, a bad engine spec, …) the browser gets an
    ``error`` event instead of a socket that waits forever for ``__done__``."""
    try:
        _play_session(cfg, emit, stop, human_actions)
    except Exception as exc:  # noqa: BLE001 — report any failure to the client
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        _session_slots.release()    # taken in ws(), just before this thread started
        emit({"type": "__done__"})


def _play_session(cfg: dict, emit, stop, human_actions=None) -> None:
    """Drive the shared session loop (`live.iter_session`) for one socket: forward its
    events, pause between beats so the table is watchable, and feed the human's
    clicks back in when it's their turn."""
    human = bool(cfg.get("human")) and human_actions is not None
    keys = cfg["personas"]
    memory = TableMemory(names=([HUMAN] if human else []) + [get(k).name for k in keys])
    seats = _build_seats(keys, cfg["engine"], memory, TableChat())
    if human:
        seats = [HumanSeat(HUMAN)] + seats
    events = iter_session(seats, stack=cfg["stack"], max_hands=cfg["max_hands"],
                          seed=cfg["seed"], reveal=cfg["reveal"], memory=memory,
                          caster=_build_commentator(cfg["commentary"]),
                          hero=HUMAN if human else None)
    reply = None
    try:
        while not stop.is_set():
            try:
                event = events.send(reply)
            except StopIteration:
                break
            reply = None
            if event["type"] == "your_turn":
                _drain(human_actions)
            emit(event)
            if event["type"] == "your_turn":
                reply = _wait_for_human(human_actions, stop)
                if reply is None:
                    break
            elif event["type"] == "action" and cfg["delay"]:
                time.sleep(cfg["delay"])
            elif event["type"] == "commentary" and cfg["hand_pause"]:
                # Let the result and its commentary land before dealing the next hand.
                time.sleep(cfg["hand_pause"])
    finally:
        events.close()


_parse_config = parse_config  # kept under the old name for callers and tests


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    server = sock.scope.get("server") or (None, None)
    if not origin_allowed(sock.headers.get("origin"), server[1]):
        await sock.close(code=1008)  # refused before the upgrade: a foreign page
        return
    await sock.accept()
    try:
        cfg = _parse_config(sock.query_params)
        check_engines(cfg)
    except ValueError as exc:
        await sock.send_json({"type": "error", "message": str(exc)})
        await sock.close(code=1008)  # policy violation: bad parameters
        return

    if not _session_slots.acquire(blocking=False):
        await sock.send_json({"type": "error", "message": "the server is full, try again in a minute"})
        await sock.close(code=1013)  # try again later
        return

    loop = asyncio.get_running_loop()
    outgoing: asyncio.Queue = asyncio.Queue()
    human_actions: queue.Queue = queue.Queue(maxsize=8)  # thread-safe; browser -> game thread
    stop = threading.Event()                      # tells the game thread to quit

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(outgoing.put_nowait, event)

    threading.Thread(target=_run_session, args=(cfg, emit, stop, human_actions),
                     daemon=True).start()

    async def receive_human_actions():
        # If a human is playing, forward their action clicks to the game thread.
        try:
            while True:
                try:
                    human_actions.put_nowait(await sock.receive_json())
                except queue.Full:
                    pass  # a flood of clicks: only the next prompt's answer matters
                except (ValueError, KeyError):
                    pass  # not JSON, or not text: ignored like any other move that isn't one
        except (WebSocketDisconnect, RuntimeError):
            # The page is gone. The loop below may be waiting for an event that only this
            # player's move would bring, so tell it, or the game would keep its place forever.
            outgoing.put_nowait({"type": "__done__"})

    recv_task = asyncio.create_task(receive_human_actions())
    try:
        while True:
            event = await outgoing.get()
            if event.get("type") == "__done__":
                break
            await sock.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        stop.set()          # browser closed or session ended: stop the game thread
        recv_task.cancel()
