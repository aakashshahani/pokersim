"""FastAPI backend for the live web table.

Serves the single-page table UI and streams a game over a WebSocket. The game loop is
synchronous (and an LLM seat can block on the network), so it runs in a background
thread and pushes events onto an asyncio queue that the socket drains. The browser
renders the table from those events.

    uvicorn pokersim.server:app --reload
    # then open http://localhost:8000

Not imported by the package or the tests, so FastAPI stays an optional extra.
"""

from __future__ import annotations

import asyncio
import os
import queue
import random
import threading
import time
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from .agents import EquitySeat, LLMSeat, ToolCallingSeat
from .agents.llm import LLMClient, LLMConfig, PROVIDERS
from .chat import TableChat
from .coach import TemplateCoach
from .commentary import LLMCommentator, TemplateCommentator
from .memory import TableMemory
from .personas import PERSONAS, blurb, get, looseness
from .seats import HumanSeat
from .stream import play_hand_streaming
from .types import Action, ActionType

app = FastAPI(title="pokersim")
_WEB = Path(__file__).resolve().parent.parent / "web"


@app.get("/")
def index() -> FileResponse:
    return FileResponse(_WEB / "index.html")


@app.get("/personas")
def personas() -> dict:
    return {k: {"name": p.name, "blurb": blurb(k)} for k, p in PERSONAS.items()}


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


def _build_seats(persona_keys, engine, memory, chat):
    seats = []
    for i, key in enumerate(persona_keys):
        p = get(key)
        name = f"{p.name}"
        rng = random.Random(i + 1)
        if engine == "eq":
            seats.append(EquitySeat(name, aggression=p.aggression, looseness=looseness(key),
                                    iters=300, rng=rng, memory=memory))
        else:
            # "react:PROVIDER:MODEL" runs the tool-calling agent; "PROVIDER:MODEL" the plain one.
            spec = engine
            react = spec.startswith("react:")
            if react:
                spec = spec[len("react:"):]
            provider, _, model = spec.partition(":")
            cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS.get(provider, ""),
                            api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
            if react:
                seats.append(ToolCallingSeat(name, LLMClient(cfg), persona=p.prompt,
                                             iters=250, memory=memory, rng=rng))
            else:
                # Sharing `memory` and `chat` lets agents read opponents and both hear and
                # speak table talk, so the persuasive personas actually interact.
                seats.append(LLMSeat(name, LLMClient(cfg), persona=p.prompt, iters=250,
                                     memory=memory, chat=chat, rng=rng))
    return seats


def _build_commentator(spec: str):
    if not spec or spec == "template":
        return TemplateCommentator()
    provider, _, model = spec.partition(":")
    cfg = LLMConfig(model=model or "llama3.1", base_url=PROVIDERS.get(provider, ""),
                    api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=60)
    return LLMCommentator(LLMClient(cfg), persona="You love a big bluff and a cooler.")


def _human_input(emit, human_actions, coach, stop):
    """A HumanSeat input_fn for the web: emit a your-turn event with coach advice, then
    block (in the worker thread) until the browser sends back an action."""
    def input_fn(view):
        advice = coach.advise(view)
        L = view.legal
        emit({"type": "your_turn", "name": view.seat_name, "hole": list(view.hole_cards),
              "to_call": L.to_call, "can_fold": L.can_fold, "can_check_call": L.can_check_call,
              "can_raise": L.can_raise, "min_raise": L.min_raise_to, "max_raise": L.max_raise_to,
              "advice": advice.rationale, "recommended": advice.recommended.type.value})
        while not stop.is_set():
            try:
                msg = human_actions.get(timeout=0.5)
            except queue.Empty:
                continue
            act = _parse_human_action(msg, L)
            if act is not None:
                return act
        return Action(ActionType.CHECK_CALL) if L.can_check_call else Action(ActionType.FOLD)
    return input_fn


def _parse_human_action(msg: dict, legal):
    a = str(msg.get("action", "")).lower()
    if a == "fold" and legal.can_fold:
        return Action(ActionType.FOLD)
    if a == "check_call" and legal.can_check_call:
        return Action(ActionType.CHECK_CALL)
    if a == "raise" and legal.can_raise:
        try:
            amt = int(msg.get("amount", legal.min_raise_to))
        except (TypeError, ValueError):
            amt = legal.min_raise_to
        return Action(ActionType.RAISE, max(legal.min_raise_to, min(legal.max_raise_to, amt)))
    return None


def _run_session(cfg: dict, emit, stop, human_actions=None) -> None:
    """Play a session in a worker thread. Always ends the stream: if the game
    fails (an LLM seat's network error, a bad engine spec, …) the browser gets an
    ``error`` event instead of a socket that waits forever for ``__done__``."""
    try:
        _play_session(cfg, emit, stop, human_actions)
    except Exception as exc:  # noqa: BLE001 — report any failure to the client
        emit({"type": "error", "message": f"{type(exc).__name__}: {exc}"})
    finally:
        emit({"type": "__done__"})


def _play_session(cfg: dict, emit, stop, human_actions=None) -> None:
    """Play a persistent-stack session, emitting events."""
    keys = cfg["personas"]
    human = cfg.get("human") and human_actions is not None
    ai_names = [get(k).name for k in keys]
    memory = TableMemory(names=(["You"] if human else []) + ai_names)
    chat = TableChat()
    seats = _build_seats(keys, cfg["engine"], memory, chat)
    if human:
        seats = [HumanSeat("You", input_fn=_human_input(emit, human_actions,
                                                        TemplateCoach(iters=400), stop))] + seats
    caster = _build_commentator(cfg["commentary"])
    stacks = {s.name: cfg["stack"] for s in seats}
    blinds = (1, 2)
    # When a human plays, hide opponents' cards (they only see their own).
    reveal = False if human else cfg["reveal"]
    hero = "You" if human else None

    hand_no = 0
    while (sum(v > 0 for v in stacks.values()) >= 2 and hand_no < cfg["max_hands"]
           and not stop.is_set()):
        alive = [s for s in seats if stacks[s.name] > 0]
        k = hand_no % len(alive)
        lineup = alive[k:] + alive[:k]
        lineup_stacks = [stacks[s.name] for s in lineup]
        result = play_hand_streaming(
            lineup, lineup_stacks, blinds, emit,
            seed=cfg["seed"] + hand_no, memory=memory, hand_number=hand_no,
            reveal=reveal, delay=cfg["delay"], hero=hero,
        )
        for s, fin in zip(lineup, result.final_stacks):
            stacks[s.name] = fin
        memory.record_result({s.name: p for s, p in zip(lineup, result.payoffs)})
        emit({"type": "commentary", "lines": caster.narrate(result.record, memory)})
        # Let the result and its commentary land before dealing the next hand, so the
        # call stays with the action instead of trailing behind it.
        time.sleep(cfg["hand_pause"])
        hand_no += 1

    standings = sorted(stacks.items(), key=lambda kv: kv[1], reverse=True)
    emit({"type": "session_end", "standings": standings, "hands": hand_no})


_MAX_SEATS = 9  # pokerkit's full ring


def _bounded(q, key: str, default, cast, lo, hi):
    """`cast(q[key])` clamped to [lo, hi]; ValueError with a readable message."""
    raw = q.get(key)
    if raw in (None, ""):
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {raw!r}") from None
    return max(lo, min(hi, value))


def _parse_config(q) -> dict:
    """Validate the socket's query parameters. Unknown personas or garbage
    numbers are rejected up front, and every number is clamped, so a URL can't
    start an unbounded session or crash the game thread (a negative delay used
    to reach time.sleep)."""
    personas = [k.strip() for k in (q.get("personas") or "tag,lag,maniac,fish").split(",") if k.strip()]
    unknown = [k for k in personas if k not in PERSONAS]
    if unknown:
        raise ValueError(f"unknown personas: {', '.join(unknown)}")
    human = q.get("human", "0") == "1"
    if not (1 if human else 2) <= len(personas) <= _MAX_SEATS - (1 if human else 0):
        raise ValueError(f"choose between 2 and {_MAX_SEATS} players")
    return {
        "personas": personas,
        "engine": q.get("engine", "eq"),
        "stack": _bounded(q, "stack", 300, int, 10, 100_000),
        "delay": _bounded(q, "delay", 0.7, float, 0.0, 10.0),
        "reveal": q.get("reveal", "1") != "0",
        "seed": _bounded(q, "seed", 0, int, 0, 2**31 - 1),
        "max_hands": _bounded(q, "max_hands", 60, int, 1, 1000),
        "commentary": q.get("commentary", "template"),
        "hand_pause": _bounded(q, "hand_pause", 1.6, float, 0.0, 10.0),
        "human": human,
    }


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    await sock.accept()
    try:
        cfg = _parse_config(sock.query_params)
    except ValueError as exc:
        await sock.send_json({"type": "error", "message": str(exc)})
        await sock.close(code=1008)  # policy violation: bad parameters
        return

    loop = asyncio.get_running_loop()
    outgoing: asyncio.Queue = asyncio.Queue()
    human_actions: queue.Queue = queue.Queue()   # thread-safe; browser -> game thread
    stop = threading.Event()                      # tells the game thread to quit

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(outgoing.put_nowait, event)

    threading.Thread(target=_run_session, args=(cfg, emit, stop, human_actions),
                     daemon=True).start()

    async def receive_human_actions():
        # If a human is playing, forward their action clicks to the game thread.
        try:
            while True:
                human_actions.put(await sock.receive_json())
        except Exception:
            pass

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
