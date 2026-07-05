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
import random
import threading
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

import time

from .agents import EquitySeat, LLMSeat, ToolCallingSeat
from .agents.llm import LLMClient, LLMConfig, PROVIDERS
from .chat import TableChat
from .commentary import LLMCommentator, TemplateCommentator
from .memory import TableMemory
from .personas import PERSONAS, blurb, get, looseness
from .stream import play_hand_streaming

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


def _run_session(cfg: dict, emit, stop) -> None:
    """Play a persistent-stack session, emitting events. Runs in a worker thread."""
    keys = cfg["personas"]
    memory = TableMemory(names=[get(k).name for k in keys])
    chat = TableChat()
    seats = _build_seats(keys, cfg["engine"], memory, chat)
    caster = _build_commentator(cfg["commentary"])
    stacks = {s.name: cfg["stack"] for s in seats}
    blinds = (1, 2)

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
            reveal=cfg["reveal"], delay=cfg["delay"],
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
    emit({"type": "__done__"})


@app.websocket("/ws")
async def ws(sock: WebSocket) -> None:
    await sock.accept()
    q = sock.query_params
    cfg = {
        "personas": (q.get("personas") or "tag,lag,maniac,fish").split(","),
        "engine": q.get("engine", "eq"),
        "stack": int(q.get("stack", 300)),
        "delay": float(q.get("delay", 0.7)),
        "reveal": q.get("reveal", "1") != "0",
        "seed": int(q.get("seed", 0)),
        "max_hands": int(q.get("max_hands", 60)),
        "commentary": q.get("commentary", "template"),
        "hand_pause": float(q.get("hand_pause", 1.6)),
    }

    loop = asyncio.get_event_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()  # tells the game thread to quit when the browser leaves

    def emit(event: dict) -> None:
        loop.call_soon_threadsafe(queue.put_nowait, event)

    threading.Thread(target=_run_session, args=(cfg, emit, stop), daemon=True).start()

    try:
        while True:
            event = await queue.get()
            if event.get("type") == "__done__":
                break
            await sock.send_json(event)
    except WebSocketDisconnect:
        pass
    finally:
        # Browser closed or session ended: stop the game so it stops calling the model.
        stop.set()
