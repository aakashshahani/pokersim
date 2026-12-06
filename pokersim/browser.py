"""The in-browser driver: the live table with no server at all.

The site loads this package into Pyodide (CPython compiled to WebAssembly) inside a
Web Worker. JavaScript creates a `BrowserSession` and calls `advance()` repeatedly;
each call runs the shared session loop (`live.iter_session`) up to the next point where
the page needs to do something (show an action and pause, show the commentary and
pause before the next deal, or wait for the human's click) and returns the events since
the last call. The page owns the timing, so nothing here sleeps or blocks.

Only the free equity bots run here: LLM seats need a model server, which a static
page doesn't have.
"""

from __future__ import annotations

import json

from .live import bot_session, parse_config, personas_payload

# Lighter Monte Carlo in WebAssembly, where pure Python runs a few times slower.
BOT_ITERS = 200
EQUITY_ITERS = 300


class BrowserSession:
    def __init__(self, config: dict) -> None:
        cfg = parse_config({**config, "engine": "eq", "commentary": "template"})
        self.config = cfg
        self._events = bot_session(cfg, bot_iters=BOT_ITERS, equity_iters=EQUITY_ITERS)
        self._done = False

    def advance(self, move: dict | None = None) -> dict:
        """Run to the next pause point. `move` is the human's click when the last
        batch ended with ``waiting == "human"``. Returns ``{"events": [...],
        "waiting": "tick" | "human" | "done"}``: "tick" means pause then call again
        (after an action, or after the commentary that closes a hand)."""
        events: list[dict] = []
        if self._done:
            return {"events": events, "waiting": "done"}
        reply = move
        while True:
            try:
                event = self._events.send(reply)
            except StopIteration:
                self._done = True
                return {"events": events, "waiting": "done"}
            reply = None
            events.append(event)
            if event["type"] == "your_turn":
                return {"events": events, "waiting": "human"}
            if event["type"] in ("action", "commentary"):
                return {"events": events, "waiting": "tick"}

    def advance_json(self, move_json: str = "") -> str:
        """`advance` with JSON in and out, the simplest thing to pass across Pyodide."""
        return json.dumps(self.advance(json.loads(move_json) if move_json else None))


def personas_json() -> str:
    return json.dumps(personas_payload())


def start_json(config_json: str) -> BrowserSession:
    return BrowserSession(json.loads(config_json))
