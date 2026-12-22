"""Web server tests. Skipped where FastAPI is not installed (CI installs it)."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from pokersim.server import app  # noqa: E402


def test_serves_page_and_personas():
    c = TestClient(app)
    assert c.get("/").status_code == 200
    assert "pokersim" in c.get("/").text
    personas = c.get("/personas").json()
    assert "tag" in personas and len(personas) >= 5


def test_websocket_streams_a_full_hand():
    c = TestClient(app)
    types = []
    with c.websocket_connect(
        "/ws?personas=tag,maniac&engine=eq&stack=120&delay=0&max_hands=4&reveal=1"
    ) as ws:
        for _ in range(500):
            ev = ws.receive_json()
            types.append(ev["type"])
            if ev["type"] == "session_end":
                assert ev["standings"][0][1] > 0  # a winner has chips
                break
    assert types[0] == "hand_start"
    assert "action" in types and "showdown" in types and "result" in types


def test_human_seat_gets_turn_prompts_and_accepts_actions():
    c = TestClient(app)
    types, got_turn = [], False
    with c.websocket_connect(
        "/ws?personas=maniac,fish&engine=eq&stack=80&delay=0&max_hands=3&human=1"
    ) as ws:
        for _ in range(800):
            ev = ws.receive_json()
            types.append(ev["type"])
            if ev["type"] == "your_turn":
                got_turn = True
                # A human "clicks": take the coach's recommended action.
                ws.send_json({"action": ev["recommended"], "amount": ev.get("min_raise", 0)})
            if ev["type"] == "session_end":
                break
    assert got_turn                          # the human was prompted to act
    assert "action" in types and "result" in types  # and the game progressed past it


def test_bad_parameters_are_rejected_with_an_error_event():
    c = TestClient(app)
    for qs in ("personas=tag,nobody", "personas=tag,fish&stack=lots", "personas=tag"):
        with c.websocket_connect(f"/ws?{qs}&engine=eq") as ws:
            ev = ws.receive_json()
            assert ev["type"] == "error", qs


def test_numbers_are_clamped_not_trusted():
    from pokersim.server import _parse_config

    cfg = _parse_config({"personas": "tag,fish", "delay": "-5", "max_hands": "99999999",
                         "stack": "0"})
    assert cfg["delay"] == 0.0 and cfg["max_hands"] == 1000 and cfg["stack"] == 10


def test_a_failing_session_ends_the_stream_instead_of_hanging(monkeypatch):
    import pokersim.server as server

    def boom(*a, **k):
        raise RuntimeError("model server unreachable")

    monkeypatch.setattr(server, "_play_session", boom)
    c = TestClient(app)
    with c.websocket_connect("/ws?personas=tag,fish&engine=eq") as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "unreachable" in ev["message"]


def test_a_foreign_origin_cannot_open_the_socket():
    from starlette.websockets import WebSocketDisconnect

    c = TestClient(app)
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/ws?personas=tag,fish&engine=eq",
                                 headers={"Origin": "http://evil.example"}) as ws:
            ws.receive_json()
    # The server's own page (TestClient serves on port 80) still connects.
    with c.websocket_connect("/ws?personas=tag,fish&engine=eq&max_hands=1&delay=0",
                             headers={"Origin": "http://localhost"}) as ws:
        assert ws.receive_json()["type"] == "hand_start"


def test_origin_allowlist():
    from pokersim.server import origin_allowed

    assert origin_allowed(None, 8000)
    assert origin_allowed("http://localhost:8000", 8000)
    assert origin_allowed("http://127.0.0.1:8000", 8000)
    assert not origin_allowed("http://localhost:3000", 8000)          # another local app
    assert not origin_allowed("http://evil.example:8000", 8000)       # DNS rebinding
    assert not origin_allowed("null", 8000)
    assert not origin_allowed("https://pokersim.example", 8000)


def test_origin_allowlist_is_configurable(monkeypatch):
    from pokersim.server import origin_allowed

    monkeypatch.setenv("POKERSIM_ALLOWED_ORIGINS", "https://pokersim.example, https://b.example")
    assert origin_allowed("https://pokersim.example", 8000)
    assert not origin_allowed("https://c.example", 8000)


def test_only_offered_engines_are_accepted(monkeypatch):
    from pokersim.server import check_engines

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    ok = {"engine": "eq", "commentary": "template"}
    check_engines(ok)
    check_engines({**ok, "engine": "ollama:llama3.2:3b", "commentary": "ollama:llama3.1"})
    check_engines({**ok, "engine": "react:ollama:qwen2.5"})
    for bad in ("openai:gpt-4o", "groq:llama-3.3-70b-versatile", "groq:some-other-model", "ollama:", "bogus"):
        with pytest.raises(ValueError):
            check_engines({**ok, "engine": bad})
    with pytest.raises(ValueError):
        check_engines({**ok, "commentary": "openai:gpt-4o"})
    monkeypatch.setenv("GROQ_API_KEY", "fake-key-not-used")
    check_engines({**ok, "engine": "groq:llama-3.3-70b-versatile"})   # offered once the key is set


def test_an_unoffered_engine_gets_an_error_event():
    c = TestClient(app)
    with c.websocket_connect("/ws?personas=tag,fish&engine=openai:gpt-4o") as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "not available" in ev["message"]


def test_a_stale_click_does_not_answer_the_next_prompt(monkeypatch):
    import queue
    import threading

    import pokersim.server as server

    q = queue.Queue()
    q.put({"action": "fold"})                  # sent before the prompt, e.g. a double click
    seen = []

    def fake_session(*a, **k):
        yield {"type": "your_turn"}
        seen.append("asked")

    server._drain(q)
    assert q.empty()
    # And the session loop drains right before it prompts: the stale fold is gone, so the
    # wait sees only what arrives afterwards (here: nothing, then the stop flag).
    q.put({"action": "fold"})
    stop = threading.Event()
    emitted = []

    def emit(ev):
        emitted.append(ev)
        if ev["type"] == "your_turn":
            stop.set()

    monkeypatch.setattr(server, "iter_session", lambda *a, **k: fake_session())
    server._play_session({"personas": ["tag"], "engine": "eq", "stack": 100, "max_hands": 1, "seed": 0,
                          "reveal": True, "commentary": "template", "human": True, "delay": 0,
                          "hand_pause": 0}, emit, stop, q)
    assert emitted == [{"type": "your_turn"}] and seen == [] and q.empty()


def test_terminal_prompt_reasks_on_a_bad_amount(monkeypatch):
    from pokersim import ActionType
    from pokersim.engine import PokerHand
    from pokersim.seats.human import _terminal_prompt

    answers = iter(["r lots", "r 999999"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    view = PokerHand([200, 200, 200]).build_view(0)
    action = _terminal_prompt(view)
    assert action.type is ActionType.RAISE and action.amount == view.legal.max_raise_to


def test_a_full_server_refuses_a_session_and_frees_the_slot_afterwards(monkeypatch):
    import threading

    from pokersim import server

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(server, "_session_slots", slots)
    c = TestClient(app)
    url = "/ws?personas=tag,fish&engine=eq&stack=80&delay=0&max_hands=1"
    assert slots.acquire(blocking=False)              # someone else is playing
    with c.websocket_connect(url) as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "full" in ev["message"]
    slots.release()
    with c.websocket_connect(url) as ws:
        while ws.receive_json()["type"] != "session_end":
            pass
    assert slots.acquire(timeout=5)                   # the finished session gave it back


HUMAN_TURN = "/ws?human=1&personas=tag&engine=eq&stack=100&delay=0&hand_pause=0"


def _until(ws, kind):
    while (event := ws.receive_json())["type"] != kind:
        pass
    return event


def test_closing_the_page_on_your_turn_frees_the_place(monkeypatch):
    # Talks to the app directly: TestClient cancels the server's task when it closes,
    # which hides the bug. A real server leaves the task running.
    import asyncio
    import json
    import threading

    from pokersim import server

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(server, "_session_slots", slots)

    async def visit():
        your_turn = asyncio.Event()
        opened = False

        async def receive():
            nonlocal opened
            if not opened:
                opened = True
                return {"type": "websocket.connect"}
            await your_turn.wait()
            return {"type": "websocket.disconnect", "code": 1001}

        async def send(message):
            if json.loads(message.get("text") or "{}").get("type") == "your_turn":
                your_turn.set()

        path, _, query = HUMAN_TURN.partition("?")
        scope = {"type": "websocket", "path": path, "raw_path": path.encode(), "root_path": "",
                 "scheme": "ws", "query_string": query.encode(), "headers": [], "subprotocols": [],
                 "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(visit())
    assert slots.acquire(timeout=5)


@pytest.mark.parametrize("send", [lambda ws: ws.send_text("not json"), lambda ws: ws.send_bytes(b"{}")])
def test_a_broken_message_does_not_freeze_the_table(send):
    with TestClient(app).websocket_connect(HUMAN_TURN) as ws:
        turn = _until(ws, "your_turn")
        send(ws)
        ws.send_json({"action": turn["recommended"], "amount": turn.get("min_raise", 0)})
        assert _until(ws, "action")["name"] == "You"


def test_the_same_player_twice_is_refused():
    with TestClient(app).websocket_connect("/ws?personas=tag,tag&engine=eq") as ws:
        ev = ws.receive_json()
        assert ev["type"] == "error" and "once" in ev["message"]
