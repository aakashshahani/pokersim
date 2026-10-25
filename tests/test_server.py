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
