"""The shared session loop and the in-browser driver built on it."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from pokersim.browser import BrowserSession, personas_json
from pokersim.live import bot_session, parse_config, parse_human_action
from pokersim.types import ActionType, LegalActions


def _legal(**kw):
    base = dict(can_fold=True, can_check_call=True, to_call=4, can_raise=True,
                min_raise_to=8, max_raise_to=100)
    base.update(kw)
    return LegalActions(**base)


def test_human_moves_are_validated_and_raises_clamped():
    legal = _legal()
    assert parse_human_action({"action": "fold"}, legal).type is ActionType.FOLD
    assert parse_human_action({"action": "raise", "amount": 10_000}, legal).amount == 100
    assert parse_human_action({"action": "raise", "amount": "lots"}, legal).amount == 8
    assert parse_human_action({"action": "raise", "amount": 1}, legal).amount == 8
    assert parse_human_action({"action": "dance"}, legal) is None
    assert parse_human_action(None, legal) is None
    assert parse_human_action({"action": "raise"}, _legal(can_raise=False)) is None


def test_a_bot_session_plays_to_a_winner():
    cfg = parse_config({"personas": "tag,maniac,fish", "stack": "60", "max_hands": "200"})
    events = list(bot_session(cfg, bot_iters=60, equity_iters=60))
    end = events[-1]
    assert end["type"] == "session_end"
    chips = [c for _, c in end["standings"]]
    assert sum(chips) == 3 * 60                       # chips are conserved across hands
    assert sum(c > 0 for c in chips) == 1 or end["hands"] == 200


def _play_browser(cfg: dict, choose):
    """Drive a BrowserSession like the page does; `choose(your_turn_event)` clicks."""
    s = BrowserSession(cfg)
    out = s.advance()
    seen = []
    for _ in range(5000):
        seen.extend(out["events"])
        if out["waiting"] == "done":
            return seen
        move = choose(out["events"][-1]) if out["waiting"] == "human" else None
        out = s.advance(move)
    raise AssertionError("session never finished")


def test_browser_session_asks_the_human_and_finishes():
    turns = []

    def click(ev):
        turns.append(ev)
        return {"action": ev["recommended"], "amount": ev["min_raise"]}

    events = _play_browser({"personas": "maniac,fish", "human": "1", "stack": "40",
                            "max_hands": "6"}, click)
    assert turns, "the human was never asked to act"
    assert all(t["name"] == "You" and len(t["hole"]) == 2 for t in turns)
    assert events[-1]["type"] == "session_end"
    # A human table never reveals opponents' cards at the deal.
    for e in events:
        if e["type"] == "hand_start":
            for p in e["players"]:
                assert (p["cards"] != []) == (p["name"] == "You")


def test_an_illegal_click_is_asked_again_not_applied():
    asked = {"n": 0}

    def click(ev):
        asked["n"] += 1
        return {"action": "dance"} if asked["n"] == 1 else {"action": "fold"}

    s = BrowserSession({"personas": "maniac", "human": "1", "stack": "40", "max_hands": "1"})
    out = s.advance()
    while out["waiting"] != "human":
        out = s.advance()
    first = out["events"][-1]
    again = s.advance(click(first))
    assert again["waiting"] == "human" and again["events"][-1]["type"] == "your_turn"


def test_json_bridge_round_trips():
    s = BrowserSession({"personas": "tag,fish", "stack": "30", "max_hands": "1"})
    batch = json.loads(s.advance_json())
    assert batch["events"][0]["type"] == "hand_start"
    assert "tag" in json.loads(personas_json())


def test_browser_config_cannot_select_a_model_engine():
    s = BrowserSession({"personas": "tag,fish", "engine": "groq:llama", "commentary": "groq:x"})
    assert s.config["engine"] == "eq" and s.config["commentary"] == "template"


@pytest.mark.parametrize("module", ["pokersim", "pokersim.live", "pokersim.browser"])
def test_core_imports_without_langgraph(module):
    """The browser build doesn't ship LangGraph, so nothing it imports may need it."""
    code = (f"import sys, {module}; "
            "assert not any(m.startswith('langgraph') for m in sys.modules), 'langgraph imported'")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_junk_from_the_socket_is_not_a_move():
    legal = _legal()
    assert parse_human_action([1, 2], legal) is None
    assert parse_human_action("fold", legal) is None
    assert parse_human_action(7, legal) is None
    assert parse_human_action({"action": "raise", "amount": float("inf")}, legal).amount == 8
    assert parse_human_action({"action": "raise", "amount": float("nan")}, legal).amount == 8
