"""The streaming runner emits a well-formed event sequence for the live view."""

from __future__ import annotations

import random

from pokersim.agents import EquitySeat
from pokersim.stream import play_hand_streaming


def _run(reveal: bool):
    events: list[dict] = []
    seats = [EquitySeat(f"p{i}", iters=150, rng=random.Random(i)) for i in range(3)]
    result = play_hand_streaming(
        seats, [200, 200, 200], (1, 2), events.append, seed=3, reveal=reveal,
    )
    return events, result


def test_event_sequence_is_well_formed():
    events, result = _run(reveal=True)
    types = [e["type"] for e in events]
    assert types[0] == "hand_start"
    assert "action" in types
    assert types[-2:] == ["showdown", "result"]  # ends with showdown then result
    # The result event agrees with the returned HandResult.
    res_event = events[-1]
    assert res_event["payoffs"] == result.payoffs
    assert sum(res_event["payoffs"]) == 0


def test_broadcast_reveals_cards_but_hidden_mode_does_not():
    shown, _ = _run(reveal=True)
    hidden, _ = _run(reveal=False)
    assert all(p["cards"] for p in shown[0]["players"])       # broadcast shows hole cards
    assert all(p["cards"] == [] for p in hidden[0]["players"])  # hidden mode does not


def test_action_events_carry_reasoning_and_running_pot():
    events, _ = _run(reveal=True)
    actions = [e for e in events if e["type"] == "action"]
    assert actions
    for a in actions:
        assert "reasoning" in a and "pot" in a and "stacks" in a
        assert a["pot"] >= 0
