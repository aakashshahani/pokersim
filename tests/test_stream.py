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


class _Caller:
    """Checks or calls every decision, so the hand goes to showdown."""

    def __init__(self, name):
        self.name = name

    def decide(self, view):
        from pokersim import Action, ActionType
        return Action(ActionType.CHECK_CALL)


def test_a_chopped_pot_has_no_single_winner():
    from pokersim.stream import iter_hand

    events = list(iter_hand([_Caller("A"), _Caller("B")], [100, 100], (1, 2), seed=65, equity_iters=50))
    result = next(e for e in events if e["type"] == "result")
    assert result["payoffs"] == [0, 0]                 # seed 65 splits the pot
    assert result["winner"] is None and result["winners"] == ["A", "B"]
    assert result["pot"] == 4                          # both blinds, called: 2 + 2


def test_win_percentages_replay_identically_for_the_same_seed():
    from pokersim.stream import iter_hand

    def equities():
        evs = iter_hand([_Caller("A"), _Caller("B"), _Caller("C")], [100] * 3, (1, 2), seed=11,
                        equity_iters=60)
        return [e["equities"] for e in evs if e["type"] == "equities"]

    random.seed(1)
    first = equities()
    random.seed(2)                                    # the global RNG must not matter
    assert first and equities() == first
