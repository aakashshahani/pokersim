"""The table-talk ablation metric (pure, no model needed)."""

from __future__ import annotations

from pokersim.ablation import action_divergence


def _rec(hand, actions):
    return {"hand_number": hand, "actions": actions}


def _act(name, kind, amount=None):
    return {"name": name, "action": {"type": kind, "amount": amount}}


def test_identical_runs_have_zero_divergence():
    a = [_rec(0, [_act("X", "raise", 6), _act("Y", "fold")])]
    b = [_rec(0, [_act("X", "raise", 6), _act("Y", "fold")])]
    assert action_divergence(a, b) == 0.0


def test_a_changed_decision_shows_up():
    a = [_rec(0, [_act("X", "raise", 6), _act("Y", "fold")])]
    b = [_rec(0, [_act("X", "raise", 6), _act("Y", "check_call")])]  # Y called instead
    assert action_divergence(a, b) == 0.5  # 1 of 2 decisions differ


def test_different_length_hands_count_as_divergence():
    a = [_rec(0, [_act("X", "raise", 6)])]
    b = [_rec(0, [_act("X", "raise", 6), _act("Y", "check_call")])]
    assert action_divergence(a, b) > 0.0
