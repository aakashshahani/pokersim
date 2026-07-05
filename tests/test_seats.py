"""Seat behavior: the abstraction that unifies human / scripted / random / (later) AI."""

from __future__ import annotations

import random

from pokersim import Action, ActionType
from pokersim.engine import PokerHand
from pokersim.seats import HumanSeat, RandomSeat, ScriptedSeat


def test_scripted_seat_replays_in_order():
    seat = ScriptedSeat("s", [Action(ActionType.FOLD), Action(ActionType.CHECK_CALL)])
    hand = PokerHand([200, 200, 200])
    v = hand.build_view(hand.actor)
    assert seat.decide(v).type is ActionType.FOLD
    assert seat.decide(v).type is ActionType.CHECK_CALL


def test_random_seat_only_returns_legal_actions():
    rng = random.Random(0)
    for game in range(100):
        hand = PokerHand([random.Random(game).randint(20, 300) for _ in range(4)])
        seat = RandomSeat("r", rng)
        while hand.running:
            view = hand.build_view(hand.actor)
            action = seat.decide(view)
            legal = view.legal
            if action.type is ActionType.FOLD:
                assert legal.can_fold
            elif action.type is ActionType.CHECK_CALL:
                assert legal.can_check_call
            else:
                assert legal.can_raise
                assert legal.min_raise_to <= action.amount <= legal.max_raise_to
            hand.apply(action)


def test_human_seat_uses_injected_input():
    # A human is just a Seat whose decision comes from an injected function — here a
    # canned one, proving the web UI can drop in later with zero engine changes.
    calls = []

    def fake_ui(view):
        calls.append(view.seat_index)
        return Action(ActionType.CHECK_CALL)

    seat = HumanSeat("me", input_fn=fake_ui)
    hand = PokerHand([200, 200])
    action = seat.decide(hand.build_view(hand.actor))
    assert action.type is ActionType.CHECK_CALL
    assert calls == [hand.actor]
