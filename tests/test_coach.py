"""The coach: sound advice, deviation review, and a full coached hand end to end."""

from __future__ import annotations

import random

from pokersim import Session, TableMemory
from pokersim.agents import EquitySeat
from pokersim.coach import Advice, TemplateCoach, coached_input, follow_coach
from pokersim.engine import PokerHand
from pokersim.seats import HumanSeat
from pokersim.types import Action, ActionType


def _view_facing_bet():
    # 3-handed preflop, first actor faces the big blind (to_call > 0).
    hand = PokerHand([200, 200, 200], blinds=(1, 2))
    return hand.build_view(hand.actor)


def test_coach_recommends_a_legal_action_with_numbers():
    coach = TemplateCoach(iters=400, rng=random.Random(0))
    advice = coach.advise(_view_facing_bet())
    assert isinstance(advice, Advice)
    assert 0.0 <= advice.equity <= 1.0
    assert advice.recommended.type in (ActionType.FOLD, ActionType.CHECK_CALL, ActionType.RAISE)
    assert "%" in advice.rationale  # the advice explains the math


def test_coach_folds_a_hopeless_hand_facing_a_big_bet():
    # Construct a spot: weak hand, large amount to call, so folding is correct.
    view = _view_facing_bet()
    # Hand the coach a near-hopeless holding by advising on a synthetic view.
    from dataclasses import replace
    weak = replace(view, hole_cards=("2c", "7d"), board=("As", "Ah", "Kd"))
    # Make the call expensive relative to the pot.
    from pokersim.types import LegalActions
    weak = replace(weak, pot=20, legal=LegalActions(
        can_fold=True, can_check_call=True, can_raise=True,
        to_call=200, min_raise_to=400, max_raise_to=400))
    advice = TemplateCoach(iters=600, rng=random.Random(1)).advise(weak)
    assert advice.recommended.type is ActionType.FOLD


def test_review_flags_deviation_from_recommendation():
    coach = TemplateCoach()
    fold_advice = Advice(0.1, 0.5, Action(ActionType.FOLD), "fold, you are behind")
    call_advice = Advice(0.6, 0.3, Action(ActionType.CHECK_CALL), "call is profitable")
    notes = coach.review([
        (fold_advice, Action(ActionType.CHECK_CALL)),  # deviated: called a fold spot
        (call_advice, Action(ActionType.CHECK_CALL)),  # matched
    ])
    assert "profitable play was fold" in notes[0]
    assert "good" in notes[1]


def test_full_coached_hand_via_auto_follow():
    # A "human" that always follows the coach, playing a real session against bots.
    decisions: list = []
    coach = TemplateCoach(iters=200, rng=random.Random(3))
    human = HumanSeat("You", input_fn=coached_input(coach, decisions, follow_coach))
    bots = [EquitySeat("botA", iters=200, rng=random.Random(1)),
            EquitySeat("botB", iters=200, rng=random.Random(2))]
    mem = TableMemory(names=["You", "botA", "botB"])
    sng = Session([human, *bots], starting_stack=200, blinds=(1, 2), memory=mem)

    for _ in range(6):
        if sng.over():
            break
        decisions.clear()
        sng.play_hand(seed=sng.hand_count)
        # Following the coach means every logged action matches its recommendation.
        for advice, taken in decisions:
            assert taken.type is advice.recommended.type
    assert sum(sng.stacks.values()) == 600  # chips conserved across the coached session
