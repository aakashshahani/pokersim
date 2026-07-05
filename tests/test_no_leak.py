"""The single most important invariant in the whole project:

    NO seat's view may ever contain another seat's hole cards.

If this ever fails, every downstream result (agent skill, model-vs-model rankings,
the coach) is meaningless, because an agent could be "reading minds". We test it by
playing full random hands and, at every decision point, scanning the *entire*
serialized view for any opponent's card. Cards are unique within a deck, so an
opponent card appearing anywhere in a seat's view is a definitive leak.
"""

from __future__ import annotations

import random

from pokersim import ActionType
from pokersim.engine import PokerHand, _card
from pokersim.seats import RandomSeat


def _play_and_inspect(seed: int, n: int) -> int:
    """Play one hand; assert no leak at every step. Returns #decisions checked."""
    stacks = [random.Random(seed).randint(50, 300) for _ in range(n)]
    hand = PokerHand(stacks, blinds=(1, 2))
    true_hole = [tuple(_card(c) for c in cards) for cards in hand.state.hole_cards]
    seats = [RandomSeat(f"p{i}", random.Random(seed * 31 + i)) for i in range(n)]

    checked = 0
    while hand.running:
        actor = hand.actor
        view = hand.build_view(actor)

        # 1. The view shows exactly this seat's real cards.
        assert view.hole_cards == true_hole[actor], "seat sees wrong/own cards"

        # 2. The cards this seat can see (its own + the public board) must be
        #    disjoint from every opponent's hole cards. Cards are unique in a deck,
        #    so any overlap is a definitive leak. (Set-based, not substring-based,
        #    to avoid false hits like 'Ac' inside 'LegalActions'.)
        visible = set(view.hole_cards) | set(view.board)
        for other in range(n):
            if other == actor:
                continue
            leaked = visible & set(true_hole[other])
            assert not leaked, (
                f"LEAK: seat {actor}'s view exposed seat {other}'s card(s) {leaked}"
            )
        checked += 1
        hand.apply(seats[actor].decide(view))
    return checked


def test_no_hidden_card_leak_across_many_hands():
    total = 0
    for seed in range(200):
        for n in (2, 3, 6):
            total += _play_and_inspect(seed, n)
    assert total > 0, "sanity: we actually exercised some decisions"


def test_own_cards_are_visible():
    hand = PokerHand([200, 200], blinds=(1, 2))
    view = hand.build_view(hand.actor)
    assert len(view.hole_cards) == 2
    assert all(c != "??" for c in view.hole_cards)
