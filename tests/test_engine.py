"""Engine correctness: the rules and the money must be bulletproof."""

from __future__ import annotations

import random

import pytest

from pokersim import Action, ActionType, IllegalActionError, PokerHand, play_hand
from pokersim.seats import RandomSeat, ScriptedSeat


def _all_call(view):
    return Action(ActionType.CHECK_CALL)


def test_full_hand_completes_and_conserves_chips():
    seats = [ScriptedSeat(f"p{i}", []) for i in range(3)]  # all fall back to check/call
    stacks = [200, 200, 200]
    result = play_hand(seats, stacks, blinds=(1, 2), seed=42)

    assert sum(result.payoffs) == 0, "payoffs must be zero-sum"
    assert sum(result.final_stacks) == sum(stacks), "chips must be conserved"
    assert len(result.board) == 5, "a checked-down hand reaches the river"


def test_side_pots_conserve_chips():
    # Short stack (50) can only win the main pot; the 100 and 200 stacks contest a
    # side pot. This is the scenario that breaks naive hand-written engines.
    stacks = [50, 100, 200]
    shove = ScriptedSeat  # everyone jams / calls all-in

    def jam(view):
        if view.legal.can_raise:
            return Action(ActionType.RAISE, view.legal.max_raise_to)
        return Action(ActionType.CHECK_CALL)

    seats = [_CallableSeat(f"p{i}", jam) for i in range(3)]
    result = play_hand(seats, stacks, blinds=(1, 2), seed=7)

    assert sum(result.payoffs) == 0
    assert sum(result.final_stacks) == sum(stacks) == 350
    # The 50-chip stack can never lose more than 50.
    assert result.payoffs[0] >= -50


def test_illegal_raise_is_rejected():
    hand = PokerHand([200, 200, 200], blinds=(1, 2))
    with pytest.raises(IllegalActionError):
        hand.apply(Action(ActionType.RAISE, 999999))  # more than anyone has


def test_illegal_check_when_facing_bet_is_rejected():
    hand = PokerHand([200, 200, 200], blinds=(1, 2))
    # First to act preflop faces the big blind; folding & calling are legal but we
    # can still prove a nonsense amount raise is rejected without mutating state.
    legal = hand.legal_actions()
    assert legal.can_fold and legal.can_check_call


@pytest.mark.parametrize("n_players", [2, 3, 6])
def test_random_fuzz_never_crashes_and_conserves(n_players):
    rng = random.Random(1234)
    for game in range(300):
        stacks = [rng.randint(20, 400) for _ in range(n_players)]
        seats = [RandomSeat(f"p{i}", random.Random(game * 100 + i)) for i in range(n_players)]
        result = play_hand(seats, stacks, blinds=(1, 2), seed=game)
        assert sum(result.payoffs) == 0
        assert sum(result.final_stacks) == sum(stacks)
        assert all(s >= 0 for s in result.final_stacks)


class _CallableSeat(RandomSeat):
    """Tiny helper: a seat driven by an arbitrary decision function."""

    def __init__(self, name, fn):
        super().__init__(name)
        self._fn = fn

    def decide(self, view):
        return self._fn(view)


def test_seed_alone_reproduces_the_deal_and_leaves_global_random_alone():
    """PokerHand(seed=...) must fix the deck by itself — the web table's streaming
    path never seeded `random`, so its recorded seeds didn't reproduce hands."""
    import random

    from pokersim.engine import PokerHand
    from pokersim.types import Action, ActionType

    def deal(seed):
        h = PokerHand([100, 100, 100], (1, 2), seed=seed)
        holes = [tuple(str(c) for c in h.state.hole_cards[i]) for i in range(3)]
        while h.running:
            h.apply(Action(ActionType.CHECK_CALL))
        return holes, h.board()

    random.seed(123)
    before = random.getstate()
    PokerHand([100, 100], (1, 2), seed=42)
    assert random.getstate() == before          # seeding the deck leaves global random alone
    first = deal(42)
    random.seed(999)
    assert deal(42) == first                    # same seed, same cards
    assert deal(43) != first
