"""The deterministic tools must be accurate, since agents trust them blindly."""

from __future__ import annotations

import random

import pytest

from pokersim.tools import (
    exact_equities,
    monte_carlo_equity,
    pot_odds,
    range_equity,
    required_equity,
)


def test_range_equity_drops_against_a_tighter_opponent():
    # Same hero and board; a tight opponent (top 8%) is stronger than a wide one (top
    # 90%), so hero's equity must be lower against the tight range.
    hero, board = ("Kh", "Qd"), ("2c", "7d", "9s")
    wide = range_equity(hero, board, [0.9], iters=2500, rng=random.Random(1))
    tight = range_equity(hero, board, [0.08], iters=2500, rng=random.Random(1))
    assert tight < wide


def test_range_equity_matches_random_when_range_is_everything():
    # A "range" of 100% is just a random hand, so it should land near monte_carlo_equity.
    hero, board = ("Ah", "Ks"), ("Ad", "7c", "2h")
    r = range_equity(hero, board, [1.0], iters=3000, rng=random.Random(2))
    mc = monte_carlo_equity(hero, board, 1, 3000, rng=random.Random(2))
    assert abs(r - mc) < 0.06


def test_exact_equities_sum_to_one_and_favor_the_best_hand():
    # Aces vs Kings preflop, all cards known: AA should be a big favorite, and the two
    # win probabilities must sum to 1 (someone wins each runout).
    eqs = exact_equities([("As", "Ah"), ("Ks", "Kh")], (), iters=3000, rng=random.Random(0))
    assert abs(sum(eqs) - 1.0) < 1e-9
    assert eqs[0] > eqs[1] and eqs[0] > 0.75


def test_exact_equities_locked_on_the_river():
    # Made flush vs a pair on a complete board: flush is 100% (no cards left to come).
    eqs = exact_equities([("Ah", "Kh"), ("Qs", "Qd")], ("2h", "7h", "9h", "3c", "4s"))
    assert eqs[0] == 1.0 and eqs[1] == 0.0


def test_pot_odds_basic():
    # Call 50 to win a pot of 150 -> risking 50 to win 200 -> need 25%.
    assert abs(pot_odds(50, 150) - 0.25) < 1e-9
    assert pot_odds(0, 100) == 0.0
    assert required_equity(100, 100) == 0.5


def test_aces_crush_preflop_heads_up():
    eq = monte_carlo_equity(("As", "Ah"), (), n_opponents=1, iters=4000, rng=random.Random(1))
    assert 0.80 < eq < 0.90, eq  # pocket aces are ~85% heads-up


def test_equity_drops_with_more_opponents():
    r = random.Random(2)
    heads_up = monte_carlo_equity(("As", "Ah"), (), 1, 4000, r)
    five_way = monte_carlo_equity(("As", "Ah"), (), 5, 4000, r)
    assert heads_up > five_way  # same hand is worth less against more players


def test_made_flush_is_near_certain():
    # Nut flush already made on the flop, heads-up: should be very strong.
    eq = monte_carlo_equity(("Ah", "Kh"), ("Qh", "7h", "2h"), 1, 4000, rng=random.Random(3))
    assert eq > 0.90, eq


def test_uncontested_pot_is_full_equity():
    assert monte_carlo_equity(("2c", "7d"), (), n_opponents=0) == 1.0


def test_multiway_chop_splits_the_pot_by_player_count():
    """A board royal flush chops four ways: the hero's share is 1/4, not the
    "tie = half a win" 1/2 that overstated multiway equity."""
    import random

    from pokersim.tools.equity import monte_carlo_equity, range_equity

    board = ["Ah", "Kh", "Qh", "Jh", "Th"]
    assert monte_carlo_equity(["2c", "3d"], board, n_opponents=3, iters=50,
                              rng=random.Random(0)) == pytest.approx(0.25)
    assert range_equity(["2c", "3d"], board, [0.5, 0.5], iters=50,
                        rng=random.Random(0)) == pytest.approx(1 / 3)


def test_a_short_stack_calls_only_what_it_has_and_prices_only_the_pot_it_can_win():
    from pokersim import Action, ActionType
    from pokersim.engine import PokerHand
    from pokersim.tools import call_price

    h = PokerHand([1000, 40, 1000], (1, 2), seed=2)
    h.apply(Action(ActionType.RAISE, 300))       # a big raise
    h.apply(Action(ActionType.CHECK_CALL))       # and a call
    v = h.build_view(h.actor)                     # the big blind: 2 in, 38 behind
    assert v.stacks[v.seat_index] == 38 and v.pot == 602
    assert v.legal.to_call == 38                  # was 298, more than the whole stack
    # Main pot it can win: 40 from each of three players = 120, costing 38 more.
    assert call_price(v) == pytest.approx(38 / 120)


def test_call_price_matches_plain_pot_odds_when_stacks_are_deep():
    from pokersim.engine import PokerHand
    from pokersim.tools import call_price, required_equity

    h = PokerHand([200, 200, 200])
    v = h.build_view(h.actor)
    assert call_price(v) == pytest.approx(required_equity(v.legal.to_call, v.pot))
    assert call_price(v) > 0
