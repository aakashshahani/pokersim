"""The deterministic tools must be accurate, since agents trust them blindly."""

from __future__ import annotations

import random

from pokersim.tools import monte_carlo_equity, pot_odds, required_equity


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
