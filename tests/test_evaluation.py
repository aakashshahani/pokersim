"""The eval harness: zero-sum results, confidence intervals, variance reduction."""

from __future__ import annotations

import random

from pokersim import PlayerResult, format_results, run_match
from pokersim.agents import EquitySeat
from pokersim.seats import RandomSeat


def _players():
    return [
        EquitySeat("tight", aggression=0.3, iters=150, rng=random.Random(1)),
        EquitySeat("loose", aggression=0.8, iters=150, rng=random.Random(2)),
        RandomSeat("random", random.Random(3)),
    ]


def test_results_are_zero_sum_and_counted():
    results = run_match(_players(), base_hands=20, seed=0, duplicate=True)
    # Poker is zero-sum: everyone's net chips sum to zero across the whole match.
    assert sum(r.total_net for r in results) == 0
    # Duplicate mode: each player plays base_hands * n_players hands.
    for r in results:
        assert r.hands == 20 * 3


def test_confidence_interval_is_reported_and_positive():
    # Enough hands that the random bot's large, reliable edge is detectable.
    results = run_match(_players(), base_hands=120, seed=1)
    for r in results:
        assert isinstance(r, PlayerResult)
        assert r.ci95 >= 0
    # The random bot plays badly, so it should be a clear loser and, over this many
    # hands, its deficit should be statistically significant.
    rand = next(r for r in results if r.name == "random")
    assert rand.bb_per_100 < 0
    assert rand.significant()


def test_duplicate_reduces_variance_vs_plain():
    # For the same number of base decks, duplication both plays more hands and, more
    # importantly, tightens the confidence interval by cancelling card luck within each
    # block. Compare average CI across players.
    dup = run_match(_players(), base_hands=40, seed=5, duplicate=True)
    plain = run_match(_players(), base_hands=40, seed=5, duplicate=False)
    assert sum(r.total_net for r in dup) == 0
    assert sum(r.total_net for r in plain) == 0
    assert dup[0].hands > plain[0].hands  # more samples under duplication
    avg_dup = sum(r.ci95 for r in dup) / len(dup)
    avg_plain = sum(r.ci95 for r in plain) / len(plain)
    assert avg_dup < avg_plain  # variance reduction actually tightens the interval


def test_format_results_renders_a_table():
    results = run_match(_players(), base_hands=10, seed=2)
    text = format_results(results)
    assert "bb/100" in text and "95% CI" in text
    for r in results:
        assert r.name in text
