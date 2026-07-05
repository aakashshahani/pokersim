"""Tests for the audit-pass improvements: reproducibility, eval integrity, margin Elo."""

from __future__ import annotations

import random

from pokersim.agents import EquitySeat
from pokersim.elo import Elo
from pokersim.evaluation import PlayerResult, format_results, run_match


def _seeded_players():
    return [EquitySeat(f"p{i}", aggression=0.5, looseness=0.5, iters=120,
                       rng=random.Random(100 + i)) for i in range(3)]


def test_evaluation_is_reproducible_when_agents_are_seeded():
    a = run_match(_seeded_players(), 20, seed=7)
    b = run_match(_seeded_players(), 20, seed=7)
    assert [r.bb_per_100 for r in a] == [r.bb_per_100 for r in b]
    assert [r.total_net for r in a] == [r.total_net for r in b]


def test_low_legality_is_flagged_as_unreliable():
    good = PlayerResult("clean", 100, 50, 5.0, 3.0, legality_rate=0.98)
    bad = PlayerResult("throttled", 100, -40, -4.0, 3.0, legality_rate=0.08)
    assert good.reliable() and not bad.reliable()
    text = format_results([good, bad])
    assert "UNRELIABLE" in text and "DATA NOT TRUSTWORTHY" in text


def test_margin_aware_elo_rewards_bigger_wins():
    binary = Elo(["a", "b"], k=8)
    margin = Elo(["a", "b"], k=8, margin_scale=50.0)
    for _ in range(10):
        binary.update_hand({"a": 500, "b": -500})   # a crushes b
        margin.update_hand({"a": 500, "b": -500})
    # With margin scaling and a big-chip win, 'a' should climb at least as fast.
    assert margin.rating["a"] >= binary.rating["a"] - 1e-9
    # And a tiny win should move margin-Elo less than a huge one.
    small = Elo(["a", "b"], k=8, margin_scale=50.0)
    for _ in range(10):
        small.update_hand({"a": 5, "b": -5})
    assert small.rating["a"] < margin.rating["a"]
