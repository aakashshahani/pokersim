"""Elo ratings: a consistent winner rises, a consistent loser falls, order is sane."""

from __future__ import annotations

from pokersim.elo import Elo


def test_a_consistent_winner_gains_rating():
    e = Elo(["win", "mid", "lose"])
    for _ in range(40):
        e.update_hand({"win": 100, "mid": 0, "lose": -100})
    r = dict(e.standings())
    assert r["win"] > 1500 > r["lose"]
    assert r["win"] > r["mid"] > r["lose"]
    assert e.hands == 40


def test_equal_results_leave_ratings_flat():
    e = Elo(["a", "b"])
    for _ in range(20):
        e.update_hand({"a": 0, "b": 0})   # ties every hand
    assert abs(e.rating["a"] - 1500) < 1e-6
    assert abs(e.rating["b"] - 1500) < 1e-6


def test_ratings_are_roughly_zero_sum_around_the_start():
    e = Elo(["a", "b", "c"])
    for i in range(30):
        e.update_hand({"a": 10, "b": -5, "c": -5})
    total = sum(e.rating.values())
    assert abs(total - 3 * 1500) < 1e-6  # pairwise updates conserve total rating
