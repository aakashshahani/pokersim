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


def test_ladder_persists_and_accumulates_across_runs(tmp_path):
    path = tmp_path / "ladder.json"
    e1 = Elo.load(path, ["a", "b"])          # fresh
    for _ in range(20):
        e1.update_hand({"a": 100, "b": -100})
    e1.save(path)

    # A second run loads the saved ratings and keeps building on them.
    e2 = Elo.load(path, ["a", "b", "c"])      # "c" is new, starts at 1500
    assert e2.rating["a"] > 1500 and e2.rating["c"] == 1500
    assert e2.hands == 20
    for _ in range(20):
        e2.update_hand({"a": 100, "b": -100})
    assert e2.rating["a"] > e1.rating["a"]   # "a" keeps climbing across runs


def test_ratings_are_roughly_zero_sum_around_the_start():
    e = Elo(["a", "b", "c"])
    for _ in range(30):
        e.update_hand({"a": 10, "b": -5, "c": -5})
    total = sum(e.rating.values())
    assert abs(total - 3 * 1500) < 1e-6  # pairwise updates conserve total rating


def test_a_hands_update_does_not_depend_on_player_order():
    """Every pair is scored against the ratings from before the hand, so listing the
    same results in a different order gives the same new ratings."""
    import itertools

    results = {"a": 30, "b": -10, "c": -20, "d": 0}
    outcomes = set()
    for order in itertools.permutations(results):
        e = Elo(list(results))
        e.rating.update({"a": 1550.0, "b": 1480.0, "c": 1500.0, "d": 1510.0})
        e.update_hand({n: results[n] for n in order})
        outcomes.add(tuple(round(e.rating[n], 9) for n in sorted(results)))
    assert len(outcomes) == 1


def test_an_update_moves_ratings_by_exactly_k_times_the_surprise():
    elo = Elo(["a", "b"], k=6.0)
    elo.update_hand({"a": 10, "b": -10})
    assert elo.rating["a"] == 1503.0 and elo.rating["b"] == 1497.0   # 6 * (1 - 0.5)
    elo.update_hand({"a": 10, "b": -10})
    expected = 1.0 / (1.0 + 10 ** ((1497.0 - 1503.0) / 400.0))
    assert elo.rating["a"] == 1503.0 + 6.0 * (1 - expected)
    assert elo.rating["b"] == 1497.0 - 6.0 * (1 - expected)
