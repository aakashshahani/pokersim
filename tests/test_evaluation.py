"""The eval harness: zero-sum results, confidence intervals, variance reduction."""

from __future__ import annotations

import random

import pytest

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


def test_verdict_names_a_winner_only_when_significant_and_reliable():
    from pokersim.evaluation import PlayerResult, verdict

    noisy = PlayerResult("llm", 60, 10, bb_per_100=5.0, ci95=300.0, legality_rate=1.0)
    assert "no significant difference" in verdict(noisy) and "beats" not in verdict(noisy)
    limited = PlayerResult("llm", 60, 900, bb_per_100=80.0, ci95=10.0, legality_rate=0.5)
    assert "unreliable" in verdict(limited) and "beats" not in verdict(limited)
    assert "beats the field" in verdict(PlayerResult("a", 600, 900, 80.0, 10.0, 1.0))
    assert "loses to the field" in verdict(PlayerResult("a", 600, -900, -80.0, 10.0, None))


def test_a_single_block_is_never_significant():
    from pokersim.agents import EquitySeat
    from pokersim.evaluation import run_match

    players = [EquitySeat(f"p{i}", iters=30, rng=random.Random(i)) for i in range(2)]
    results = run_match(players, 1, stack=100, seed=0, duplicate=False)
    assert all(not r.significant() for r in results)


def test_gauntlet_does_not_call_noise_a_win(monkeypatch, capsys):
    import importlib.util
    import sys
    from pathlib import Path

    from pokersim.agents.llm import LLMClient

    monkeypatch.setattr(LLMClient, "chat", lambda self, system, user, **k: '{"action": "check_call"}')
    path = Path(__file__).resolve().parent.parent / "scripts" / "gauntlet.py"
    spec = importlib.util.spec_from_file_location("gauntlet_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(sys, "argv", ["gauntlet.py", "--model", "ollama:fake", "--hands", "1", "--baselines", "1"])
    mod.main()
    last = capsys.readouterr().out.strip().splitlines()[-1]
    assert "no significant difference" in last and "beats" not in last and "loses to" not in last


def test_ci95_is_1_96_standard_errors_in_bb_per_100():
    from types import SimpleNamespace

    from pokersim.evaluation import _summarize

    blocks = [10, -10, 20, 0]                    # mean 5, sample variance 500/3
    r = _summarize(SimpleNamespace(name="p"), blocks, bb=2, block_size=1)
    sem = (500 / 3) ** 0.5 / 4 ** 0.5
    assert r.bb_per_100 == 250.0                 # 5 chips/hand = 2.5 bb/hand
    assert r.ci95 == pytest.approx(1.96 * sem / 2 * 100)


def test_duplicate_mode_replays_each_deck_once_per_seat_rotation(monkeypatch):
    from types import SimpleNamespace

    import pokersim.evaluation as evaluation

    calls = []

    def fake_hand(lineup, stacks, blinds, *, seed, **_):
        calls.append(([p.name for p in lineup], seed))
        return SimpleNamespace(payoffs=[3, -1, -2])   # the deck favours seat 0

    monkeypatch.setattr(evaluation, "_run_hand_graph", lambda: fake_hand)
    players = [SimpleNamespace(name=n) for n in "ABC"]
    results = evaluation.run_match(players, 2, seed=7, duplicate=True)
    assert calls == [(["A", "B", "C"], 7), (["B", "C", "A"], 7), (["C", "A", "B"], 7),
                     (["A", "B", "C"], 8), (["B", "C", "A"], 8), (["C", "A", "B"], 8)]
    # Every player sat in every seat of every deck, so the deck's bias cancels out.
    assert all(r.total_net == 0 and r.hands == 6 for r in results)
