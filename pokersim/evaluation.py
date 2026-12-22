"""The evaluation harness: turn noisy leaderboards into real numbers.

Poker has brutal variance, so a raw "who won" over a few hands means nothing. This
harness produces defensible results:

  * bb/100 (big blinds won per 100 hands) per player, the standard win-rate unit,
  * a 95% confidence interval on each, so you can see whether a difference is real,
  * duplicate-hand variance reduction: every deck is replayed with the seat lineup
    rotated, so each player faces the same cards from each position and raw card luck
    cancels out. This is the same trick duplicate bridge uses, and it cuts the hands
    needed for a given confidence dramatically,
  * legality rate for LLM seats (how often the model proposed a legal action), a key
    quality signal that is separate from win rate.

Hands use a fixed reset stack (a cash-game format) so each hand is an independent
sample and the statistics are clean. Everything is seeded and reproducible.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .seats.base import Seat


@dataclass
class PlayerResult:
    name: str
    hands: int
    total_net: int
    bb_per_100: float
    ci95: float                 # plus/minus, in bb/100
    legality_rate: float | None  # None for non-LLM seats
    network_failure_rate: float = 0.0  # share of decisions lost because the model could not be reached

    def significant(self) -> bool:
        """Is this win rate distinguishable from break-even at 95%?"""
        return abs(self.bb_per_100) > self.ci95

    def reliable(self) -> bool:
        """False if too many decisions were not the model's own legal action (it could not
        be reached, or answered badly), which means the win rate reflects forced folds,
        not play, and should not be trusted."""
        return self.legality_rate is None or self.legality_rate >= 0.9


def _deck_seed(seed: int, hand: int) -> int:
    """A deck seed that belongs to this match alone. With seed + hand, matches run with
    seeds 0 and 1 would share all but one of their decks, so repeating a match with a new
    seed to check a result would mostly replay the same cards."""
    return random.Random(f"{seed}:{hand}").getrandbits(64)


# 97.5% points of Student's t for 1 to 30 degrees of freedom.
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228,
         2.201, 2.179, 2.160, 2.145, 2.131, 2.120, 2.110, 2.101, 2.093, 2.086,
         2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t975(df: int) -> float:
    """How many standard errors a 95% interval spans when the spread is itself estimated
    from df + 1 blocks. 1.96 is right only for many blocks: with 6 it should be 2.57, so
    using 1.96 there calls too many results significant. Beyond the table, the usual
    series in 1/df around the normal value (right to 3 decimals). Written out because
    the package also runs in the browser, without SciPy."""
    if df <= len(_T975):
        return _T975[df - 1]
    z = 1.959964
    return z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)


def run_match(
    players: list[Seat],
    base_hands: int = 200,
    *,
    stack: int = 200,
    bb: int = 2,
    seed: int = 0,
    duplicate: bool = True,
    memory=None,
    history=None,
) -> list[PlayerResult]:
    """Play a measured match and return per-player results.

    With `duplicate` on, each of `base_hands` decks is played `len(players)` times with
    the lineup rotated, so total hands per player is base_hands * len(players).
    """
    n = len(players)
    block_size = n if duplicate else 1
    # One "block" per base deck. In duplicate mode a block is the player's summed net
    # across all n rotations of the same deck, so card luck is balanced within it and
    # the block score reflects skill. Statistics are computed over blocks, which is what
    # actually delivers the variance reduction.
    blocks: dict[str, list[int]] = {p.name: [] for p in players}

    for b in range(base_hands):
        block_net = {p.name: 0 for p in players}
        rotations = range(n) if duplicate else (b % n,)
        for rot in rotations:
            lineup = players[rot:] + players[:rot]
            # Same seed => same deck across the rotations of this base hand.
            result = _run_hand_graph()(
                lineup, [stack] * n, (1, bb),
                seed=_deck_seed(seed, b), memory=memory, history=history,
            )
            for pos, p in enumerate(lineup):
                block_net[p.name] += result.payoffs[pos]
        for p in players:
            blocks[p.name].append(block_net[p.name])

    return [_summarize(p, blocks[p.name], bb, block_size) for p in players]


def _summarize(player: Seat, blocks: list[int], bb: int, block_size: int) -> PlayerResult:
    nb = len(blocks)
    total = sum(blocks)
    total_hands = nb * block_size
    per_hand_mean = total / total_hands if total_hands else 0.0
    bb100 = per_hand_mean / bb * 100

    # Confidence interval from the spread of block scores (the reduced-variance unit).
    if nb > 1:
        mean_block = total / nb
        var = sum((x - mean_block) ** 2 for x in blocks) / (nb - 1)
        sem_block = (var ** 0.5) / (nb ** 0.5)
        ci95 = t975(nb - 1) * (sem_block / block_size) / bb * 100
    else:
        ci95 = math.inf   # one block has no spread to measure: nothing is significant

    legality = player.legality_rate() if hasattr(player, "legality_rate") else None
    decisions = getattr(player, "n_decisions", 0)
    lost = getattr(player, "n_network_failures", 0) / decisions if decisions else 0.0
    return PlayerResult(player.name, total_hands, total, bb100, ci95, legality, lost)


def verdict(r: PlayerResult, field: str = "the field") -> str:
    """One honest sentence about a result: a winner or loser only when the interval
    excludes break-even and the seat actually played (not folded for it)."""
    if not r.reliable():
        return (f"{r.name}: unreliable, {r.legality_rate:.0%} legal actions "
                f"({r.network_failure_rate:.0%} of decisions lost to network failures); ignore this run")
    if not r.significant():
        return (f"{r.name}: no significant difference from {field} "
                f"({r.bb_per_100:+.1f} bb/100, +/- {r.ci95:.1f}); play more hands to tell")
    word = "beats" if r.bb_per_100 > 0 else "loses to"
    return f"{r.name} {word} {field} at {r.bb_per_100:+.1f} bb/100 (+/- {r.ci95:.1f})"


def format_results(results: list[PlayerResult]) -> str:
    """A readable leaderboard, sorted by win rate, with confidence intervals."""
    rows = sorted(results, key=lambda r: r.bb_per_100, reverse=True)
    out = [f"{'player':<26}{'hands':>7}{'bb/100':>10}{'  95% CI':>12}{'  legal%':>9}"]
    out.append("-" * 66)
    corrupted = False
    for r in rows:
        legal = f"{r.legality_rate:.0%}" if r.legality_rate is not None else "-"
        star = " *" if r.significant() else ""
        flag = "  !! UNRELIABLE" if not r.reliable() else ""
        corrupted = corrupted or not r.reliable()
        out.append(
            f"{r.name:<26}{r.hands:>7}{r.bb_per_100:>10.1f}"
            f"{'  +/- ' + format(r.ci95, '.1f'):>12}{legal:>9}{star}{flag}"
        )
    out.append("(* = win rate is statistically distinguishable from break-even)")
    if corrupted:
        out.append("(!! = under 90% legal actions, the rest were forced fallbacks: DATA NOT TRUSTWORTHY)")
    return "\n".join(out)


def _run_hand_graph():
    """The LangGraph runner, imported when a match is actually played so that
    importing the package doesn't require LangGraph."""
    from .graph import run_hand_graph
    return run_hand_graph
