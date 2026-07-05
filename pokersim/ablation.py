"""Ablation: does table talk actually change how agents play, or is it just flavor?

The honest way to answer that is to run the *same* hands twice, once with the table-talk
channel wired in and once without, holding everything else identical (same deck seeds,
same seeds for each agent's Monte Carlo, temperature 0 so the model is deterministic), and
then measure how often a decision differed. If talk changes nothing, the divergence is 0
and we should call it flavor. If it moves decisions, that is a real, measurable effect.

`action_divergence` is a pure function so the measurement is testable without a model.
"""

from __future__ import annotations

from .graph import run_hand_graph
from .seats.base import Seat


def play_records(seats: list[Seat], hands: int, *, stack: int = 400,
                 blinds: tuple[int, int] = (1, 2), seed: int = 0) -> list[dict]:
    """Play `hands` hands (fixed reset stacks) and return each hand's record."""
    records = []
    for h in range(hands):
        r = run_hand_graph(seats, [stack] * len(seats), blinds, seed=seed + h, hand_number=h)
        records.append(r.record)
    return records


def action_divergence(recs_a: list[dict], recs_b: list[dict]) -> float:
    """Fraction of decisions that differ between two runs of the same hands.

    Hands are matched by hand number; within a hand, actions are compared in order.
    A different action (or a differing number of actions) counts as divergence.
    """
    by_a = {r["hand_number"]: r["actions"] for r in recs_a}
    by_b = {r["hand_number"]: r["actions"] for r in recs_b}
    total = diff = 0
    for h in set(by_a) & set(by_b):
        a, b = by_a[h], by_b[h]
        for i in range(min(len(a), len(b))):
            total += 1
            if a[i]["name"] != b[i]["name"] or a[i]["action"] != b[i]["action"]:
                diff += 1
        extra = abs(len(a) - len(b))  # different length = the hand played out differently
        total += extra
        diff += extra
    return diff / total if total else 0.0
