"""Elo ratings for poker agents.

bb/100 with confidence intervals (see evaluation.py) is the statistically clean way to
compare a fixed field. Elo is the complementary view: a single evolving skill number per
agent that stays comparable as different agents face each other over many hands, which is
what you want for a running "which persona / which model plays best" ladder.

Poker is multiplayer, so each hand is scored as a set of pairwise outcomes: for every pair
of players in the hand, whoever netted more chips "beats" the other (equal nets are a
draw), and both ratings nudge toward the result. Over many hands this settles into a
transitive ranking. A small K keeps it stable given how many pairwise updates each hand
produces.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Elo:
    names: list[str]
    start: float = 1500.0
    k: float = 6.0
    margin_scale: float = 0.0   # >0 = margin-aware (bigger chip wins move ratings more)
    rating: dict[str, float] = field(default_factory=dict)
    hands: int = 0

    def __post_init__(self) -> None:
        for n in self.names:
            self.rating.setdefault(n, self.start)

    def update_hand(self, results: dict[str, int]) -> None:
        """Update ratings from one hand's net chips per player (pairwise).

        Every pair is scored against the ratings from BEFORE the hand and the
        changes are applied together, so the result doesn't depend on the order
        players appear in ``results`` (updating in place let earlier pairs shift
        the expectations used for later ones)."""
        for n in results:
            self.rating.setdefault(n, self.start)
        before = dict(self.rating)
        delta = dict.fromkeys(results, 0.0)
        names = list(results)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                exp_a = 1.0 / (1.0 + 10 ** ((before[b] - before[a]) / 400.0))
                if self.margin_scale > 0:
                    # Smoothly reward the size of the win, not just who won.
                    score_a = 0.5 + 0.5 * math.tanh((results[a] - results[b]) / self.margin_scale)
                elif results[a] > results[b]:
                    score_a = 1.0
                elif results[a] < results[b]:
                    score_a = 0.0
                else:
                    score_a = 0.5
                delta[a] += self.k * (score_a - exp_a)
                delta[b] -= self.k * (score_a - exp_a)
        for n, d in delta.items():
            self.rating[n] += d
        self.hands += 1

    def standings(self) -> list[tuple[str, float]]:
        return sorted(self.rating.items(), key=lambda kv: kv[1], reverse=True)

    # --- persistence: keep a ladder across runs instead of resetting to 1500 -------

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps({"rating": self.rating, "hands": self.hands}, indent=2))

    @classmethod
    def load(cls, path: str | Path, names: list[str], **kw) -> "Elo":
        """Load an existing ladder and add any new names at the starting rating."""
        e = cls(names, **kw)
        p = Path(path)
        if p.exists():
            data = json.loads(p.read_text())
            e.rating.update(data.get("rating", {}))
            for nm in names:                       # new players start fresh
                e.rating.setdefault(nm, e.start)
            e.hands = data.get("hands", 0)
        return e
