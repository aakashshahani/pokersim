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

from dataclasses import dataclass, field


@dataclass
class Elo:
    names: list[str]
    start: float = 1500.0
    k: float = 6.0
    rating: dict[str, float] = field(default_factory=dict)
    hands: int = 0

    def __post_init__(self) -> None:
        for n in self.names:
            self.rating.setdefault(n, self.start)

    def update_hand(self, results: dict[str, int]) -> None:
        """Update ratings from one hand's net chips per player (pairwise)."""
        names = list(results)
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                a, b = names[i], names[j]
                exp_a = 1.0 / (1.0 + 10 ** ((self.rating[b] - self.rating[a]) / 400.0))
                if results[a] > results[b]:
                    score_a = 1.0
                elif results[a] < results[b]:
                    score_a = 0.0
                else:
                    score_a = 0.5
                self.rating[a] += self.k * (score_a - exp_a)
                self.rating[b] += self.k * ((1.0 - score_a) - (1.0 - exp_a))
        self.hands += 1

    def standings(self) -> list[tuple[str, float]]:
        return sorted(self.rating.items(), key=lambda kv: kv[1], reverse=True)
