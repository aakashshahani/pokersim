"""EquitySeat: a free, deterministic baseline that plays off the tools.

No LLM involved. It computes its equity, compares it to the pot odds, and acts on
simple thresholds. Two jobs:

  1. Prove the whole tool -> decision -> validation loop works with zero cost and no
     model, so the pipeline is testable for free.
  2. Serve as the honest baseline the eval harness scores LLM agents against. "Did
     the language model actually beat straightforward equity math?" is the question
     that makes model-vs-model results meaningful.
"""

from __future__ import annotations

import random

from ..seats.base import Seat
from ..tools import monte_carlo_equity, required_equity
from ..types import Action, ActionType, SeatView


class EquitySeat(Seat):
    def __init__(
        self,
        name: str,
        aggression: float = 0.5,
        iters: int = 1500,
        rng: random.Random | None = None,
    ) -> None:
        super().__init__(name)
        self.aggression = aggression  # 0 = timid, 1 = pushy; shifts thresholds
        self.iters = iters
        self._rng = rng or random.Random()
        self.last_reasoning: str = ""  # a short rationale, so the UI panel has content

    def decide(self, view: SeatView) -> Action:
        legal = view.legal
        n_opp = max(1, sum(view.active) - 1)
        equity = monte_carlo_equity(view.hole_cards, view.board, n_opp, self.iters, self._rng)
        self.last_reasoning = f"~{equity:.0%} equity vs {n_opp}"

        # A higher aggression lowers the bar for continuing and for raising.
        value_bar = 0.72 - 0.15 * self.aggression   # raise for value above this
        bet_bar = 0.60 - 0.15 * self.aggression     # bet a checked pot above this

        if legal.to_call > 0:
            req = required_equity(legal.to_call, view.pot)
            if equity >= req:
                if equity >= value_bar and legal.can_raise:
                    return self._sized_raise(view)
                return Action(ActionType.CHECK_CALL)  # profitable call
            return Action(ActionType.FOLD)  # calling is -EV

        # No bet to face: check for free unless we have enough to bet for value.
        if equity >= bet_bar and legal.can_raise:
            return self._sized_raise(view)
        return Action(ActionType.CHECK_CALL)

    def _sized_raise(self, view: SeatView) -> Action:
        """A roughly pot-fraction raise, clamped to the legal band."""
        legal = view.legal
        target = legal.min_raise_to + int(view.pot * (0.4 + 0.5 * self.aggression))
        amount = max(legal.min_raise_to, min(legal.max_raise_to, target))
        return Action(ActionType.RAISE, amount)
