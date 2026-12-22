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
from ..tools import call_price, monte_carlo_equity, range_equity
from ..types import Action, ActionType, SeatView
from .ranges import estimate_opponent_ranges


class EquitySeat(Seat):
    def __init__(
        self,
        name: str,
        aggression: float = 0.5,
        looseness: float = 0.5,
        iters: int = 1500,
        rng: random.Random | None = None,
        memory=None,
    ) -> None:
        super().__init__(name)
        self.aggression = aggression  # 0 = timid, 1 = pushy; shifts sizing/continue bars
        self.looseness = looseness    # 0 = only premiums preflop, 1 = almost any two
        self.iters = iters
        self._rng = rng or random.Random()
        self.memory = memory          # optional, for range-aware equity from reads
        self.last_reasoning: str = ""  # a short rationale, so the UI panel has content

    def decide(self, view: SeatView) -> Action:
        if view.street == "preflop":
            return self._preflop(view)
        return self._postflop(view)

    def _preflop(self, view: SeatView) -> Action:
        """Select a starting hand by its heads-up strength, gated by looseness.

        This is what a real player does first: fold junk before the flop. Tight personas
        need a strong hand to enter; loose ones play wide. Without this, the bot just
        called on pot odds and every persona looked identical.
        """
        legal = view.legal
        # Heads-up equity is a good proxy for raw preflop hand strength (AA ~0.85,
        # AKs ~0.67, K2o ~0.35, 72o ~0.30).
        strength = monte_carlo_equity(view.hole_cards, (), 1, max(200, self.iters // 3), self._rng)
        # Position: the button (last seat) acts last after the flop and can play wider;
        # early seats out of position should tighten up. seat/(n-1): 0=SB .. 1=button.
        pos = view.seat_index / max(1, view.num_seats - 1)
        enter = 0.60 - 0.24 * self.looseness - 0.06 * pos   # ~6% looser on the button
        self.last_reasoning = f"Hand strength {strength:.0%}, plays from {enter:.0%} up"

        if legal.to_call == 0:
            # Free to see a flop (big blind option): raise only genuine value.
            if strength >= enter + 0.12 and legal.can_raise:
                return self._sized_raise(view)
            return Action(ActionType.CHECK_CALL)
        if strength >= enter:
            if strength >= enter + 0.15 and legal.can_raise:
                return self._sized_raise(view)
            return Action(ActionType.CHECK_CALL)
        return Action(ActionType.FOLD) if legal.can_fold else Action(ActionType.CHECK_CALL)

    def _postflop(self, view: SeatView) -> Action:
        legal = view.legal
        # Range-aware: weight opponents by the hands they'd actually play here.
        ranges = estimate_opponent_ranges(view, self.memory)
        equity = range_equity(view.hole_cards, view.board, ranges,
                              max(300, self.iters // 3), self._rng)
        who = "1 opponent" if len(ranges) == 1 else f"{len(ranges)} opponents"
        self.last_reasoning = f"About {equity:.0%} to win against {who}"

        # A higher aggression lowers the bar for continuing and for raising.
        value_bar = 0.72 - 0.15 * self.aggression   # raise for value above this
        bet_bar = 0.60 - 0.15 * self.aggression     # bet a checked pot above this

        if legal.to_call > 0:
            req = call_price(view)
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
