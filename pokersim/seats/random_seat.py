"""A seat that picks a uniformly random *legal* action.

Useful as a filler opponent and as a fuzzer: run thousands of hands of random
seats and assert the engine never crashes and chips always conserve.
"""

from __future__ import annotations

import random

from ..types import Action, ActionType, SeatView
from .base import Seat


class RandomSeat(Seat):
    def __init__(self, name: str, rng: random.Random | None = None) -> None:
        super().__init__(name)
        self._rng = rng or random.Random()

    def decide(self, view: SeatView) -> Action:
        legal = view.legal
        choices: list[Action] = []
        if legal.can_fold:
            choices.append(Action(ActionType.FOLD))
        if legal.can_check_call:
            choices.append(Action(ActionType.CHECK_CALL))
        if legal.can_raise and legal.min_raise_to is not None:
            amount = self._rng.randint(legal.min_raise_to, legal.max_raise_to)
            choices.append(Action(ActionType.RAISE, amount))
        # There is always at least one legal action while it is our turn.
        return self._rng.choice(choices)
