"""A seat that replays a fixed list of actions — the workhorse for testing.

Scripted seats let us construct exact scenarios (e.g. a three-way all-in that
creates side pots) deterministically, with no AI and no randomness, so we can
assert the engine does the right thing.
"""

from __future__ import annotations

from collections.abc import Iterable

from ..types import Action, ActionType, SeatView
from .base import Seat


class ScriptedSeat(Seat):
    def __init__(self, name: str, actions: Iterable[Action]) -> None:
        super().__init__(name)
        self._actions = list(actions)
        self._i = 0

    def decide(self, view: SeatView) -> Action:
        if self._i >= len(self._actions):
            # Ran out of script — default to the cheapest legal action so tests
            # fail loudly on logic, not on IndexError.
            return Action(ActionType.CHECK_CALL) if view.legal.can_check_call else Action(ActionType.FOLD)
        action = self._actions[self._i]
        self._i += 1
        return action
