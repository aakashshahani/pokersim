"""A human-controlled seat.

Phase 0 keeps this headless and testable: the seat is handed an `input_fn` that,
given the `SeatView`, returns an `Action`. In the terminal demo that function reads
from stdin; in the future web UI it will resolve a WebSocket prompt. Either way the
orchestrator is unchanged — a human is just another Seat. This is what makes
"you can play too" a configuration choice rather than a rewrite.
"""

from __future__ import annotations

from collections.abc import Callable

from ..types import Action, ActionType, SeatView
from .base import Seat


class HumanSeat(Seat):
    def __init__(self, name: str, input_fn: Callable[[SeatView], Action] | None = None) -> None:
        super().__init__(name)
        self._input_fn = input_fn or _terminal_prompt

    def decide(self, view: SeatView) -> Action:
        return self._input_fn(view)


def _terminal_prompt(view: SeatView) -> Action:
    """Default stdin prompt. Deliberately simple; the web UI will replace it."""
    legal = view.legal
    print(f"\n  Your cards: {' '.join(view.hole_cards)}   Board: {' '.join(view.board) or '-'}")
    print(f"  Pot: {view.pot}   To call: {legal.to_call}")
    opts = []
    if legal.can_fold:
        opts.append("(f)old")
    if legal.can_check_call:
        opts.append("(c)heck/call")
    if legal.can_raise:
        opts.append(f"(r)aise {legal.min_raise_to}-{legal.max_raise_to}")
    while True:
        choice = input(f"  {'  '.join(opts)} > ").strip().lower()
        if choice.startswith("f") and legal.can_fold:
            return Action(ActionType.FOLD)
        if choice.startswith("c") and legal.can_check_call:
            return Action(ActionType.CHECK_CALL)
        if choice.startswith("r") and legal.can_raise:
            parts = choice.split()
            try:
                amount = int(parts[1]) if len(parts) > 1 else legal.min_raise_to
            except ValueError:
                print("  that isn't a number")
                continue
            return Action(ActionType.RAISE, max(legal.min_raise_to, min(legal.max_raise_to, amount)))
        print("  invalid — try again")
