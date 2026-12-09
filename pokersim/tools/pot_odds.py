"""Pot odds: the break-even math for calling a bet.

If you must put in `to_call` chips to win a pot that already holds `pot` chips, you
need to win at least `to_call / (pot + to_call)` of the time for the call to break
even. Compare that number to your equity to know whether a call is profitable.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..types import SeatView


def pot_odds(to_call: int, pot: int) -> float:
    """The fraction of the final pot you are risking. Same value as required equity."""
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def required_equity(to_call: int, pot: int) -> float:
    """Minimum equity needed to make calling `to_call` into `pot` break even."""
    return pot_odds(to_call, pot)


def call_price(view: SeatView) -> float:
    """Required equity to call from `view`, counting only chips this seat can win.

    When a short stack faces a bet bigger than its stack, the part of each opponent's
    bet above what it can match goes to a side pot it can never win, so it comes out
    of the pot here. With deep stacks nothing changes: this is required_equity.
    """
    to_call = view.legal.to_call
    if to_call <= 0:
        return 0.0
    reach = view.bets[view.seat_index] + to_call
    unwinnable = sum(max(0, b - reach) for i, b in enumerate(view.bets) if i != view.seat_index)
    return required_equity(to_call, view.pot - unwinnable)
