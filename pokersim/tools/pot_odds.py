"""Pot odds: the break-even math for calling a bet.

If you must put in `to_call` chips to win a pot that already holds `pot` chips, you
need to win at least `to_call / (pot + to_call)` of the time for the call to break
even. Compare that number to your equity to know whether a call is profitable.
"""

from __future__ import annotations


def pot_odds(to_call: int, pot: int) -> float:
    """The fraction of the final pot you are risking. Same value as required equity."""
    if to_call <= 0:
        return 0.0
    return to_call / (pot + to_call)


def required_equity(to_call: int, pot: int) -> float:
    """Minimum equity needed to make calling `to_call` into `pot` break even."""
    return pot_odds(to_call, pot)
