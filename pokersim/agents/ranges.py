"""Estimate what range of hands each live opponent is likely holding.

Turns public signals, how loose a player has been (from memory) and what they have done
this very hand (from the betting history), into a range fraction per opponent (0.2 = they
would play the top 20% of hands here). Those fractions feed `range_equity`, so the hero's
equity reflects who is actually in the pot rather than assuming random cards.

Uses only public information, so it never peeks at anyone's cards.
"""

from __future__ import annotations

from ..types import SeatView


def estimate_opponent_ranges(view: SeatView, memory=None) -> list[float]:
    """One range fraction per live opponent, in the same order as `view.opponent_names()`."""
    raised, called = set(), set()
    for e in view.history:
        t = e["action"]["type"]
        if t == "raise":
            raised.add(e["name"])
        elif t == "check_call":
            called.add(e["name"])

    fracs: list[float] = []
    for name in view.opponent_names():
        # Baseline range = how wide this player usually plays (their VPIP), if we know it.
        base = 0.55
        if memory is not None:
            s = memory.stats.get(name)
            if s and s.decisions >= 4:
                base = s.vpip_pct() or base

        if name in raised:
            frac = min(base, 0.22)   # a raiser is stronger than their average range
        elif name in called:
            frac = base
        else:
            frac = min(1.0, base * 1.1)  # yet to act / just posted: a touch wider
        fracs.append(max(0.05, min(1.0, frac)))
    return fracs
