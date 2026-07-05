"""The game loop.

This is a plain function today, but it is deliberately shaped like a state machine:
"whose turn is it → hand them their view → apply their action → repeat". When we add
LangGraph in Phase 2, this loop becomes the graph; the seat contract does not change.
"""

from __future__ import annotations

import random

from .engine import PokerHand
from .seats.base import Seat
from .types import HandResult


def play_hand(
    seats: list[Seat],
    starting_stacks: list[int],
    blinds: tuple[int, int] = (1, 2),
    *,
    seed: int | None = None,
) -> HandResult:
    """Play one full hand to completion and return the result.

    `seed` makes the deal reproducible: seeding the global RNG that pokerkit's deck
    draws from means the same seed yields the same cards — essential for the eval
    harness and for variance-reduced model-vs-model comparisons later.
    """
    if len(seats) != len(starting_stacks):
        raise ValueError("seats and starting_stacks must be the same length")

    if seed is not None:
        random.seed(seed)

    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])
    log: list[dict] = []

    while hand.running:
        seat_idx = hand.actor
        assert seat_idx is not None
        view = hand.build_view(seat_idx)
        action = seats[seat_idx].decide(view)
        hand.apply(action)  # validates; raises IllegalActionError on a bad move
        log.append({
            "seat": seat_idx,
            "name": view.seat_name,
            "street": view.street,
            "action": {"type": action.type.value, "amount": action.amount},
        })

    return HandResult(
        payoffs=hand.payoffs(),
        final_stacks=hand.final_stacks(),
        board=hand.board(),
        actions=log,
    )
