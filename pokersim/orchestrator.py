"""The game loop.

This is a plain function today, but it is deliberately shaped like a state machine:
"whose turn is it → hand them their view → apply their action → repeat". When we add
LangGraph in Phase 2, this loop becomes the graph; the seat contract does not change.
"""

from __future__ import annotations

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

    `seed` makes the deal reproducible (PokerHand seeds the deck itself, without
    touching the process-wide random state): the same seed yields the same cards,
    which the eval harness's duplicate replays depend on.
    """
    if len(seats) != len(starting_stacks):
        raise ValueError("seats and starting_stacks must be the same length")

    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])

    while hand.running:
        seat_idx = hand.actor
        assert seat_idx is not None
        view = hand.build_view(seat_idx)
        action = seats[seat_idx].decide(view)
        hand.apply(action)  # validates and records to hand.action_log

    return HandResult(
        payoffs=hand.payoffs(),
        final_stacks=hand.final_stacks(),
        board=hand.board(),
        actions=hand.action_log,
    )
