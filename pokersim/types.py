"""Core data types shared across the simulator.

These are deliberately plain and serializable: a `SeatView` is the *only* thing a
seat (human, scripted bot, or later an LLM agent) is ever handed. If a piece of
information is not on the `SeatView`, the seat cannot act on it. That is what
guarantees no seat can peek at another seat's hole cards.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class ActionType(Enum):
    FOLD = "fold"
    CHECK_CALL = "check_call"
    RAISE = "raise"  # `amount` is the TOTAL chips to raise *to*, not the increment


@dataclass(frozen=True)
class Action:
    type: ActionType
    amount: int | None = None  # required for RAISE, ignored otherwise

    def __str__(self) -> str:
        if self.type is ActionType.RAISE:
            return f"raise to {self.amount}"
        return self.type.value


@dataclass(frozen=True)
class LegalActions:
    """What the current actor is actually allowed to do, straight from the engine."""

    can_fold: bool
    can_check_call: bool
    can_raise: bool
    to_call: int              # chips needed to call (0 means checking is free)
    min_raise_to: int | None  # None when raising is not permitted
    max_raise_to: int | None


@dataclass(frozen=True)
class SeatView:
    """Everything one seat is allowed to know when it is their turn.

    Crucially: `hole_cards` is *only this seat's* cards. Opponents appear in
    `opponents` with card counts but never card values.
    """

    seat_index: int
    street: str                       # "preflop" | "flop" | "turn" | "river"
    hole_cards: tuple[str, ...]       # this seat's own cards, e.g. ("Ah", "Kd")
    board: tuple[str, ...]            # community cards visible to everyone
    stacks: tuple[int, ...]           # chips behind, indexed by seat
    bets: tuple[int, ...]             # chips in front (this street), indexed by seat
    pot: int                          # total committed chips across all seats
    active: tuple[bool, ...]          # still in the hand? indexed by seat
    button: int                       # dealer button seat index
    blinds: tuple[int, ...]           # (small blind, big blind)
    legal: LegalActions
    names: tuple[str, ...] = ()        # player identity per seat, for memory/reads
    history: tuple[dict, ...] = ()     # public betting actions so far this hand

    @property
    def num_seats(self) -> int:
        return len(self.stacks)

    @property
    def seat_name(self) -> str:
        return self.names[self.seat_index] if self.names else f"seat{self.seat_index}"

    def opponent_names(self) -> list[str]:
        """Identities of the live opponents (never includes this seat)."""
        if not self.names:
            return [f"seat{i}" for i in range(self.num_seats) if i != self.seat_index]
        return [
            self.names[i]
            for i in range(self.num_seats)
            if i != self.seat_index and self.active[i]
        ]


@dataclass
class HandResult:
    """Outcome of a single hand, for persistence / eval later."""

    payoffs: list[int]                # net chips per seat (sums to 0)
    final_stacks: list[int]
    board: list[str]
    actions: list[dict] = field(default_factory=list)  # serializable action entries
    record: dict | None = None        # full hand-history record (players, showdown, ...)
