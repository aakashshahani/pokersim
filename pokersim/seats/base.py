"""The Seat abstraction — the single most important design decision in Phase 0.

A "seat" is anything that can look at a `SeatView` and return an `Action`. That is
the *entire* contract. Because of it:

  * a human clicking buttons,
  * a scripted bot replaying a fixed line,
  * a random legal bot,
  * and (Phase 1+) an LLM agent that calls tools before deciding

are all interchangeable. The orchestrator never knows or cares which is which, so
"AI vs AI", "human vs AI", and mixed tables are the same table with different seats.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..types import Action, SeatView


class Seat(ABC):
    """Base class for every kind of player."""

    def __init__(self, name: str) -> None:
        self.name = name

    @abstractmethod
    def decide(self, view: SeatView) -> Action:
        """Return a legal action given only what this seat is allowed to see."""

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name!r})"
