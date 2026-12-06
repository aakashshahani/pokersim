"""Session: persistent stacks across many hands, with players busting out.

Until now every hand started fresh at the same stack. A Session keeps each player's
chips between hands, moves the button, and drops anyone who reaches zero. That turns a
pile of independent hands into a real game with stakes: stacks matter, short stacks get
desperate, and players actually bust. Run it to completion and it is a single-table
tournament (a "sit and go") with one winner.

Stacks are tracked by player name, so the shared TableMemory keeps building an accurate
read on each player even as seats change and the field shrinks.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .chat import TableChat
from .graph import run_hand_graph
from .memory import TableMemory
from .seats.base import Seat
from .types import HandResult


@dataclass
class Session:
    seats: list[Seat]
    starting_stack: int = 1000
    blinds: tuple[int, int] = (1, 2)
    memory: TableMemory | None = None
    chat: TableChat | None = None
    history: object | None = None  # optional HandHistory to record every hand

    stacks: dict[str, int] = field(default_factory=dict)
    hand_count: int = 0
    busted_order: list[str] = field(default_factory=list)  # earliest-out first

    def __post_init__(self) -> None:
        if len(self.seats) < 2:
            raise ValueError("a session needs at least 2 players")
        if not self.stacks:
            self.stacks = {s.name: self.starting_stack for s in self.seats}

    def alive_names(self) -> list[str]:
        return [s.name for s in self.seats if self.stacks[s.name] > 0]

    def over(self) -> bool:
        return len(self.alive_names()) < 2

    def play_hand(self, *, seed: int | None = None) -> HandResult | None:
        """Play one hand among the surviving players. Returns None if the game is over."""
        if self.over():
            return None

        alive = [s for s in self.seats if self.stacks[s.name] > 0]
        # Rotate the blind order each hand so position evens out over the session.
        k = self.hand_count % len(alive)
        table = alive[k:] + alive[:k]
        table_stacks = [self.stacks[s.name] for s in table]

        result = run_hand_graph(
            table, table_stacks, self.blinds,
            seed=seed, memory=self.memory,
            history=self.history, hand_number=self.hand_count,
        )

        # Settle stacks and detect fresh bust-outs.
        for s, final in zip(table, result.final_stacks, strict=True):
            self.stacks[s.name] = final
        if self.memory is not None:
            self.memory.record_result(
                {s.name: p for s, p in zip(table, result.payoffs, strict=True)}, bb=self.blinds[1]
            )
        # Players busting on the same hand: whoever started it with fewer chips
        # went out first (finishes lower), the standard tournament tie-break —
        # not whatever order they happened to sit in.
        start = {s.name: st for s, st in zip(table, table_stacks, strict=True)}
        fresh = [s.name for s in table
                 if self.stacks[s.name] == 0 and s.name not in self.busted_order]
        self.busted_order.extend(sorted(fresh, key=lambda n: start[n]))

        self.hand_count += 1
        return result

    def run(self, max_hands: int | None = None, *, seed: int = 0) -> list[tuple[int, str, int]]:
        """Play until one player remains (or max_hands). Returns final standings as
        (place, name, chips), place 1 = winner."""
        while not self.over() and (max_hands is None or self.hand_count < max_hands):
            self.play_hand(seed=seed + self.hand_count)
        return self.standings()

    def standings(self) -> list[tuple[int, str, int]]:
        survivors = sorted(
            (s.name for s in self.seats if self.stacks[s.name] > 0),
            key=lambda n: self.stacks[n], reverse=True,
        )
        # Winners first (most chips), then the busted players in reverse bust order.
        order = survivors + list(reversed(self.busted_order))
        return [(place, name, self.stacks[name]) for place, name in enumerate(order, start=1)]
