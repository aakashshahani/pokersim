"""LangGraph orchestration of a poker hand.

A hand of poker is a turn-based state machine: whoever is to act takes an action, the
engine advances, and we repeat until the hand is over. That maps directly onto a
LangGraph StateGraph with one acting node and a conditional edge that either loops
back for the next actor or ends the hand.

This is the same control flow as `orchestrator.play_hand`, expressed as an explicit
graph over shared state. Doing it this way gives us a clean place to bolt on more
nodes later (the Phase 3 analyst/commentator becomes another node that observes the
same state), and it keeps the turn logic declarative.

The shared state also threads a TableMemory through every turn, so opponent stats are
updated as the hand plays and are available to seats on their next decision.
"""

from __future__ import annotations

import operator
import random
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .engine import PokerHand
from .memory import TableMemory
from .seats.base import Seat
from .types import Action, HandResult


class HandState(TypedDict, total=False):
    hand: PokerHand
    seats: list[Seat]
    memory: TableMemory | None
    log: Annotated[list[dict], operator.add]  # serializable action entries, accumulated
    running: bool


def _entry(seat: int, view, action: Action) -> dict:
    """A serializable record of one action, for history and eval."""
    return {
        "seat": seat,
        "name": view.seat_name,
        "street": view.street,
        "action": {"type": action.type.value, "amount": action.amount},
    }


def _act(state: HandState) -> dict[str, Any]:
    """One turn: ask the current seat, apply its action, update memory."""
    hand = state["hand"]
    seats = state["seats"]
    memory = state["memory"]

    seat = hand.actor
    assert seat is not None
    view = hand.build_view(seat)          # built before the action, so memory sees context
    action = seats[seat].decide(view)
    hand.apply(action)                    # validates; raises on an illegal move
    if memory is not None:
        memory.observe(view.seat_name, action, view)  # keyed by identity, not position

    return {"log": [_entry(seat, view, action)], "running": hand.running}


def _still_running(state: HandState) -> str:
    return "act" if state["running"] else END


_GRAPH = None


def _compiled():
    global _GRAPH
    if _GRAPH is None:
        g = StateGraph(HandState)
        g.add_node("act", _act)
        g.add_edge(START, "act")
        g.add_conditional_edges("act", _still_running, {"act": "act", END: END})
        _GRAPH = g.compile()
    return _GRAPH


def run_hand_graph(
    seats: list[Seat],
    starting_stacks: list[int],
    blinds: tuple[int, int] = (1, 2),
    *,
    seed: int | None = None,
    memory: TableMemory | None = None,
    history=None,
    hand_number: int | None = None,
) -> HandResult:
    """Play one hand via the LangGraph state machine. Same result as play_hand().

    If `history` (a HandHistory) is given, the finished hand is recorded to it.
    """
    if len(seats) != len(starting_stacks):
        raise ValueError("seats and starting_stacks must be the same length")
    if seed is not None:
        random.seed(seed)

    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])
    init: HandState = {
        "hand": hand,
        "seats": seats,
        "memory": memory,
        "log": [],
        "running": hand.running,
    }
    # A hand can have many betting decisions, so lift the default recursion cap.
    final = _compiled().invoke(init, config={"recursion_limit": 10_000})

    from .history import build_record
    record = build_record(hand, final["log"], seed=seed, hand_number=hand_number)
    if history is not None:
        history.write(record)

    return HandResult(
        payoffs=hand.payoffs(),
        final_stacks=hand.final_stacks(),
        board=hand.board(),
        actions=final["log"],
        record=record,
    )
