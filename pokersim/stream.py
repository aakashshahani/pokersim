"""Streaming game runner for the live web view.

Plays a hand and emits an event for each beat (hand start, each action, each new
street, showdown, result) through an `emit(event)` callback. The FastAPI server hands
in a callback that forwards events to a browser over a WebSocket; tests hand in a list
appender. This is deliberately independent of FastAPI so it stays easy to test.

`reveal=True` is broadcast mode: an AI-vs-AI table is a spectator view, so hole cards are
shown as they are dealt (like a hole-card camera). With `reveal=False` only the board and
shown-down cards are emitted, preserving the no-leak guarantee for a table with a human.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from .engine import PokerHand
from .seats.base import Seat
from .types import HandResult

Emit = Callable[[dict], None]


def play_hand_streaming(
    seats: list[Seat],
    starting_stacks: list[int],
    blinds: tuple[int, int],
    emit: Emit,
    *,
    seed: int | None = None,
    memory=None,
    hand_number: int = 0,
    reveal: bool = True,
    delay: float = 0.0,
) -> HandResult:
    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])

    players = []
    for i, s in enumerate(seats):
        cards = _short(hand, i) if reveal else []
        players.append({"seat": i, "name": s.name, "stack": hand.state.stacks[i], "cards": cards})
    emit({"type": "hand_start", "hand": hand_number, "players": players,
          "button": hand._button_index(), "blinds": list(blinds), "pot": hand.pot})

    street = None
    while hand.running:
        if hand.street != street:
            street = hand.street
            emit({"type": "street", "street": street, "board": hand.board(), "pot": hand.pot})
        seat = hand.actor
        view = hand.build_view(seat)
        action = seats[seat].decide(view)
        hand.apply(action)
        if memory is not None:
            memory.observe(view.seat_name, action, view)
        emit({
            "type": "action",
            "seat": seat,
            "name": seats[seat].name,
            "street": street,
            "action": {"type": action.type.value, "amount": action.amount},
            "pot": hand.pot,
            "stacks": list(hand.state.stacks),
            "bets": list(hand.state.bets),
            "reasoning": getattr(seats[seat], "last_reasoning", ""),
            "talk": getattr(seats[seat], "last_table_talk", ""),
        })
        if delay:
            time.sleep(delay)

    # Build the record (public) for memory learning + showdown reveal.
    from .history import build_record
    record = build_record(hand, seed=seed, hand_number=hand_number)
    if memory is not None:
        memory.observe_showdown(record)
    emit({"type": "showdown", "board": record["board"], "shown": record["showdown"]})

    payoffs = hand.payoffs()
    winner = record["players"][max(range(len(payoffs)), key=lambda i: payoffs[i])]
    emit({"type": "result", "payoffs": payoffs, "winner": winner,
          "final_stacks": hand.final_stacks()})

    return HandResult(payoffs=payoffs, final_stacks=hand.final_stacks(),
                      board=hand.board(), actions=hand.action_log, record=record)


def _short(hand: PokerHand, seat: int):
    from .engine import _card
    return [_card(c) for c in hand.state.hole_cards[seat]]
