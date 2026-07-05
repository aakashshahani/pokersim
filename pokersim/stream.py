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
    hero: str | None = None,
) -> HandResult:
    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])

    players = []
    for i, s in enumerate(seats):
        # Broadcast reveals everyone; otherwise only the hero (a human) sees their own cards.
        cards = _short(hand, i) if (reveal or (hero and s.name == hero)) else []
        players.append({"seat": i, "name": s.name, "stack": hand.state.stacks[i], "cards": cards})
    emit({"type": "hand_start", "hand": hand_number, "players": players,
          "button": hand._button_index(), "blinds": list(blinds), "pot": hand.pot})

    _emit_equities(hand, emit, reveal)  # preflop, all cards known
    street = None
    while hand.running:
        if hand.street != street:
            street = hand.street
            emit({"type": "street", "street": street, "board": hand.board(), "pot": hand.pot})
            _emit_equities(hand, emit, reveal)  # win% shifts as the board fills in
        seat = hand.actor
        view = hand.build_view(seat)
        action = seats[seat].decide(view)
        hand.apply(action)
        if memory is not None:
            memory.observe(view.seat_name, action, view)
        if action.type.value == "fold":
            _emit_equities(hand, emit, reveal)  # fewer players changes everyone's win%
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
    players = record["players"]
    winner = players[max(range(len(payoffs)), key=lambda i: payoffs[i])]
    winners = [n for n, p in zip(players, payoffs) if p > 0]
    pot_won = sum(-p for p in payoffs if p < 0)
    emit({"type": "result", "payoffs": payoffs, "winner": winner, "winners": winners,
          "winning_hand": _winning_hand(record), "pot": pot_won,
          "final_stacks": hand.final_stacks()})

    return HandResult(payoffs=payoffs, final_stacks=hand.final_stacks(),
                      board=hand.board(), actions=hand.action_log, record=record)


def _short(hand: PokerHand, seat: int):
    from .engine import _card
    return [_card(c) for c in hand.state.hole_cards[seat]]


def _emit_equities(hand: PokerHand, emit: Emit, reveal: bool) -> None:
    """In broadcast mode, emit each live player's true win% given all known cards."""
    if not reveal:
        return
    active = [i for i, live in enumerate(hand.state.statuses) if live]
    if len(active) < 2:
        return
    from .tools import exact_equities
    holes = [_short(hand, i) for i in active]
    eqs = exact_equities(holes, hand.board(), iters=500)
    emit({"type": "equities",
          "equities": {hand.names[active[j]]: round(eqs[j] * 100) for j in range(len(active))}})


def _winning_hand(record: dict) -> str | None:
    """Name the best hand shown at showdown (e.g. 'Full House'), or None if uncontested."""
    board, shown = record.get("board", []), record.get("showdown", {})
    if len(board) < 3 or len(shown) < 2:
        return None
    from treys import Card as TCard
    from treys import Evaluator as TEvaluator
    ev = TEvaluator()
    tboard = [TCard.new(c) for c in board[:5]]
    best = None
    for cards in shown.values():
        if len(cards) == 2:
            r = ev.evaluate(tboard, [TCard.new(cards[0]), TCard.new(cards[1])])
            best = r if best is None else min(best, r)
    return ev.class_to_string(ev.get_rank_class(best)) if best is not None else None
