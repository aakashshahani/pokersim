"""Streaming game runner for the live web view.

`iter_hand` plays a hand as a generator of events, one per beat (hand start, each
action, each new street, showdown, result); `live.iter_session` strings hands into a
session for the server and the in-browser build. `play_hand_streaming` is the
callback form: it hands each event to `emit(event)`. None of this depends on FastAPI
or threads, so it is easy to test and runs under Pyodide.

`reveal=True` is broadcast mode: an AI-vs-AI table is a spectator view, so hole cards are
shown as they are dealt (like a hole-card camera). With `reveal=False` only the board and
shown-down cards are emitted, preserving the no-leak guarantee for a table with a human.
"""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Generator

from .engine import PokerHand
from .seats.base import Seat
from .types import HandResult

Emit = Callable[[dict], None]
HandEvents = Generator[dict, "dict | None", HandResult]


def iter_hand(
    seats: list[Seat],
    starting_stacks: list[int],
    blinds: tuple[int, int],
    *,
    seed: int | None = None,
    memory=None,
    hand_number: int = 0,
    reveal: bool = True,
    hero: str | None = None,
    coach=None,
    equity_iters: int = 500,
) -> HandEvents:
    """Play one hand as a generator of events; the HandResult is its return value.

    With `coach` set, the `hero` seat's decisions are not asked of the seat: a
    ``your_turn`` event (with the coach's advice) is yielded and the move comes back
    through ``send()``. Anything that isn't a legal move re-asks. Without a coach
    every seat decides for itself, which is how bots, LLM seats and the terminal's
    HumanSeat play.
    """
    from .live import parse_human_action

    hand = PokerHand(starting_stacks, blinds, seed=seed, names=[s.name for s in seats])

    players = []
    for i, s in enumerate(seats):
        # Broadcast reveals everyone; otherwise only the hero (a human) sees their own cards.
        cards = _short(hand, i) if (reveal or (hero and s.name == hero)) else []
        players.append({"seat": i, "name": s.name, "stack": hand.state.stacks[i], "cards": cards})
    yield {"type": "hand_start", "hand": hand_number, "players": players,
           "button": hand._button_index(), "blinds": list(blinds), "pot": hand.pot}

    # The win% graphic is sampled from its own RNG seeded by the deal, so a replayed
    # hand shows the same numbers.
    eq_rng = random.Random(seed)
    peak_pot = hand.pot
    yield from _equities(hand, reveal, equity_iters, eq_rng)  # preflop, all cards known
    street = None
    while hand.running:
        if hand.street != street:
            street = hand.street
            yield {"type": "street", "street": street, "board": hand.board(), "pot": hand.pot}
            yield from _equities(hand, reveal, equity_iters, eq_rng)  # win% shifts as the board fills in
        seat = hand.actor
        view = hand.build_view(seat)
        if coach is not None and hero is not None and seats[seat].name == hero:
            advice = coach.advise(view)
            legal = view.legal
            action = None
            while action is None:
                msg = yield {
                    "type": "your_turn", "name": view.seat_name, "hole": list(view.hole_cards),
                    "to_call": legal.to_call, "can_fold": legal.can_fold,
                    "can_check_call": legal.can_check_call, "can_raise": legal.can_raise,
                    "min_raise": legal.min_raise_to, "max_raise": legal.max_raise_to,
                    "advice": advice.rationale, "recommended": advice.recommended.type.value,
                }
                action = parse_human_action(msg, legal)
        else:
            action = seats[seat].decide(view)
        hand.apply(action)
        peak_pot = max(peak_pot, hand.pot)
        if memory is not None:
            memory.observe(view.seat_name, action, view)
        if action.type.value == "fold":
            yield from _equities(hand, reveal, equity_iters, eq_rng)  # fewer players changes everyone's win%
        yield {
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
        }

    # Build the record (public) for memory learning + showdown reveal.
    from .history import build_record
    record = build_record(hand, seed=seed, hand_number=hand_number)
    if memory is not None:
        memory.observe_showdown(record)
    yield {"type": "showdown", "board": record["board"], "shown": record["showdown"]}

    payoffs = hand.payoffs()
    names = record["players"]
    winners = [n for n, p in zip(names, payoffs, strict=True) if p > 0]
    if winners:
        winner = names[max(range(len(payoffs)), key=lambda i: payoffs[i])]
        pot_won = sum(-p for p in payoffs if p < 0)
    else:
        # A chop where everyone got their own chips back: no single winner, and the
        # pot that was split is what had gone in, not the zero anyone netted.
        winner, winners, pot_won = None, record["at_showdown"] or list(names), peak_pot
    yield {"type": "result", "payoffs": payoffs, "winner": winner, "winners": winners,
           "winning_hand": _winning_hand(record), "pot": pot_won,
           "final_stacks": hand.final_stacks()}

    return HandResult(payoffs=payoffs, final_stacks=hand.final_stacks(),
                      board=hand.board(), actions=hand.action_log, record=record)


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
    """Play a hand, passing each event to `emit` (and pausing `delay` seconds after
    each action). Every seat decides for itself; `hero` only controls whose cards
    are dealt face up when `reveal` is off."""
    gen = iter_hand(seats, starting_stacks, blinds, seed=seed, memory=memory,
                    hand_number=hand_number, reveal=reveal, hero=hero)
    while True:
        try:
            event = next(gen)
        except StopIteration as done:
            return done.value
        emit(event)
        if delay and event["type"] == "action":
            time.sleep(delay)


def _short(hand: PokerHand, seat: int):
    from .engine import _card
    return [_card(c) for c in hand.state.hole_cards[seat]]


def _equities(hand: PokerHand, reveal: bool, iters: int = 500, rng: random.Random | None = None):
    """In broadcast mode, yield each live player's true win% given all known cards."""
    if not reveal:
        return
    active = [i for i, live in enumerate(hand.state.statuses) if live]
    if len(active) < 2:
        return
    from .tools import exact_equities
    holes = [_short(hand, i) for i in active]
    eqs = exact_equities(holes, hand.board(), iters=iters, rng=rng)
    yield {"type": "equities",
           "equities": {hand.names[active[j]]: round(eqs[j] * 100) for j in range(len(active))}}


def _winning_hand(record: dict) -> str | None:
    """Name the best hand shown at showdown (e.g. 'Full House'), or None if uncontested."""
    board, shown = record.get("board", []), record.get("showdown", {})
    contested = len(record.get("at_showdown", shown)) >= 2
    if len(board) < 3 or not contested or not shown:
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
