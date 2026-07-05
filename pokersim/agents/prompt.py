"""Turn a SeatView into text an LLM can read.

This is the state->prompt serialization the whole agent depends on. It must be
faithful (never invent info) and, just as importantly, it must never include
anything the seat is not allowed to see. Since it is built purely from a SeatView,
that property comes for free: the SeatView already hides opponents' cards.

Tool outputs (equity, pot odds) are passed in separately and appended, so the model
is handed exact numbers rather than being asked to compute them.
"""

from __future__ import annotations

from ..types import SeatView


def render_view(
    view: SeatView,
    equity: float | None = None,
    reads: str = "",
    status: str = "",
    chat: str = "",
) -> str:
    legal = view.legal
    live = [i for i, a in enumerate(view.active) if a]
    opponents = [i for i in live if i != view.seat_index]

    lines = [
        f"You are seat {view.seat_index} in a {view.num_seats}-handed No-Limit "
        f"Texas Hold'em cash game. Blinds {view.blinds[0]}/{view.blinds[1]}.",
        f"Street: {view.street}",
        f"Your hole cards: {' '.join(view.hole_cards)}",
        f"Board: {' '.join(view.board) if view.board else '(none yet)'}",
        f"Pot: {view.pot}",
        f"Your stack: {view.stacks[view.seat_index]}",
        f"Live opponents: {len(opponents)} (seats {opponents})",
        f"Chips in front this street: {list(view.bets)}",
        f"To call: {legal.to_call}",
    ]

    if equity is not None:
        lines.append(f"Tool: estimated equity vs {len(opponents)} opponent(s) = {equity:.1%}")
        if legal.to_call > 0:
            from ..tools import required_equity

            req = required_equity(legal.to_call, view.pot)
            lines.append(f"Tool: pot odds require {req:.1%} equity to call profitably")

    if status:
        lines.append(f"Your current state: {status}")

    if reads:
        lines.append("Reads on live opponents (from their past play):")
        lines.append(reads)

    if chat:
        lines.append("Recent table talk:")
        lines.append(chat)

    options = []
    if legal.can_fold:
        options.append("fold")
    if legal.can_check_call:
        options.append("check_call")
    if legal.can_raise:
        options.append(f"raise (to an amount between {legal.min_raise_to} and {legal.max_raise_to})")
    lines.append(f"Legal actions: {', '.join(options)}")

    return "\n".join(lines)
