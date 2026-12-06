"""Replay a saved hand step by step.

Reads a hand-history record (the JSONL written by HandHistory) and renders the hand
as a readable play-by-play, revealing the board street by street and the cards at
showdown. Useful for debugging an agent's line and as the basis for the UI's replay.

Works from the public record only, so folded hands are never revealed.
"""

from __future__ import annotations


def _describe(entry: dict) -> str:
    a = entry["action"]
    if a["type"] == "fold":
        return f"{entry['name']} folds"
    if a["type"] == "check_call":
        return f"{entry['name']} checks/calls"
    return f"{entry['name']} raises to {a['amount']}"


def _board_for(street: str, board: list[str]) -> list[str]:
    return {"preflop": [], "flop": board[:3], "turn": board[:4], "river": board[:5]}.get(street, board)


def format_replay(record: dict) -> list[str]:
    players = record["players"]
    stacks = record["starting_stacks"]
    lines = [
        f"Hand #{record.get('hand_number')}  blinds {tuple(record['blinds'])}",
        "Seats: " + ", ".join(f"{n} ({s})" for n, s in zip(players, stacks, strict=True)),
    ]

    street = None
    for e in record["actions"]:
        if e["street"] != street:
            street = e["street"]
            b = _board_for(street, record["board"])
            head = f"-- {street} --" + (f"  board: {' '.join(b)}" if b else "")
            lines.append(head)
        lines.append("    " + _describe(e))

    if record["showdown"]:
        lines.append("-- showdown --  board: " + " ".join(record["board"]))
        for name, cards in record["showdown"].items():
            lines.append(f"    {name} shows {' '.join(cards)}")

    payoffs = record["payoffs"]
    winner = players[max(range(len(payoffs)), key=lambda i: payoffs[i])]
    lines.append(f"Result: {winner} wins (net {payoffs[players.index(winner)]:+d})")
    return lines
