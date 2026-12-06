"""Hand-history persistence.

Every completed hand is written as one JSON line: the players, stacks, blinds, the full
action sequence, the board, the payoffs, and the cards shown at showdown. This is the
foundation the later phases lean on:

  * the eval harness reads it to compute stats over thousands of hands,
  * the UI reads it to replay a hand with the reasoning revealed,
  * and it is how you debug why an agent did something.

Recording happens only after a hand is complete, so nothing here can leak information
mid-hand. Folded players' cards are already gone from the state, so only genuinely
shown-down cards are stored.
"""

from __future__ import annotations

import json
from pathlib import Path

from .engine import PokerHand, _card


def build_record(
    hand: PokerHand,
    *,
    seed: int | None,
    hand_number: int | None = None,
) -> dict:
    """Assemble a serializable record of one finished hand."""
    # At the end of a hand, folded players have no cards left; whatever remains was
    # genuinely shown at showdown.
    showdown = {
        hand.names[i]: [_card(c) for c in cards]
        for i, cards in enumerate(hand.state.hole_cards)
        if cards
    }
    # Who was still in at the end. pokerkit mucks a hand that can't win at showdown
    # (as a player would), so `showdown` alone can hold just the winner's cards even
    # when three players got there; whether the hand was contested has to come from
    # who never folded.
    folded = {e["name"] for e in hand.action_log if e["action"]["type"] == "fold"}
    at_showdown = [n for n in hand.names if n not in folded]
    return {
        "hand_number": hand_number,
        "seed": seed,
        "blinds": list(hand.blinds),
        "players": list(hand.names),
        "starting_stacks": list(hand.starting_stacks),
        "actions": list(hand.action_log),
        "board": hand.board(),
        "showdown": showdown,
        "at_showdown": at_showdown if len(at_showdown) >= 2 else [],
        "payoffs": hand.payoffs(),
        "final_stacks": hand.final_stacks(),
    }


class HandHistory:
    """Appends hand records to a JSONL file, one hand per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = self.path.open("a", encoding="utf-8")
        self.count = 0

    def write(self, record: dict) -> None:
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()
        self.count += 1

    def close(self) -> None:
        self._fh.close()

    def __enter__(self) -> HandHistory:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def read_hands(path: str | Path) -> list[dict]:
    """Load every hand record back from a JSONL file."""
    p = Path(path)
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
