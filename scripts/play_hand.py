"""Demo: play out full hands with no AI, printing each decision.

    python scripts/play_hand.py            # 3 random bots, one hand
    python scripts/play_hand.py --hands 5  # five hands
    python scripts/play_hand.py --human    # you take seat 0 vs 2 random bots

This proves the Phase 0 core end to end: deal, bet across streets, showdown, and
correct (side-)pot payouts — the foundation everything else is built on.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokersim.engine import PokerHand, _card  # noqa: E402
from pokersim.seats import HumanSeat, RandomSeat  # noqa: E402


def play_verbose(seats, stacks, blinds, seed):
    hand = PokerHand(stacks, blinds, seed=seed)
    print(f"\n=== New hand (blinds {blinds[0]}/{blinds[1]}, stacks {stacks}) ===")
    street = None
    while hand.running:
        if hand.street != street:
            street = hand.street
            board = " ".join(hand.board()) or "-"
            print(f"\n-- {street.upper()} --  board: {board}  pot: {hand.pot}")
        actor = hand.actor
        view = hand.build_view(actor)
        action = seats[actor].decide(view)
        hand.apply(action)
        if not isinstance(seats[actor], HumanSeat):
            print(f"  {seats[actor].name} (seat {actor}): {action}")

    print("\n-- SHOWDOWN --")
    print(f"  board: {' '.join(hand.board())}")
    for i, cards in enumerate(hand.state.hole_cards):
        shown = " ".join(_card(c) for c in cards)
        print(f"  seat {i} ({seats[i].name}): {shown}")
    payoffs = hand.payoffs()
    print(f"  payoffs: {payoffs}  (sum={sum(payoffs)})")
    print(f"  final stacks: {hand.final_stacks()}")
    return payoffs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=1)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--human", action="store_true", help="take seat 0 yourself")
    args = ap.parse_args()

    base_seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    stacks = [200, 200, 200]
    rng = random.Random(base_seed)

    seats = [RandomSeat(f"bot{i}", random.Random(base_seed + i)) for i in range(3)]
    if args.human:
        seats[0] = HumanSeat("you")

    for h in range(args.hands):
        play_verbose(seats, stacks, (1, 2), seed=base_seed + h * 1000)


if __name__ == "__main__":
    main()
