"""Run the auction environment and show that the evaluation recovers game theory.

A field of bidders with different shading factors competes in both a second-price and a
first-price auction. The winner of each race should match theory:

  * second-price -> the truthful bidder (shade 1.0) wins,
  * first-price  -> a shader wins, and the truthful bidder makes ~0.

    python scripts/auction.py --rounds 20000

This reuses the same ideas as the poker side (agents, seeded runs, an Elo ladder) on a
completely different game, which is the point: it is a platform, not just a poker bot.
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.elo import Elo  # noqa: E402
from pokersim.envs.auction import EquilibriumBidder, LinearBidder, resolve  # noqa: E402


def field():
    return [
        LinearBidder("truthful (1.0)", 1.0),
        LinearBidder("shade 0.8", 0.8),
        LinearBidder("shade 0.6", 0.6),
        LinearBidder("shade 0.4", 0.4),
        EquilibriumBidder("equilibrium"),
    ]


def run(mechanism, rounds, seed):
    bidders = field()
    names = [b.name for b in bidders]
    rng = random.Random(seed)
    n = len(bidders)
    profit = {nm: 0.0 for nm in names}
    elo = Elo(names)
    for _ in range(rounds):
        values = [rng.uniform(0, 100) for _ in bidders]
        bids = [b.bid(values[i], n - 1) for i, b in enumerate(bidders)]
        pay = resolve(values, bids, mechanism)
        for i, nm in enumerate(names):
            profit[nm] += pay[i]
        elo.update_hand({nm: pay[i] for i, nm in enumerate(names)})

    print(f"\n## {mechanism}-price auction, {rounds} rounds")
    print(f"{'bidder':<18}{'avg profit/round':>18}{'Elo':>7}")
    order = sorted(names, key=lambda nm: profit[nm], reverse=True)
    for nm in order:
        print(f"{nm:<18}{profit[nm] / rounds:>18.2f}{elo.rating[nm]:>7.0f}")
    print(f"  winner: {order[0]}  (theory says: "
          f"{'truthful' if mechanism == 'second' else 'a shader'})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    print("Auction environment: does the eval recover known game theory?")
    run("second", args.rounds, args.seed)
    run("first", args.rounds, args.seed)


if __name__ == "__main__":
    main()
