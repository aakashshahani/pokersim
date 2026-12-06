"""Rate agents with Elo over a match, alongside bb/100.

    python scripts/elo.py --hands 200 tag lag passive maniac gto nit herocaller needler
    python scripts/elo.py --hands 30 --engine ollama:llama3.2:3b tag maniac gto fish

Fixed reset stacks (cash format), positions rotate each hand for fairness. Prints the
Elo ladder and net chips. In `eq` mode every persona is an equity bot with its own
aggression/looseness (eq is the player brain, not the poker engine).
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import PROVIDERS, LLMClient, LLMConfig  # noqa: E402
from pokersim.elo import Elo  # noqa: E402
from pokersim.graph import run_hand_graph  # noqa: E402
from pokersim.memory import TableMemory  # noqa: E402
from pokersim.personas import get, looseness  # noqa: E402


def build(keys, engine, memory):
    seats = []
    for i, key in enumerate(keys):
        p = get(key)
        name = f"{p.name}"
        rng = random.Random(i + 1)
        if engine == "eq":
            seats.append(EquitySeat(name, aggression=p.aggression, looseness=looseness(key),
                                    iters=300, rng=rng, memory=memory))
        else:
            provider, _, model = engine.partition(":")
            cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS[provider],
                            api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
            seats.append(LLMSeat(name, LLMClient(cfg), persona=p.prompt, iters=250,
                                 memory=memory, rng=rng))
    return seats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+")
    ap.add_argument("--engine", default="eq")
    ap.add_argument("--hands", type=int, default=200)
    ap.add_argument("--stack", type=int, default=400)
    ap.add_argument("--bb", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ladder", help="JSON file to persist Elo across runs (accumulates)")
    args = ap.parse_args()

    names = [get(k).name for k in args.personas]
    memory = TableMemory(names=names)
    seats = build(args.personas, args.engine, memory)
    n = len(seats)
    elo = Elo.load(args.ladder, names) if args.ladder else Elo(names)
    net = {nm: 0 for nm in names}

    print(f"Rating {n} agents over {args.hands} hands ({args.engine})...\n")
    for h in range(args.hands):
        order = [(i + h) % n for i in range(n)]          # rotate positions
        table = [seats[i] for i in order]
        result = run_hand_graph(table, [args.stack] * n, (1, args.bb), seed=args.seed + h, memory=memory)
        hand_net = {seats[order[pos]].name: result.payoffs[pos] for pos in range(n)}
        elo.update_hand(hand_net)
        for nm, v in hand_net.items():
            net[nm] += v

    total_hands = args.hands
    print(f"{'agent':<22}{'Elo':>7}{'net':>9}{'bb/100':>10}")
    print("-" * 48)
    for nm, r in elo.standings():
        bb100 = net[nm] / args.bb / total_hands * 100
        print(f"{nm:<22}{r:>7.0f}{net[nm]:>9}{bb100:>10.1f}")

    if args.ladder:
        elo.save(args.ladder)
        print(f"\nLadder saved to {args.ladder} (now {elo.hands} rated hands total).")


if __name__ == "__main__":
    main()
