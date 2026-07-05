"""Run a measured match and print a bb/100 leaderboard with confidence intervals.

This is the rigorous cousin of tournament.py: seeded, variance-reduced, and honest
about uncertainty. Use it to actually answer "which agent is better", including
model-vs-model.

    # free baseline: personas as equity bots, 300 deck replays, duplicated
    python scripts/evaluate.py --base-hands 300 tag lag passive maniac

    # model vs model (needs Ollama running; slower)
    python scripts/evaluate.py --base-hands 40 --engine ollama:llama3.2:3b tag maniac gto
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402
import random  # noqa: E402

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, PROVIDERS  # noqa: E402
from pokersim.evaluation import format_results, run_match  # noqa: E402
from pokersim.personas import get, looseness  # noqa: E402


def build(persona_keys, engine, seed):
    seats = []
    for i, key in enumerate(persona_keys):
        p = get(key)
        name = f"{p.name}[{key}]"
        # Seed each agent so the whole evaluation is reproducible, not just the deck.
        rng = random.Random(seed * 1000 + i)
        if engine == "eq":
            seats.append(EquitySeat(name, aggression=p.aggression,
                                    looseness=looseness(key), iters=500, rng=rng))
        else:
            provider, _, model = engine.partition(":")
            cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS[provider],
                            api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
            seats.append(LLMSeat(name, LLMClient(cfg), persona=p.prompt, iters=400, rng=rng))
    return seats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+", help="2-6 persona keys")
    ap.add_argument("--engine", default="eq")
    ap.add_argument("--base-hands", type=int, default=200)
    ap.add_argument("--no-duplicate", action="store_true", help="disable variance reduction")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    players = build(args.personas, args.engine, args.seed)
    n = len(players)
    total = args.base_hands * (1 if args.no_duplicate else n)
    print(f"Evaluating {n} players over {total} hands "
          f"({'no ' if args.no_duplicate else ''}variance reduction)...\n")
    results = run_match(players, args.base_hands, seed=args.seed,
                        duplicate=not args.no_duplicate)
    print(format_results(results))


if __name__ == "__main__":
    main()
