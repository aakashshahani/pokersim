"""Run a match between any mix of seats and print a bb/100 leaderboard.

Seat specs (positional, one per seat):
  eq            free equity baseline bot (balanced)
  eq:0.8        equity bot with a given aggression 0..1
  random        random legal bot
  PROVIDER:MODEL  an LLM seat, e.g. ollama:llama3.1, groq:llama-3.1-8b-instant
                  (hosted providers read PROVIDER_API_KEY from the environment)

Examples:
  python scripts/tournament.py --hands 200 eq:0.3 eq:0.7 random
  python scripts/tournament.py --hands 100 ollama:llama3.1 ollama:qwen2.5 eq

Everything except hosted LLM calls is free. With Ollama, model-vs-model is free too.
This is a light preview of the Phase 4 eval harness (which adds confidence intervals
and variance reduction). Seats rotate through positions so nobody gets a seat edge.
"""

from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokersim.agents import EquitySeat, LLMConfig, LLMSeat, PROVIDERS  # noqa: E402
from pokersim.agents.llm import LLMClient  # noqa: E402
from pokersim.orchestrator import play_hand  # noqa: E402
from pokersim.seats import RandomSeat  # noqa: E402


def make_seat(spec: str, idx: int):
    provider, _, rest = spec.partition(":")
    if provider == "eq":
        aggr = float(rest) if rest else 0.5
        return EquitySeat(f"eq{idx}({aggr})", aggression=aggr, iters=800)
    if provider == "random":
        return RandomSeat(f"rand{idx}")
    if provider in PROVIDERS:
        model = rest or "llama3.1"
        key = os.environ.get(f"{provider.upper()}_API_KEY")
        cfg = LLMConfig(model=model, base_url=PROVIDERS[provider], api_key=key)
        return LLMSeat(f"{provider}:{model}", LLMClient(cfg), iters=600)
    raise SystemExit(f"unknown seat spec: {spec!r}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seats", nargs="+", help="2+ seat specs, one per player")
    ap.add_argument("--hands", type=int, default=100)
    ap.add_argument("--stack", type=int, default=200)
    ap.add_argument("--bb", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n = len(args.seats)
    if n < 2:
        raise SystemExit("need at least 2 seats")
    players = [make_seat(s, i) for i, s in enumerate(args.seats)]
    profit = [0] * n

    print(f"Running {args.hands} hands, {n} seats, blinds 1/{args.bb}...\n")
    for h in range(args.hands):
        # Rotate who sits where so positional advantage evens out over the match.
        order = [(i + h) % n for i in range(n)]
        table = [players[i] for i in order]
        result = play_hand(table, [args.stack] * n, (1, args.bb), seed=args.seed + h)
        for table_pos, player_idx in enumerate(order):
            profit[player_idx] += result.payoffs[table_pos]

    print(f"{'seat':<28}{'net chips':>12}{'bb/100':>10}")
    print("-" * 50)
    ranked = sorted(range(n), key=lambda i: profit[i], reverse=True)
    for i in ranked:
        bb100 = profit[i] / args.bb / args.hands * 100
        print(f"{players[i].name:<28}{profit[i]:>12}{bb100:>10.1f}")


if __name__ == "__main__":
    main()
