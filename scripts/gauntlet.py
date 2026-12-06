"""Run one LLM challenger against a fixed field of equity baseline bots.

This is the controlled way to compare models and personas: a single LLM seat plays the
same eq baselines, and we report its bb/100 vs that field with a confidence interval,
variance-reduced by rotating the challenger through every seat on the same decks. Change
only the model to compare models; change only the persona to compare personas. One common
yardstick, one variable at a time, and only one LLM seat per game (so it's feasible).

    # model comparison (neutral strategy, vary the model):
    python scripts/gauntlet.py --model ollama:llama3.2:3b --persona gto --hands 20
    python scripts/gauntlet.py --model ollama:llama3       --persona gto --hands 20

    # persona comparison (fix the model, vary the persona):
    python scripts/gauntlet.py --model ollama:llama3.2:3b --persona maniac --hands 20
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
from pokersim.evaluation import format_results, run_match  # noqa: E402
from pokersim.personas import get  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="e.g. ollama:llama3.2:3b or groq:llama-3.3-70b-versatile")
    ap.add_argument("--persona", default="gto", help="persona key for the challenger (gto = neutral)")
    ap.add_argument("--baselines", type=int, default=2, help="number of eq baseline opponents")
    ap.add_argument("--hands", type=int, default=20, help="base decks (x (baselines+1) with rotation)")
    ap.add_argument("--stack", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    provider, _, model = args.model.partition(":")
    # Low temperature for a cleaner measurement: less decision noise, tighter intervals.
    cfg = LLMConfig(model=model, base_url=PROVIDERS[provider], temperature=0.3,
                    api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
    p = get(args.persona)
    challenger = LLMSeat(f"{model} [{args.persona}]", LLMClient(cfg), persona=p.prompt,
                         iters=250, rng=random.Random(1))

    # A fixed, varied baseline field: a tight-aggressive and a loose-aggressive eq bot.
    styles = [("Baseline-TAG", 0.6, 0.30), ("Baseline-LAG", 0.8, 0.70),
              ("Baseline-GTO", 0.5, 0.45), ("Baseline-NIT", 0.4, 0.15)]
    baselines = [EquitySeat(nm, aggression=a, looseness=loose, iters=400, rng=random.Random(10 + i))
                 for i, (nm, a, loose) in enumerate(styles[:args.baselines])]

    players = [challenger, *baselines]
    total = args.hands * len(players)
    print(f"Gauntlet: {challenger.name} vs {len(baselines)} eq baselines, "
          f"{total} hands (variance-reduced)...\n")
    results = run_match(players, args.hands, stack=args.stack, seed=args.seed, duplicate=True)
    print(format_results(results))
    ch = next(r for r in results if r.name == challenger.name)
    verdict = "beats" if ch.bb_per_100 > 0 else "loses to"
    print(f"\n=> {challenger.name} {verdict} the eq field at {ch.bb_per_100:+.1f} bb/100 "
          f"(+/- {ch.ci95:.1f}), legal actions {ch.legality_rate:.0%}")


if __name__ == "__main__":
    main()
