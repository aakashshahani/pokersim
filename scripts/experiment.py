"""Run the model and persona comparisons as one reproducible experiment.

Every LLM configuration plays the SAME fixed eq baseline field (a tight-aggressive and a
loose-aggressive bot), 3-handed, variance-reduced, seeded, low temperature. Only one thing
changes per run, so the results are directly comparable.

  Experiment 1 (model): neutral `gto` strategy, vary the model.
  Experiment 2 (persona): fix the best model, vary the persona.

    GROQ_API_KEY=... python scripts/experiment.py --hands 20
"""

from __future__ import annotations

import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, PROVIDERS  # noqa: E402
from pokersim.evaluation import run_match  # noqa: E402
from pokersim.personas import get  # noqa: E402

BASE_MODEL = "groq:llama-3.3-70b-versatile"


def baselines():
    styles = [("Baseline-TAG", 0.6, 0.30), ("Baseline-LAG", 0.8, 0.70)]
    return [EquitySeat(nm, aggression=a, looseness=l, iters=400, rng=random.Random(10 + i))
            for i, (nm, a, l) in enumerate(styles)]


def _pace(provider):
    # Stay under free-tier per-minute limits so calls succeed instead of falling back.
    return {"groq": 3.5, "openrouter": 2.0, "together": 2.0}.get(provider, 0.0)


def run_config(model_spec, persona_key, hands, seed):
    provider, _, model = model_spec.partition(":")
    cfg = LLMConfig(model=model, base_url=PROVIDERS[provider], temperature=0.3,
                    api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=120,
                    min_interval=_pace(provider))
    p = get(persona_key)
    challenger = LLMSeat("CH", LLMClient(cfg), persona=p.prompt, iters=250, rng=random.Random(1))
    results = run_match([challenger, *baselines()], hands, seed=seed, duplicate=True)
    r = next(x for x in results if x.name == "CH")
    return r.bb_per_100, r.ci95, r.legality_rate, r.hands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=12)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    pr = lambda *a: print(*a, flush=True)   # flush so progress is visible live

    pr(f"# Fixed eq baselines, {args.hands} base hands x3 (variance-reduced), temp 0.3, paced\n")

    pr("## Experiment 1 - which MODEL is best (neutral gto strategy vs the eq field)")
    pr(f"{'model':<34}{'bb/100':>9}{'  95% CI':>11}{'  legal%':>9}")
    for spec in [BASE_MODEL, "groq:llama-3.1-8b-instant"]:
        bb, ci, legal, n = run_config(spec, "gto", args.hands, args.seed)
        pr(f"{spec:<34}{bb:>9.1f}{'  +/- ' + format(ci, '.1f'):>11}{legal:>8.0%}   ({n} hands)")

    pr("\n## Experiment 2 - which PERSONA wins most (fixed model = 70b, vs the eq field)")
    pr(f"{'persona':<34}{'bb/100':>9}{'  95% CI':>11}{'  legal%':>9}")
    rows = []
    for key in ["nit", "gto", "maniac"]:   # tight / balanced / loose extremes
        bb, ci, legal, n = run_config(BASE_MODEL, key, args.hands, args.seed)
        rows.append((key, bb, ci, legal))
        pr(f"{get(key).name + ' [' + key + ']':<34}{bb:>9.1f}{'  +/- ' + format(ci, '.1f'):>11}{legal:>8.0%}")
    rows.sort(key=lambda r: r[1], reverse=True)
    pr(f"\nBest persona (for this model, vs this field): {get(rows[0][0]).name} "
       f"at {rows[0][1]:+.1f} bb/100")


if __name__ == "__main__":
    main()
