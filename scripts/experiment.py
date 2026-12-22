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
from pokersim.agents.llm import PROVIDERS, LLMClient, LLMConfig  # noqa: E402
from pokersim.evaluation import run_match  # noqa: E402
from pokersim.personas import get  # noqa: E402

BASE_MODEL = "groq:llama-3.3-70b-versatile"


def baselines():
    styles = [("Baseline-TAG", 0.6, 0.30), ("Baseline-LAG", 0.8, 0.70)]
    return [EquitySeat(nm, aggression=a, looseness=loose, iters=400, rng=random.Random(10 + i))
            for i, (nm, a, loose) in enumerate(styles)]


def _pace(provider):
    # Stay under free-tier TOKENS-per-minute limits (not just requests) so calls succeed
    # instead of getting 429'd into fallback actions. ~5s keeps ~500-token prompts under
    # Groq's ~12k TPM. Slower, but the data is clean (watch the legal% column: it must be
    # ~100%, an 8% there means rate limits corrupted the run).
    return {"groq": 5.0, "gemini": 6.5, "cerebras": 2.1,
            "openrouter": 3.0, "together": 3.0}.get(provider, 0.0)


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
    ap.add_argument("--hands", type=int, default=30)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=BASE_MODEL,
                    help="primary model, e.g. gemini:gemini-2.0-flash or cerebras:llama-3.3-70b")
    ap.add_argument("--model2", default="groq:llama-3.1-8b-instant",
                    help="second model for the model-comparison experiment")
    ap.add_argument("--out", default="docs/experiment_results.txt",
                    help="results are appended here as each config finishes")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fh = out.open("a", encoding="utf-8")

    def pr(*a):  # print to console AND append to the results file, flushing both
        line = " ".join(str(x) for x in a)
        print(line, flush=True)
        fh.write(line + "\n")
        fh.flush()

    pr(f"# Fixed eq baselines, {args.hands} base hands x3 (variance-reduced), temp 0.3, paced\n")

    pr("## Experiment 1 - which MODEL is best (neutral gto strategy vs the eq field)")
    pr(f"{'model':<34}{'bb/100':>9}{'  95% CI':>11}{'  legal%':>9}")
    for spec in [args.model, args.model2]:
        bb, ci, legal, n = run_config(spec, "gto", args.hands, args.seed)
        pr(f"{spec:<34}{bb:>9.1f}{'  +/- ' + format(ci, '.1f'):>11}{legal:>8.0%}   ({n} hands)")

    pr(f"\n## Experiment 2 - which PERSONA wins most (fixed model = {args.model}, vs the eq field)")
    pr(f"{'persona':<34}{'bb/100':>9}{'  95% CI':>11}{'  legal%':>9}")
    rows = []
    for key in ["nit", "gto", "maniac"]:   # tight -> loose spread
        bb, ci, legal, n = run_config(args.model, key, args.hands, args.seed)
        rows.append((key, bb, ci, legal))
        pr(f"{get(key).name + ' [' + key + ']':<34}{bb:>9.1f}{'  +/- ' + format(ci, '.1f'):>11}{legal:>8.0%}")
    rows.sort(key=lambda r: r[1], reverse=True)
    playing = [r for r in rows if r[3] >= 0.9]   # below that, forced folds made the score, not the model
    if not playing:
        pr("\nNo persona to name: every run had under 90% legal actions")
    elif len(playing) < len(rows) or playing[0][1] - playing[0][2] <= playing[-1][1] + playing[-1][2]:
        pr("\nNo best persona: the intervals overlap, or a run was unreliable")
    else:
        pr(f"\nBest persona (for this model, vs this field): {get(playing[0][0]).name} "
           f"at {playing[0][1]:+.1f} bb/100")
    fh.close()


if __name__ == "__main__":
    main()
