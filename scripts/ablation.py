"""Measure whether table talk changes how LLM agents play.

Runs the same hands twice with identical settings except the table-talk channel: once
wired in, once off. Prints how often decisions diverged and each side's net result. A
divergence near 0 means talk is flavor; a clearly non-zero number means it moves play.

    python scripts/ablation.py --hands 12 --engine ollama:llama3.1 needler exploiter gto fish

Needs an LLM engine (talk only affects LLM seats). Uses temperature 0 for determinism.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.ablation import action_divergence, play_records  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, PROVIDERS  # noqa: E402
from pokersim.agents.llm_agent import LLMSeat  # noqa: E402
from pokersim.chat import TableChat  # noqa: E402
from pokersim.personas import get  # noqa: E402


def build(keys, engine, chat):
    provider, _, model = engine.partition(":")
    seats = []
    for i, key in enumerate(keys):
        p = get(key)
        cfg = LLMConfig(model=model or "llama3.1", base_url=PROVIDERS[provider],
                        api_key=os.environ.get(f"{provider.upper()}_API_KEY"),
                        temperature=0.0, timeout=180)   # deterministic
        import random
        seats.append(LLMSeat(p.name, LLMClient(cfg), persona=p.prompt, iters=300,
                             chat=chat, rng=random.Random(i)))
    return seats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+")
    ap.add_argument("--engine", default="ollama:llama3.1")
    ap.add_argument("--hands", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not args.engine.startswith(("ollama", "groq", "openrouter", "together", "openai")):
        raise SystemExit("table talk only affects LLM seats; use an LLM engine")

    print(f"Ablation over {args.hands} hands: table talk ON vs OFF ({args.engine})...\n")
    recs_on = play_records(build(args.personas, args.engine, TableChat()), args.hands, seed=args.seed)
    recs_off = play_records(build(args.personas, args.engine, None), args.hands, seed=args.seed)

    div = action_divergence(recs_on, recs_off)
    print(f"Decisions changed by table talk: {div:.1%}")
    print("  ~0% => talk is flavor.  clearly >0% => talk actually moves play.")


if __name__ == "__main__":
    main()
