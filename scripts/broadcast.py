"""Broadcast mode: play a session and have the commentator call the action.

Players are the free equity bots (fast), so the only optional model cost is the
commentator itself, one call per hand. That keeps a lively broadcast cheap.

    # fully free: template play-by-play
    python scripts/broadcast.py --hands 8 tag lag maniac fish

    # colour commentary from a local model (one call per hand, still free on Ollama)
    python scripts/broadcast.py --hands 6 --commentary ollama:llama3.2:3b tag maniac fish

The commentator narrates from each finished hand's public record, so it can never
reveal a folded hand. Its lines are exactly what you would feed to text-to-speech for
audio commentary.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import EquitySeat  # noqa: E402
from pokersim.agents.llm import PROVIDERS, LLMClient, LLMConfig  # noqa: E402
from pokersim.commentary import LLMCommentator, TemplateCommentator  # noqa: E402
from pokersim.memory import TableMemory  # noqa: E402
from pokersim.personas import get  # noqa: E402
from pokersim.session import Session  # noqa: E402


def make_commentator(spec):
    if spec == "template":
        return TemplateCommentator()
    provider, _, model = spec.partition(":")
    cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS[provider],
                    api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
    return LLMCommentator(LLMClient(cfg), persona="You love a big bluff and a cooler.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+", help="2-8 persona keys")
    ap.add_argument("--hands", type=int, default=8)
    ap.add_argument("--stack", type=int, default=400)
    ap.add_argument("--commentary", default="template", help="'template' or e.g. ollama:llama3.2:3b")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = [f"{get(k).name}[{k}]" for k in args.personas]
    memory = TableMemory(names=names)
    seats = [EquitySeat(names[i], aggression=get(args.personas[i]).aggression, iters=400)
             for i in range(len(names))]
    sng = Session(seats, starting_stack=args.stack, blinds=(1, 2), memory=memory)
    caster = make_commentator(args.commentary)

    print(f"LIVE: {', '.join(names)}   [commentary: {caster.name if hasattr(caster,'name') else 'llm'}]\n")
    hand_no = 0
    while not sng.over() and hand_no < args.hands:
        result = sng.play_hand(seed=args.seed + hand_no)
        hand_no += 1
        print(f"--- Hand {hand_no} ---")
        for line in caster.narrate(result.record, memory):
            print(f"  | {line}")
        alive = [n for n in sng.stacks if sng.stacks[n] > 0]
        if len(alive) < len(names):
            print(f"  (still standing: {', '.join(alive)})")
        print()

    print("Final chips:", {n: sng.stacks[n] for n in names})


if __name__ == "__main__":
    main()
