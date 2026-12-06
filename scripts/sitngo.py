"""Run a single-table sit-and-go to completion: persistent stacks, players bust out.

    # free and fast: equity bots with persona aggression, play until one is left
    python scripts/sitngo.py --stack 400 tag lag passive maniac fish

    # with a model driving the seats (slower, still free on Ollama)
    python scripts/sitngo.py --stack 300 --engine ollama:llama3.2:3b tag maniac fish

Unlike the cash-game scripts, stacks carry between hands here, so chips move around,
short stacks get desperate, and losers are eliminated until a single winner remains.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import PROVIDERS, LLMClient, LLMConfig  # noqa: E402
from pokersim.history import HandHistory  # noqa: E402
from pokersim.memory import TableMemory  # noqa: E402
from pokersim.personas import get  # noqa: E402
from pokersim.session import Session  # noqa: E402


def build_seats(persona_keys, engine, memory):
    seats = []
    for key in persona_keys:
        p = get(key)
        name = f"{p.name}[{key}]"
        if engine == "eq":
            seats.append(EquitySeat(name, aggression=p.aggression, iters=400))
        else:
            provider, _, model = engine.partition(":")
            cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS[provider],
                            api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
            seats.append(LLMSeat(name, LLMClient(cfg), persona=p.prompt, iters=300, memory=memory))
    return seats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+", help="2-8 persona keys")
    ap.add_argument("--engine", default="eq")
    ap.add_argument("--stack", type=int, default=400)
    ap.add_argument("--max-hands", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--history", help="path to write a JSONL hand history")
    args = ap.parse_args()

    names = [f"{get(k).name}[{k}]" for k in args.personas]
    memory = TableMemory(names=names)
    seats = build_seats(args.personas, args.engine, memory)
    history = HandHistory(args.history) if args.history else None
    sng = Session(seats, starting_stack=args.stack, blinds=(1, 2),
                  memory=memory, history=history)

    print(f"Sit & Go: {', '.join(names)}")
    print(f"Engine: {args.engine} | starting stack {args.stack} | blinds 1/2\n")

    prev_alive = set(sng.alive_names())
    while not sng.over() and sng.hand_count < args.max_hands:
        sng.play_hand(seed=args.seed + sng.hand_count)
        now_alive = set(sng.alive_names())
        for out in prev_alive - now_alive:
            place = len(sng.seats) - sng.busted_order.index(out)
            print(f"  hand {sng.hand_count}: {out} busts out (finishes {place})")
        prev_alive = now_alive

    print(f"\nFinished in {sng.hand_count} hands. Final standings:")
    for place, name, chips in sng.standings():
        tag = "  WINNER" if place == 1 else ""
        print(f"  {place}. {name:<26}{chips:>7} chips{tag}")

    if history is not None:
        history.close()
        print(f"\nWrote {history.count} hands to {args.history}")


if __name__ == "__main__":
    main()
