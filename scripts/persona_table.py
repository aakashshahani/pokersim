"""A table of distinct personalities that build reads on each other as they play.

The hand is driven by the LangGraph state machine (pokersim.graph), and a shared
TableMemory accumulates each seat's stats so agents can adapt.

    # free and fast: equity bots imitating each persona's aggression
    python scripts/persona_table.py --hands 100 tag lag passive maniac

    # the real thing: one local model, distinct persona prompts, adapting via memory
    python scripts/persona_table.py --hands 20 --engine ollama:llama3.2:3b tag maniac gto

Persona keys: tag, lag, passive, maniac, gto (see pokersim/personas.py).
With --engine eq (default) it runs for free; with an Ollama model it is still free.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, PROVIDERS  # noqa: E402
from pokersim.chat import TableChat  # noqa: E402
from pokersim.graph import run_hand_graph  # noqa: E402
from pokersim.memory import TableMemory  # noqa: E402
from pokersim.personas import get  # noqa: E402


def build_seats(persona_keys, engine, memory, chat):
    seats = []
    for i, key in enumerate(persona_keys):
        p = get(key)
        name = f"{p.name}[{key}]"
        if engine == "eq":
            seats.append(EquitySeat(name, aggression=p.aggression, iters=500))
        else:
            provider, _, model = engine.partition(":")
            if provider not in PROVIDERS:
                raise SystemExit(f"unknown engine {engine!r}")
            cfg = LLMConfig(model=model or "llama3.2:3b", base_url=PROVIDERS[provider],
                            api_key=os.environ.get(f"{provider.upper()}_API_KEY"), timeout=180)
            # The tilter gets a dynamic status line driven by its recent results.
            status_fn = _tilt_status(memory) if key == "tilter" else None
            # Sharing `memory` and `chat` is what lets each model read, adapt, and banter.
            seats.append(LLMSeat(name, LLMClient(cfg), persona=p.prompt, iters=400,
                                 memory=memory, status_fn=status_fn, chat=chat))
    return seats


def _tilt_status(memory):
    def status(view):
        if memory.on_tilt(view.seat_name):
            return ("You just lost a big pot and are ON TILT. Abandon discipline: "
                    "play looser and more aggressively to win it back.")
        return "Calm and disciplined."
    return status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+", help="2-6 persona keys")
    ap.add_argument("--engine", default="eq", help="'eq' (free) or e.g. ollama:llama3.2:3b")
    ap.add_argument("--hands", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    n = len(args.personas)
    if not 2 <= n <= 6:
        raise SystemExit("use between 2 and 6 personas")

    names = [f"{get(k).name}[{k}]" for k in args.personas]
    memory = TableMemory(names=names)
    chat = TableChat()
    players = build_seats(args.personas, args.engine, memory, chat)
    profit = [0] * n

    print(f"Table: {', '.join(names)}")
    print(f"Engine: {args.engine} | {args.hands} hands\n")
    # Fixed seats so the memory's per-seat stats stay tied to one player across hands.
    # (Position rotation for a fair leaderboard comes with the Phase 4 eval harness.)
    for h in range(args.hands):
        said = len(chat)
        result = run_hand_graph(players, [200] * n, (1, 2), seed=args.seed + h, memory=memory)
        memory.record_result({names[i]: result.payoffs[i] for i in range(n)})  # tilter's mood
        for i in range(n):
            profit[i] += result.payoffs[i]
        # Show any banter from this hand as it happens.
        for speaker, text in chat.lines[said:]:
            print(f'  hand {h}: {speaker}: "{text}"')

    print(f"{'seat':<26}{'net':>8}{'bb/100':>10}")
    print("-" * 44)
    for i in sorted(range(n), key=lambda x: profit[x], reverse=True):
        print(f"{names[i]:<26}{profit[i]:>8}{profit[i] / 2 / args.hands * 100:>10.1f}")

    print("\nFinal reads (what the table learned about each player):")
    for name in names:
        print("  " + memory.read(name, min_hands=1))


if __name__ == "__main__":
    main()
