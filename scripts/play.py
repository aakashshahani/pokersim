"""Sit down and play against the AI, with a coach in your ear.

You take a seat at the table against AI opponents. Before each of your decisions the
coach tells you your equity, the pot odds, and the profitable play. After each hand it
reviews what you did versus what it recommended. You never see the opponents' cards or
thoughts, only your own view plus the coach's advice.

    # play against equity bots, with the free coach (interactive, reads your input)
    python scripts/play.py --stack 300 tag lag maniac

    # watch the coach play itself perfectly, no typing (great for a quick demo)
    python scripts/play.py --auto --hands 6 tag lag maniac

    # opponents driven by a local model instead of equity bots
    python scripts/play.py --engine ollama:llama3.2:3b tag maniac
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import EquitySeat, LLMSeat  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, PROVIDERS  # noqa: E402
from pokersim.coach import TemplateCoach, coached_input, follow_coach  # noqa: E402
from pokersim.memory import TableMemory  # noqa: E402
from pokersim.personas import get  # noqa: E402
from pokersim.seats import HumanSeat  # noqa: E402
from pokersim.session import Session  # noqa: E402
from pokersim.types import Action, ActionType  # noqa: E402


def make_opponents(persona_keys, engine, memory):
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


def stdin_ask(view, advice) -> Action:
    """Prompt the human at the terminal, after showing the coach's advice."""
    legal = view.legal
    print(f"\n  Your cards: {' '.join(view.hole_cards)}   Board: {' '.join(view.board) or '-'}")
    print(f"  Pot: {view.pot}   To call: {legal.to_call}")
    print(f"  >> {advice.rationale}")
    opts = []
    if legal.can_fold:
        opts.append("(f)old")
    if legal.can_check_call:
        opts.append("(c)heck/call")
    if legal.can_raise:
        opts.append(f"(r)aise {legal.min_raise_to}-{legal.max_raise_to}")
    while True:
        choice = input(f"  {'  '.join(opts)}  [enter=take advice] > ").strip().lower()
        if choice == "":
            return advice.recommended
        if choice.startswith("f") and legal.can_fold:
            return Action(ActionType.FOLD)
        if choice.startswith("c") and legal.can_check_call:
            return Action(ActionType.CHECK_CALL)
        if choice.startswith("r") and legal.can_raise:
            parts = choice.split()
            amt = int(parts[1]) if len(parts) > 1 else legal.min_raise_to
            return Action(ActionType.RAISE, max(legal.min_raise_to, min(legal.max_raise_to, amt)))
        print("  invalid, try again")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("personas", nargs="+", help="1-7 opponent persona keys")
    ap.add_argument("--engine", default="eq")
    ap.add_argument("--stack", type=int, default=300)
    ap.add_argument("--hands", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--auto", action="store_true", help="follow the coach automatically, no typing")
    args = ap.parse_args()

    coach = TemplateCoach(iters=800)
    decisions: list = []
    ask = follow_coach if args.auto else stdin_ask

    # Build the memory up front with every player's name so opponents can share it.
    opp_names = [f"{get(k).name}[{k}]" for k in args.personas]
    memory = TableMemory(names=["You"] + opp_names)
    opponents = make_opponents(args.personas, args.engine, memory)
    human = HumanSeat("You", input_fn=coached_input(coach, decisions, ask))
    seats = [human] + opponents

    sng = Session(seats, starting_stack=args.stack, blinds=(1, 2), memory=memory)
    print(f"You vs {', '.join(s.name for s in opponents)}  (stack {args.stack})\n")

    hand_no = 0
    while not sng.over() and hand_no < args.hands and sng.stacks["You"] > 0:
        decisions.clear()
        result = sng.play_hand(seed=args.seed + hand_no)
        hand_no += 1
        net = result.record["payoffs"][result.record["players"].index("You")]
        print(f"\n=== Hand {hand_no} result: You net {net:+d}  (stack now {sng.stacks['You']}) ===")
        if decisions:
            print("Coach review:")
            for note in coach.review(decisions):
                print("  - " + note)

    print(f"\nDone. Your final stack: {sng.stacks['You']} chips.")


if __name__ == "__main__":
    main()
