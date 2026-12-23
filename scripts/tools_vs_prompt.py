"""Does letting the model call its own tools beat handing it the numbers?

One local model plays the same decks twice against the same two equity bots, 3-handed,
every deck in all three seats:

  prompt  LLMSeat: its equity and pot odds are computed for it and written in the prompt
  tools   ToolCallingSeat: it must ask for them, one JSON request at a time

A third run puts a plain equity bot in the same seat, to show what no model at all scores.
Because the decks are the same, the two agents are compared deck by deck, which removes
most of the card luck. The number of decks is fixed before the run, and every deck is
written to the results file as it finishes, so a stopped run continues where it left off.

A first run was stopped after 15 decks: the tool-calling agent used up its steps asking for
tools and folded 83% of its decisions, so it measured the step limit. The agent now has to
decide on its last step, is told when it repeats a tool, and is not offered "reads" when it has
no memory. That was tried on decks 9001 and 9002, then the tools arm was played again from
deck 0. The old rows are kept in the results file as "tools_before". The plan was 40 decks; it was
cut to 20 to save time, after one deck of the new run.

Those 20 decks were too few to call, so a second run was fixed before it started: 60 new decks,
numbers 100 to 159, reported on their own. Adding decks to the first run until it looked
clear would find a difference sooner or later even if there is none.

    python scripts/tools_vs_prompt.py --model gemma2:2b --decks 20     # needs Ollama
    python scripts/tools_vs_prompt.py --first 100 --decks 60 --out docs/tools_vs_prompt_2.jsonl
    python scripts/tools_vs_prompt.py --report                         # summary only
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pokersim.agents import EquitySeat, LLMSeat, ToolCallingSeat  # noqa: E402
from pokersim.agents.llm import LLMClient, LLMConfig, LLMError  # noqa: E402
from pokersim.evaluation import run_match, t975  # noqa: E402

BB = 2
SEATS = 3
ARMS = ("prompt", "tools", "bot")


def challenger(arm: str, model: str, deck: int):
    client = LLMClient(LLMConfig(model=model, temperature=0.0, timeout=120))
    if arm == "prompt":
        return LLMSeat("CH", client, iters=250, rng=random.Random(deck))
    if arm == "tools":
        return ToolCallingSeat("CH", client, iters=250, rng=random.Random(deck))
    return EquitySeat("CH", iters=250, rng=random.Random(deck))


def play_deck(arm: str, model: str, deck: int) -> dict:
    """One deck in all three seats. The bots restart from the same state for every arm."""
    bots = [EquitySeat("TAG", aggression=0.6, looseness=0.30, iters=250, rng=random.Random(1000 + deck)),
            EquitySeat("LAG", aggression=0.8, looseness=0.70, iters=250, rng=random.Random(2000 + deck))]
    seat = challenger(arm, model, deck)
    t0 = time.perf_counter()
    result = run_match([seat, *bots], base_hands=1, bb=BB, seed=deck)[0]
    return {"arm": arm, "model": model, "deck": deck, "net": result.total_net,
            "seconds": round(time.perf_counter() - t0, 1),
            **{k: getattr(seat, k, 0) for k in
               ("n_decisions", "n_fallbacks", "n_network_failures", "n_illegal", "n_tool_calls")}}


def interval(values: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width, in bb/100, of per-deck chip totals."""
    n = len(values)
    mean = sum(values) / n
    sd = (sum((v - mean) ** 2 for v in values) / (n - 1)) ** 0.5
    to_bb100 = 100 / (SEATS * BB)
    return mean * to_bb100, t975(n - 1) * sd / n**0.5 * to_bb100


def report(rows: list[dict]) -> str:
    by_arm = {a: {r["deck"]: r for r in rows if r["arm"] == a} for a in ARMS}
    decks = sorted(set.intersection(*(set(d) for d in by_arm.values())))
    if len(decks) < 2:
        return "fewer than 2 decks finished by every arm: nothing to report yet"
    out = [f"{len(decks)} decks x {SEATS} seats = {len(decks) * SEATS} hands per row", "",
           "| Player | bb/100 | 95% interval | Legal, usable decisions "
           "| Tool calls per decision | Seconds per decision |",
           "|---|---|---|---|---|---|"]
    names = {"prompt": "Model, numbers in the prompt", "tools": "Model, calls its own tools",
             "bot": "Equity bot, no model"}
    for arm in ARMS:
        r = [by_arm[arm][d] for d in decks]
        total = {k: sum(x[k] for x in r) for k in
                 ("n_decisions", "n_fallbacks", "n_illegal", "n_tool_calls", "seconds")}
        mean, half = interval([x["net"] for x in r])
        n = total["n_decisions"]
        model_cells = ("n/a | n/a | n/a" if arm == "bot" else
                       f"{1 - (total['n_fallbacks'] + total['n_illegal']) / n:.0%} of {n} | "
                       f"{total['n_tool_calls'] / n:.2f} | {total['seconds'] / n:.1f}")
        out.append(f"| {names[arm]} | {mean:+.0f} | {mean - half:+.0f} to {mean + half:+.0f} | {model_cells} |")
    out.append("")
    for a, b, text in (("tools", "prompt", "Tools minus prompt"), ("prompt", "bot", "Prompt minus bot"),
                       ("tools", "bot", "Tools minus bot")):
        mean, half = interval([by_arm[a][d]["net"] - by_arm[b][d]["net"] for d in decks])
        verdict = "a real difference" if abs(mean) > half else "no difference this run can show"
        out.append(f"- {text}, same decks: {mean:+.0f} bb/100 ({mean - half:+.0f} to {mean + half:+.0f}): {verdict}")
    old = [r for r in rows if r["arm"] == "tools_before"]
    if n := sum(r["n_decisions"] for r in old):
        ok = 1 - sum(r["n_fallbacks"] + r["n_illegal"] for r in old) / n
        out += ["", f"Before the last-step fix the tool-calling agent gave a usable decision {ok:.0%} of the "
                    f"time ({n} decisions, {len(old)} decks)."]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="gemma2:2b")
    ap.add_argument("--decks", type=int, default=20)
    ap.add_argument("--first", type=int, default=0, help="number of the first deck")
    ap.add_argument("--out", type=Path, default=Path("docs/tools_vs_prompt.jsonl"))
    ap.add_argument("--report", action="store_true", help="summarise the results file and stop")
    args = ap.parse_args()

    rows = [json.loads(x) for x in args.out.read_text(encoding="utf-8").splitlines()] if args.out.exists() else []
    rows = [r for r in rows if r["model"] == args.model]
    if not args.report:
        try:
            LLMClient(LLMConfig(model=args.model, timeout=120)).chat("Reply in JSON.", '{"ready": true}')
        except LLMError as e:
            sys.exit(f"cannot reach the model, nothing was played: {e}")
        done = {(r["arm"], r["deck"]) for r in rows}
        for deck in range(args.first, args.first + args.decks):
            for arm in ARMS:
                if (arm, deck) in done:
                    continue
                row = play_deck(arm, args.model, deck)
                if row["n_network_failures"]:
                    sys.exit(f"lost the model during deck {deck}; that deck was not saved, run again to continue")
                rows.append(row)
                with args.out.open("a", encoding="utf-8", newline="\n") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(row, flush=True)
    print(report(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
