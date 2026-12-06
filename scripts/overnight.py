"""Overnight local-model tournament: which open model plays the best poker, for $0.

Seats a set of local Ollama models at one table (each playing the same neutral strategy,
so it is the MODEL being tested, not a persona), rotates positions for fairness, and keeps
a PERSISTENT Elo ladder plus a readable standings file that is rewritten after every hand.
Launch it and walk away, it saves progress continuously, survives model errors, and you can
read `data/overnight_standings.txt` any time.

    python scripts/overnight.py                       # all local models, neutral strategy
    python scripts/overnight.py --models llama3.2:3b,qwen2.5:3b,gemma2:2b --hands 3000

Everything is local and free; the only cost is time (local models are slow).
"""

from __future__ import annotations

import json
import random
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.agents import LLMSeat  # noqa: E402
from pokersim.agents.llm import PROVIDERS, LLMClient, LLMConfig  # noqa: E402
from pokersim.elo import Elo  # noqa: E402
from pokersim.graph import run_hand_graph  # noqa: E402
from pokersim.personas import get  # noqa: E402


def local_models():
    try:
        d = json.loads(urllib.request.urlopen("http://localhost:11434/api/tags", timeout=5).read())
        return [m["name"] for m in d.get("models", [])]
    except Exception:
        return []


def write_standings(path, elo, net, hand_no, started):
    lines = [f"# overnight model ladder  |  {hand_no} hands  |  "
             f"{(time.time()-started)/60:.0f} min elapsed",
             f"{'model':<20}{'Elo':>7}{'net':>10}{'bb/100':>10}"]
    for nm, r in elo.standings():
        bb = net[nm] / 2 / max(1, hand_no) * 100
        lines.append(f"{nm:<20}{r:>7.0f}{net[nm]:>10}{bb:>10.1f}")
    Path(path).write_text("\n".join(lines) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", help="comma-separated Ollama models (default: all local)")
    ap.add_argument("--persona", default="gto", help="neutral strategy for all seats")
    ap.add_argument("--hands", type=int, default=3000)
    ap.add_argument("--stack", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ladder", default="data/overnight_ladder.json")
    ap.add_argument("--standings", default="data/overnight_standings.txt")
    args = ap.parse_args()

    models = args.models.split(",") if args.models else local_models()
    if len(models) < 2:
        raise SystemExit(f"need >= 2 local models, found {models}. Pull some with `ollama pull`.")

    persona = get(args.persona).prompt
    seats = []
    for i, m in enumerate(models):
        cfg = LLMConfig(model=m, base_url=PROVIDERS["ollama"], timeout=120)
        seats.append(LLMSeat(m, LLMClient(cfg), persona=persona, iters=200, rng=random.Random(i + 1)))
    n = len(seats)
    names = [s.name for s in seats]
    elo = Elo.load(args.ladder, names)
    net = {nm: 0 for nm in names}

    print(f"Overnight ladder: {', '.join(names)}  ({args.hands} hands, neutral '{args.persona}')")
    print(f"Progress -> {args.standings} (updated every hand). Ctrl-C to stop anytime.\n", flush=True)
    started = time.time()
    for h in range(args.hands):
        order = [(i + h) % n for i in range(n)]
        table = [seats[i] for i in order]
        try:
            result = run_hand_graph(table, [args.stack] * n, (1, 2), seed=args.seed + h)
        except Exception as e:                       # never let one bad hand kill the run
            print(f"hand {h} error, skipping: {e}", flush=True)
            continue
        hand_net = {table[pos].name: result.payoffs[pos] for pos in range(n)}
        elo.update_hand(hand_net)
        for nm, v in hand_net.items():
            net[nm] += v
        elo.save(args.ladder)
        write_standings(args.standings, elo, net, h + 1, started)
        if (h + 1) % 10 == 0:
            top = elo.standings()[0]
            print(f"  {h+1} hands  |  leader: {top[0]} ({top[1]:.0f})  |  "
                  f"{(time.time()-started)/60:.0f} min", flush=True)

    print("\nFinal standings:", flush=True)
    print(Path(args.standings).read_text(), flush=True)


if __name__ == "__main__":
    main()
