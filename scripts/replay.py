"""Replay hands from a saved history file.

    python scripts/sitngo.py --stack 200 tag maniac fish --history data/h.jsonl
    python scripts/replay.py data/h.jsonl            # replay every hand
    python scripts/replay.py data/h.jsonl --hand 3   # just hand #3
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse  # noqa: E402

from pokersim.history import read_hands  # noqa: E402
from pokersim.replay import format_replay  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", help="a JSONL hand-history file")
    ap.add_argument("--hand", type=int, help="replay only this hand number")
    args = ap.parse_args()

    records = read_hands(args.path)
    if not records:
        raise SystemExit(f"no hands found in {args.path}")

    for r in records:
        if args.hand is not None and r.get("hand_number") != args.hand:
            continue
        print("\n".join(format_replay(r)))
        print()


if __name__ == "__main__":
    main()
