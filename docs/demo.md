# Demo material

Sample transcripts you can drop into the README or a post, plus how to record a real
GIF. (A GIF has to be captured on your machine; the commands below produce one.)

## Making a terminal GIF

The demos are terminal programs, so a terminal recorder is the easiest path.

**Option A, asciinema + agg (cross-platform, crisp):**

```bash
pip install asciinema
asciinema rec demo.cast -c "python scripts/broadcast.py --hands 8 tag lag maniac fish"
# then convert the cast to a GIF with agg (https://github.com/asciinema/agg)
agg demo.cast demo.gif
```

**Option B, Windows, ScreenToGif:** install ScreenToGif, hit record, run:

```bash
python scripts/broadcast.py --hands 8 tag lag maniac fish
```

**Best clips to record**
- `scripts/broadcast.py` with `--commentary ollama:llama3.2:3b` for lively commentary.
- `scripts/sitngo.py` for players busting out down to a winner.
- `scripts/play.py` to show the coach advising a human before each decision.
- `scripts/evaluate.py` for the bb/100 leaderboard with confidence intervals.

Then drop it into the README with `![demo](docs/demo.gif)`.

## Sample transcript: sit-and-go

```
Sit & Go: The Rock[tag], The Shark[lag], The Calling Station[passive], The Maniac[maniac], The Fish[fish]
Engine: eq | starting stack 300 | blinds 1/2

  hand 4: The Maniac[maniac] busts out (finishes 5)
  hand 22: The Calling Station[passive] busts out (finishes 4)
  hand 29: The Shark[lag] busts out (finishes 3)
  hand 48: The Fish[fish] busts out (finishes 2)

Finished in 48 hands. Final standings:
  1. The Rock[tag]                1500 chips  WINNER
```

## Sample transcript: live commentary (local model)

```
--- Hand 1 ---
  | "AND THE MANIAC TAKES IT DOWN! What a monster shove on the river!
  | And that raises a question - was The Maniac just bluffing or did he actually have a big hand?"

--- Hand 2 ---
  | "The Rock just takes him down with a massive bluff! The Aggressive Aggressor meets his match!
  | What was The Rock thinking? Did he see maniac's 100% VPIP?"
```

## Sample transcript: coached play (auto-follow)

```
=== Hand 1 result: You net +8  (stack now 308) ===
Coach review:
  - Decision 1: good, check_call matched the read.
  - Decision 2: good, raise matched the read.
```
