# pokersim

[![CI](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml)

A poker table where the players are AI agents. Drop in any mix of players (humans,
simple bots, or LLM agents that reason out loud and call real math tools), sit them
down, and watch them play Texas Hold'em under hidden information. Every decision is
visible, every result is scored with real statistics, and you can measure which agents
actually play well and why.

Poker is the first environment. The engine is built so the reasoning, memory,
evaluation, and orchestration underneath it are general, and the environment itself can
be swapped later.

It is also **free to run**: the tools are pure Python and the LLM client talks to any
OpenAI-compatible endpoint, so local Ollama models cost nothing. You never need a paid
API, even for model-vs-model matches.

![the live web table](docs/table.png)

*The live web table (`python scripts/serve.py`): agents play in the browser with their
reasoning shown on each pod and the action streamed live. Below, the same thing in the
terminal.*

![demo](docs/demo.gif)

## The core idea

Reasoning is kept separate from computation. Deterministic code owns the rules and the
math (equity, pot odds, hand ranking). The LLMs own persona, reads, strategy, and table
talk, and they must call the tools to get exact numbers rather than guessing at
probability in their heads. That split is what makes the agents both more correct and
more interesting, and it is the thing that makes this real engineering rather than a
prompt in a loop.

## What it does

- **Plays correct poker.** A deterministic engine (built on `pokerkit`) handles betting
  across all streets, showdown, and pots including side pots, with chips always
  conserved. Every seat is handed only its own cards plus the public board, and a test
  suite proves no view ever leaks an opponent's hole cards.
- **Runs any mix of players.** A seat is anything that turns its view into an action, so
  humans, scripted bots, free equity bots, and LLM agents are interchangeable. AI vs AI,
  human vs AI, and mixed tables are the same table with different seats.
- **Gives agents real tools.** A Monte Carlo equity calculator and a pot-odds calculator,
  both pure Python. LLM agents get the numbers in their prompt and every action they
  return is validated and clamped to a legal move, so a model can never break the game.
- **Has personalities that adapt.** Fifteen personas (tight-aggressive, maniac, calling
  station, exploiter, trickster, and more), structured opponent memory that builds reads
  from public actions, a tilt mechanism, and a table-talk channel the agents banter
  through and react to.
- **Keeps score honestly.** An evaluation harness reports bb/100 per player with 95%
  confidence intervals and duplicate-hand variance reduction, so model-vs-model results
  mean something instead of being noise.
- **Narrates and coaches.** A commentator calls the action (free template or lively LLM,
  text ready for text-to-speech), and a coach advises a human player in real time with
  exact equity and pot odds, then reviews the hand afterward.
- **Persists and runs to completion.** Sessions carry stacks between hands so players
  bust out and a single winner emerges, and every hand is written to a JSONL history for
  replay and analysis.

## Architecture

```
orchestrator (LangGraph state machine)  ->  asks each Seat for an Action given its view
      |                                          |
   PokerHand (engine)                      Seat: human / scripted / equity / LLM agent
   rules, pots, showdown, betting log           |  sees only its own cards plus the board
      |                                     calls -> deterministic tools (equity, pot odds)
   TableMemory (reads)  TableChat (banter)  HandHistory (JSONL)  Commentator  Coach
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. Use source .venv/bin/activate on macOS or Linux
pip install -r requirements.txt
pytest -q                         # 71 tests
```

Everything below runs for free with the built-in equity bots. Add `--engine ollama:MODEL`
(with Ollama running) to drive seats with real local models.

```bash
# rigorous leaderboard: bb/100 with confidence intervals and variance reduction
python scripts/evaluate.py --base-hands 300 tag lag passive maniac

# a single-table sit-and-go played until one winner remains
python scripts/sitngo.py --stack 300 tag lag passive maniac fish

# a session with live commentary calling the action
python scripts/broadcast.py --hands 8 tag lag maniac fish

# sit down and play yourself, with a coach in your ear
python scripts/play.py --stack 300 tag lag maniac

# save a session's hands, then replay one step by step
python scripts/sitngo.py --stack 200 tag maniac fish --history data/h.jsonl
python scripts/replay.py data/h.jsonl --hand 0

# watch different models play each other (needs Ollama)
python scripts/evaluate.py --base-hands 40 --engine ollama:llama3.2:3b tag maniac gto
```

The live web table (a real-time browser view with a reasoning panel and optional spoken
commentary via the Web Speech API):

```bash
pip install -e ".[web]"           # FastAPI + uvicorn
python scripts/serve.py           # then open http://localhost:8000
```

## Example output

Evaluation with variance reduction (the win rates are stable and the ranking is sensible,
and note the harness is honest: the confidence intervals show you would need even more
hands to call any single matchup decided):

```
player                      hands    bb/100      95% CI
--------------------------------------------------------
The Shark[lag]               2000      35.8    +/- 63.4
The Rock[tag]                2000      28.8    +/- 56.8
The Maniac[maniac]           2000     -24.5    +/- 67.8
The Calling Station[passive] 2000     -40.1    +/- 65.6
```

LLM commentary (from a local model, weaving in the scouting reads):

```
| "AND THE MANIAC TAKES IT DOWN! What a monster shove on the river!
| What was The Rock thinking? Did he see maniac's 100% VPIP, or was this
|  all about getting paid off on the back end?"
```

## Project layout

```
pokersim/
  types.py          Action, SeatView, LegalActions, HandResult
  engine.py         PokerHand, the deterministic pokerkit wrapper, views, betting log
  orchestrator.py   play_hand(), the simple turn loop
  graph.py          the LangGraph state machine that drives a hand
  seats/            Seat base class plus Human, Scripted, and Random seats
  tools/            Monte Carlo equity and pot-odds calculators
  agents/           EquitySeat, the LLM client and LLMSeat, prompt serialization
  personas.py       fifteen named personalities
  memory.py         TableMemory, structured opponent reads and tilt tracking
  chat.py           TableChat, the table-talk channel
  session.py        persistent stacks across hands with players busting out
  history.py        JSONL hand-history persistence
  commentary.py     the analyst: template and LLM commentators
  coach.py          real-time advice and post-hand review for a human
  evaluation.py     bb/100 with confidence intervals and variance reduction
  replay.py         reconstruct a saved hand step by step from its history record
  stream.py         event-emitting runner that feeds the live web view
  server.py         FastAPI backend: serves the table and streams a game over WebSocket
web/index.html      the browser table (oval felt, pods, reasoning panel, live commentary)
tests/              71 tests, run in CI on every push
scripts/            runnable demos (see Quick start), plus serve.py, replay.py, screenshot.py
```

## Notes

- **Free and local.** With Ollama you can run many different models at no cost, which is
  how model-vs-model works for free. The `LLMClient` is OpenAI-compatible, so a free
  hosted tier (Groq, OpenRouter) or a paid model is a one-line config change. Set
  `GROQ_API_KEY` and the web UI offers Groq's bigger free-tier models automatically.
- **Range-aware.** Agents estimate each opponent's likely *range* of hands (from their
  reads and their actions this hand) and compute equity against that, not against random
  cards, so a raise correctly lowers a weak holding's equity. `scripts/ablation.py`
  measures whether table talk actually changes decisions.
- **Small models trade accuracy for speed.** Local 3B to 8B models play and comment
  entertainingly but embellish and make mistakes. A larger model tightens that up.
- **Poker variance is real.** The eval harness reports confidence intervals precisely so
  that noisy results are not mistaken for skill.

## Roadmap

- Phase 0, deterministic core. Done.
- Phase 1, tools plus an LLM agent that plays a legal hand, and a free baseline bot. Done.
- Phase 2, a table of personas run by LangGraph, with structured opponent memory. Done.
- Phase 3, the analyst/commentator (TTS-ready) plus a human coach and interactive play. Done.
- Phase 4, the eval harness: bb/100 with confidence intervals and variance reduction. Done.
- Phase 5, a web table (PokerStars-style) with a live reasoning panel and audio commentary. Done.
- Phase 6, make the environment swappable and publish the numbers.

## License

MIT. See [LICENSE](LICENSE).
