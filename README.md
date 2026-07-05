# pokersim

[![CI](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml)

A platform for building and rigorously evaluating populations of AI agents competing under
hidden information. Poker is the first environment; a sealed-bid auction is the second.

**Highlights**
- **A platform, not a poker bot.** The same agent + evaluation machinery drives two
  different games, and it **recovers known game theory** in the auction (truthful bidding
  wins a second-price auction, shading wins a first-price one), evidence it measures
  strategy correctly, not just poker.
- **A real tool-calling (ReAct) agent.** An LLM that *decides which tools to call*, equity,
  pot odds, opponent reads, and chains them before acting, not a prompt with the numbers
  pre-filled. Every action is validated and clamped legal, so a model can't break the game.
- **Honest, rigorous evaluation.** bb/100 with 95% confidence intervals, duplicate-hand
  variance reduction, an Elo ladder, and it flags rate-limited runs as untrustworthy rather
  than reporting noise as a result.
- **A live web table you can play.** A streaming browser view with per-agent reasoning, chip
  animations, and spoken commentary, and you can take a seat against the AI with a coach in
  your ear (opponents' cards hidden).
- **Free to run. 88% test coverage. CI green.** Local models cost nothing; no paid API
  required, ever.

![the live web table](docs/table.gif)

---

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

## The core idea

Reasoning is kept separate from computation. Deterministic code owns the rules and the
math (equity, pot odds, hand ranking). The LLMs own persona, reads, strategy, and table
talk, and they must call the tools to get exact numbers rather than guessing at
probability in their heads. That split is what makes the agents both more correct and
more interesting, and it is the thing that makes this real engineering rather than a
prompt in a loop.

## Poker concepts, in plain English

You don't need to know poker to follow this. The few ideas that matter:

- **Equity** = your chance of winning the hand right now, as a percentage. Pocket aces are
  ~85% before the flop; a weak hand is ~30%. We compute it by simulating thousands of random
  outcomes (a Monte Carlo).
- **Pot odds** = the price you're being offered to keep playing. If you must put in $25 to win
  a $100 pot, you need to win at least 25% of the time to break even. Compare your equity to
  the pot odds and you know whether calling makes money.
- **A range** = the *set* of hands an opponent might be holding. You never see their cards, so
  a good player reasons "someone who raised probably has a strong range," and adjusts. Our
  agents estimate opponent ranges instead of assuming random cards.
- **Position, bluffing, side pots** = who acts last (an advantage), betting big with a weak
  hand to make others fold, and how the pot splits when someone is all-in for less. The engine
  handles all of it correctly.

- **The "equity bot" (`EquitySeat`)** is our free, no-AI baseline player. It is simple but plays
  *sound fundamentals*: fold weak hands, only continue when your equity beats the pot odds, and
  bet your strong hands. It is **not** a "solver" (the near-perfect, game-theory-optimal bots
  pros train against, those model bluffing and bet-sizing and would crush it); think of it as a
  disciplined, honest intermediate player. Its math is exact; its strategy is deliberately
  simple. Different **personas** are the same bot with the dials turned, tight vs. loose (how
  many hands it plays) and passive vs. aggressive (how hard it bets).

**How we keep score:**
- **bb/100** = big blinds won per 100 hands, the standard poker win-rate unit. A strong winner
  might make +5 bb/100; our numbers look huge only because the bots use deep stacks and gamble.
- **Confidence intervals** = poker is so swingy that a small sample can lie, so we report a
  "± range" and only trust a result when the ranges don't overlap.
- **Elo** = the same rating system as chess: play many hands, and a number rises for who keeps
  winning and falls for who keeps losing.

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

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and an honest account of what
was built here versus what stands on `pokerkit`/`treys`/`LangGraph`. There are two LLM
agents: a plain one that gets equity in its prompt, and a **tool-calling (ReAct) agent**
(`react.py`) that *decides which tools to call* and chains them before acting.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. Use source .venv/bin/activate on macOS or Linux
pip install -r requirements.txt
pytest -q                         # 88 tests, 88% coverage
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

Tick **"I play a seat"** in the browser to sit down against the AI yourself, opponents'
cards stay hidden, a coach tells you your equity and the profitable play, and you click
Fold / Call / Raise (the game streams over a bidirectional WebSocket).

## Findings

**Which poker strategy dominates?** An Elo ladder over 1,200 hands of the equity bots
(computed in seconds, for free):

```
agent                  Elo       net
The Rock (tight-agg)  1602   +17,261
The Nit  (ultra-tight)1571    +6,970
The Solver (GTO)      1503    +4,228
The Shark (loose-agg) 1503    +7,371
The Maniac            1490    -4,953
The Hero Caller       1482   -19,854
The Fish              1461   -10,561
The Calling Station   1387      -462
```

Tight, disciplined play dominates and the loose, passive callers bleed chips, which is
*correct poker*. A separate 3,200-hand run with confidence intervals says the same thing
honestly: the tightest player is significantly ahead of break-even and the loose players
(Maniac, Fish, Calling Station) are significantly behind, while the middle of the pack
stays inside the error bars at this sample. Because the bots are free and deterministic,
you can scale to tens of thousands of hands for tighter intervals at no cost.

**Does the platform generalize past poker?** Yes, and it is checked against known theory.
`pokersim/envs/auction.py` is a sealed-bid auction scored by the same Elo/reproducible-run
machinery, and the evaluation **recovers game theory**:

```
second-price auction:  truthful bidder wins (+10.8/round); over/under-bidding loses.
first-price auction:   shaders win; the truthful bidder nets exactly 0.00.
```

That is the point of the project: the same agent + evaluation tools measure strategy
correctly in a completely different game. There is also a **learning bidder** that starts
truthful and, with only its own profit as feedback, hill-climbs its way down to a shading
strategy near the equilibrium, no theory told to it.

**On comparing frontier LLMs:** deliberately out of scope. Benchmarking GPT/Claude/Gemini
needs tens of thousands of hands per matchup, which costs money on paid APIs and is
impossible on free-tier quotas. The rigorous science here is done with free equity bots;
LLMs are used as a live, qualitative *showcase* (the web table, reasoning panel, commentary)
via free local models, and open-model comparison can be run as a free overnight Ollama batch.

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
  elo.py            Elo ratings (works on any game, poker or auction)
  replay.py         reconstruct a saved hand step by step from its history record
  stream.py         event-emitting runner that feeds the live web view
  server.py         FastAPI backend: serves the table and streams a game over WebSocket
  envs/auction.py   a second environment: a sealed-bid auction that recovers game theory
web/index.html      the browser table (oval felt, pods, reasoning panel, live commentary)
tests/              88 tests (88% coverage), run in CI on every push
scripts/            runnable demos (see Quick start), plus elo.py, auction.py, gauntlet.py, serve.py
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
- Phase 6, a second environment (a sealed-bid auction) proving the platform generalizes. Done.

## License

MIT. See [LICENSE](LICENSE).
