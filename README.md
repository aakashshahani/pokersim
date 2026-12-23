# pokersim

[![CI](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml/badge.svg)](https://github.com/aakashshahani/pokersim/actions/workflows/ci.yml)

**[Play it in your browser: pokersim-ai.vercel.app](https://pokersim-ai.vercel.app)**. The real Python engine runs on the page (compiled to WebAssembly with Pyodide): watch the bots play, or tick "I play a seat" and sit down against them with a coach. No server, no sign-up.

A platform for building and evaluating populations of AI agents competing under
hidden information. Poker is the first environment; a sealed-bid auction is the second.

**Highlights**
- **Two games on one platform.** The same agent + evaluation machinery drives two
  different games, and it **recovers known game theory** in the auction (truthful bidding
  wins a second-price auction, shading wins a first-price one), evidence it measures
  strategy correctly, not just poker.
- **A tool-calling (ReAct) agent.** An LLM that *decides which tools to call*, equity,
  pot odds, opponent reads, and chains them before acting, not a prompt with the numbers
  pre-filled. Tools are requested in JSON the prompt describes, not through a provider's native
  function calling, so it works with any chat model. Every action is validated and clamped legal, so a model can't break the game.
- **Evaluation with confidence intervals.** bb/100 with 95% confidence intervals, duplicate-hand
  variance reduction, an Elo ladder, and it flags runs the model mostly did not play as untrustworthy rather
  than reporting noise as a result.
- **A live web table you can play.** A streaming browser view with per-agent reasoning, chip
  animations, and spoken commentary, and you can take a seat against the AI with a coach in
  your ear (opponents' cards hidden).
- **Runs in your browser.** The same Python session loop the server uses runs on a static
  site under Pyodide, so anyone can play from a link.
- **Free to run. 170 tests, 93% coverage, CI on Python 3.11 and 3.12.** Local models cost
  nothing; no paid API required, ever.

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
probability in their heads. That split keeps every number exact: the models decide what to
do, and the code computes the odds.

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
  both pure Python. The plain LLM seat gets the numbers in its prompt, the ReAct agent calls
  the tools itself, and every action either returns is validated and clamped to a legal
  move, so a model can never break the game.
- **Has personalities that adapt.** Fifteen personas (tight-aggressive, maniac, calling
  station, exploiter, trickster, and more), structured opponent memory that builds reads
  from public actions, a tilt mechanism, and a table-talk channel the agents banter
  through and react to.
- **Keeps score.** An evaluation harness reports bb/100 per player with 95%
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

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full design and an account of what
was built here versus what stands on `pokerkit`/`treys`/`LangGraph`. There are two LLM
agents: a plain one that gets equity in its prompt, and a **tool-calling (ReAct) agent**
(`react.py`) that *decides which tools to call* and chains them before acting.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. Use source .venv/bin/activate on macOS or Linux
pip install -e ".[web,dev]"       # the package, the web table, and the test tools
pytest -q                         # 170 tests, 93% coverage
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

The same table also runs with no server at all, which is how the public site works:

```bash
python scripts/build_site.py               # writes site_dist/
python -m http.server -d site_dist 8080    # open http://localhost:8080
```

Tick **"I play a seat"** in the browser to sit down against the AI yourself, opponents'
cards stay hidden, a coach tells you your equity and the profitable play, and you click
Fold / Call / Raise (the game streams over a bidirectional WebSocket).

## Findings

**How do the equity-bot settings rank?** An Elo ladder over 1,200 hands of the equity bots,
free to run (about 5 minutes on my laptop). This is the exact command, with the script's
defaults (seed 0, 400-chip stacks reset every hand):

```bash
python scripts/elo.py --hands 1200 tag nit gto lag maniac herocaller fish passive
```

```
agent                     Elo      net    bb/100
------------------------------------------------
The Nit                  1617    -1166     -48.6
The Shark                1550    48989    2041.2
The Solver               1531   -23939    -997.5
The Rock                 1516    17672     736.3
The Maniac               1479   -18290    -762.1
The Fish                 1470    -5584    -232.7
The Hero Caller          1429    -5428    -226.2
The Calling Station      1406   -12254    -510.6
```

(Every name here is the same equity bot with its looseness and aggression dials set
differently; "The Solver" is the balanced setting, not a game-theory solver.)

Elo and net chips disagree, which is why I show both. Elo scores each hand as head-to-head
results (who finished ahead of whom) and ignores how big the win was, while net chips counts
only size. The Nit rates highest but ends slightly down on chips. The Shark wins by far the
most chips and is second in Elo. The Solver is third in Elo and the second biggest loser.
The Calling Station and The Hero Caller are at the bottom of the ladder. This is one seed,
so treat the close ratings in the middle as ties; the bots are free and deterministic, so
more hands or more seeds cost only time.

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

**Does calling its own tools beat being handed the numbers?** No: with a small local model
(gemma2:2b) it did worse. The model played the same 60 decks both ways, in all three seats, against
the same two bots:

| Player | bb/100 | 95% interval | Legal, usable decisions | Seconds per decision |
|---|---|---|---|---|
| Model, numbers in the prompt | -415 | -711 to -119 | 74% of 312 | 5.3 |
| Model, calls its own tools | -1465 | -2027 to -902 | 100% of 815 | 11.8 |
| Equity bot, no model | -72 | -365 to +222 | n/a | n/a |

Deck by deck, calling tools cost 1050 bb/100 (95% interval 393 to 1706) and took 2.2 times as long
per decision. Neither way of using the model beat the plain equity bot. One caution: 26% of the
replies in the prompt version were not usable moves. Those are played as a check if it is free and a fold if not, so
that row is partly the default's play. This run does not separate the two effects.

An earlier run of 20 decks gave -819 (from -1867 to +228), too wide to call. So the 60 decks were
fixed in advance, with new deck numbers (100 to 159), and are reported on their own rather than added
to the first 20. The first run also found a bug: the agent kept asking for tools until its steps ran
out, and only 17% of its decisions were usable. It now has to decide on its last step. Every deck is in
`docs/tools_vs_prompt.jsonl` and `docs/tools_vs_prompt_2.jsonl`; print the table above with
`python scripts/tools_vs_prompt.py --report --out docs/tools_vs_prompt_2.jsonl`.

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

## How the browser version works

The live table used to be driven by a loop inside the FastAPI server's thread, with the
human's click arriving through a blocking queue. That loop is now a Python generator,
`live.iter_session`: it yields every event the table draws (deal, action, street,
showdown, result, commentary) and, when it's the human's turn, yields a `your_turn`
event and waits for the move to be sent back in with `send()`.

Two hosts drive that one loop:

- **The server** (`server.py`) runs it in a thread, forwards events over a WebSocket and
  blocks on a queue for the click, exactly as before.
- **The browser** (`browser.py`, `web/engine.js`, `web/pyworker.js`) runs it inside
  Pyodide, CPython compiled to WebAssembly, in a Web Worker. JavaScript calls
  `advance()`, which runs the loop to the next point where the page has something to do
  (show an action and pause, show the commentary, or wait for a click) and returns the
  events. The page owns the timing, so Python never sleeps or blocks.

`scripts/build_site.py` packs the package and its two pure-Python dependencies (pokerkit
and treys, both MIT) into one 176 KB zip, so the page never needs PyPI. The engine is
ready about 3 seconds after the page opens. LLM seats stay on the server, which is where
a model lives.

## Things that went wrong

- **Every contested showdown was narrated as a fold.** pokerkit mucks a hand that can't
  win, as a real player would, so a three-way pot that went to the river often recorded
  only the winner's cards. The commentator counted shown hands to decide whether the pot
  was contested and said "Everyone folds" every time; the winning hand was never named on
  the table either. Records now carry `at_showdown` (who never folded), and a test plays
  check-down hands to keep it fixed.
- **A k-way tie paid out as half.** The equity calculator split any tie 50/50, which is
  wrong as soon as three hands chop. It now splits 1/k.
- **Elo depended on the order of the updates.** Scoring pairs one after another let the
  first update move the ratings the later ones used. Every pair is now scored against the
  ratings from before the hand.
- **Two players busting on the same hand were ranked by seat.** They're now ranked by the
  stack they started the hand with, the standard tournament rule.
- **A hosted model's firewall blocked the client.** Groq's Cloudflare front end rejected
  Python's default user agent; the client now sends its own and retries with backoff,
  honouring `Retry-After`.
- **The site leaned on PyPI.** The first browser build installed the two dependencies
  from PyPI on every visit and hit a 429 during testing. They're bundled now.
- **Model text went into the page as HTML.** Names, commentary and errors (which can come
  from a language model) were inserted unescaped. They're escaped now.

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
  stream.py         one hand as a generator of events (and a callback wrapper)
  live.py           the session loop shared by the server and the browser
  browser.py        the in-browser driver Pyodide runs
  server.py         FastAPI backend: serves the table and streams a game over WebSocket
  envs/auction.py   a second environment: a sealed-bid auction that recovers game theory
web/index.html      the browser table (oval felt, pods, reasoning panel, live commentary)
web/engine.js       steps the Python loop from the page in browser mode
web/pyworker.js     the Web Worker that runs Pyodide
tests/              170 tests (93% coverage), run in CI on Python 3.11 and 3.12
scripts/            runnable demos (see Quick start), plus elo.py, auction.py, gauntlet.py, serve.py, build_site.py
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
- Phase 5, a web table with a live reasoning panel and audio commentary. Done.
- Phase 6, a second environment (a sealed-bid auction) proving the platform generalizes. Done.
- Phase 7, the table on a public static site, running the engine in the browser. Done.

## License

MIT. See [LICENSE](LICENSE).
