# pokersim

A poker table where the players are AI agents instead of people. You can drop in any
mix of players (humans, simple bots, or LLM agents that reason out loud and call real
math tools), sit them down, and watch them play Texas Hold'em under hidden information.
Every decision is visible and every result is scored, so you can measure which agents
actually play well and why.

Poker is just the first game. The engine is built so the environment can be swapped out
later for auctions, negotiations, and other multi-agent settings.

## Status: Phases 0 and 1 are done

Phase 1 adds the agents. There is now a free equity baseline bot, the deterministic math
tools the agents call, and an LLM seat that plays a legal hand. It stays free by design:
the tools are pure Python, and the LLM client talks to any OpenAI-compatible endpoint, so
you can run local Ollama models at zero cost. Because the client is provider-agnostic, you
can seat a different model in each chair and run a model-vs-model match for free.

  - `pokersim/tools/` a Monte Carlo equity calculator and a pot-odds calculator.
  - `pokersim/agents/EquitySeat` a no-LLM bot that plays off those tools. Free to run and
    the honest baseline the eval harness will score models against.
  - `pokersim/agents/LLMSeat` a model behind a seat. It gets the tool numbers in its
    prompt, returns a JSON decision, and every choice is validated and clamped to a legal
    action so a model can never make an illegal move. Its reasoning is kept for the live
    panel later.
  - `scripts/tournament.py` runs a match between any mix of seats and prints a bb/100
    leaderboard.

## Phase 0, the deterministic core

Phase 0 is the foundation everything else sits on. There is no AI in it, and that is on
purpose. The goal was to get the rules, the money, and the information boundaries correct
before any agent touches them, because if those are wrong then nothing built on top of them
means anything.

Here is what works today:

- A correct engine built on [`pokerkit`](https://pypi.org/project/pokerkit/). It deals,
  runs betting across all four streets, handles showdown, and pays out pots. Side pots
  included, with chips always conserved.
- The Seat abstraction. A seat is anything that can look at what it is allowed to see and
  return an action. Humans, scripted bots, random bots, and future LLM agents are all the
  same kind of thing, so AI vs AI, human vs AI, and mixed tables are just one table with
  different seats plugged in.
- No hidden information leaks. Each seat only ever sees its own two cards plus the shared
  board. The test suite plays hundreds of hands and checks, at every single decision, that
  a seat's view never contains an opponent's card.
- Action checking. Illegal moves like betting more chips than you have are rejected by the
  engine rather than trusted from the caller. That is the guardrail an LLM seat will need.
- Repeatable hands. Deals are seeded, so an evaluation run or a match between two models
  can be replayed exactly.

## The main idea

Reasoning is kept separate from computation. Deterministic code (this repo) owns the rules
and the math. The LLMs added in later phases own the personality, the reads, and the
strategy, and they have to call tools to get exact numbers rather than guessing at
probability in their heads. The orchestrator is a simple turn loop right now and becomes a
LangGraph state machine in Phase 2. The seat contract does not change when that happens.

```
orchestrator (turn loop)  ->  asks each Seat for an Action given its view
      |                              |
   PokerHand (engine)           Seat: human / scripted / random / LLM agent
   rules, pots, showdown             sees only its own cards plus the board
```

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows. Use source .venv/bin/activate on macOS or Linux
pip install -r requirements.txt

pytest -q                                  # 23 tests: engine, tools, agents, no-leak
python scripts/play_hand.py --seed 123     # watch a hand play out
python scripts/play_hand.py --human        # take seat 0 yourself against two bots

# a free match, equity bots vs a random bot
python scripts/tournament.py --hands 150 eq:0.3 eq:0.7 random

# model vs model with local Ollama (needs Ollama running, still free)
python scripts/tournament.py --hands 100 ollama:llama3.1 ollama:qwen2.5 eq
```

## Layout

```
pokersim/
  types.py          Action, SeatView, LegalActions, HandResult
  engine.py         PokerHand, the pokerkit wrapper plus the per-seat views
  orchestrator.py   play_hand(), the turn loop
  seats/            Seat base class plus Human, Scripted, and Random seats
  tools/            Monte Carlo equity and pot-odds calculators
  agents/           EquitySeat, the LLM client and LLMSeat, prompt serialization
  graph.py          the LangGraph state machine that drives a hand
  memory.py         TableMemory, structured opponent stats and reads, tilt tracking
  chat.py           TableChat, the table-talk channel agents banter through
  personas.py       named personalities (11 archetypes, from the Nit to the Maniac)
  session.py        Session, persistent stacks across hands with players busting out
  history.py        HandHistory, JSONL hand-history persistence for replay and eval
  commentary.py     the analyst: template (free) and LLM play-by-play commentators
  coach.py          the coach: real-time equity/pot-odds advice and post-hand review
  evaluation.py     the eval harness: bb/100 with confidence intervals + variance reduction
tests/              engine, positions, tools, agents, graph, memory, chat, session, history, commentary, coach, eval (55 tests)
scripts/play_hand.py       headless demo
scripts/play.py            sit down and play against the AI with a coach in your ear
scripts/tournament.py      run a fixed-stack match and print a bb/100 leaderboard
scripts/persona_table.py   a persona table that builds reads as it plays
scripts/sitngo.py          a single-table sit-and-go played until one winner remains
scripts/broadcast.py       play a session with live commentary calling the action
scripts/evaluate.py        rigorous bb/100 leaderboard with confidence intervals
```

## Roadmap

- Phase 0, deterministic core. Done.
- Phase 1, tools plus an LLM agent that plays a legal hand, and a free baseline bot. Done.
- Phase 2, a table of personas run by LangGraph, with structured opponent memory. Done.
- Phase 3, the analyst/commentator (TTS-ready) plus a human coach and interactive play. Done.
- Phase 4, the eval harness: bb/100 with confidence intervals and variance reduction. Done.
- Phase 3, a commentator agent plus a live coach for the human player.
- Phase 4, a headless evaluation harness. Win rates in big blinds per 100 hands with
  confidence intervals, variance reduction using duplicate hands, and model vs model
  tournaments.
- Phase 5, a web table with a live reasoning panel and human controls.
- Phase 6, make the environment swappable, publish the numbers, and deploy it.
