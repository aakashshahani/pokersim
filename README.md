# pokersim

A poker table where the players are AI agents instead of people. You can drop in any
mix of players (humans, simple bots, or LLM agents that reason out loud and call real
math tools), sit them down, and watch them play Texas Hold'em under hidden information.
Every decision is visible and every result is scored, so you can measure which agents
actually play well and why.

Poker is just the first game. The engine is built so the environment can be swapped out
later for auctions, negotiations, and other multi-agent settings.

## Status: Phase 0 is done

Phase 0 is the foundation everything else sits on. There is no AI in it yet, and that is
on purpose. The goal was to get the rules, the money, and the information boundaries
correct before any agent touches them, because if those are wrong then nothing built on
top of them means anything.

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

pytest -q                                  # 12 tests: engine, side pots, no-leak, seats
python scripts/play_hand.py --seed 123     # watch a hand play out
python scripts/play_hand.py --hands 5      # five hands
python scripts/play_hand.py --human        # take seat 0 yourself against two bots
```

## Layout

```
pokersim/
  types.py          Action, SeatView, LegalActions, HandResult
  engine.py         PokerHand, the pokerkit wrapper plus the per-seat views
  orchestrator.py   play_hand(), the turn loop
  seats/            Seat base class plus Human, Scripted, and Random seats
tests/              engine correctness, side pots, the no-leak check, seat behavior
scripts/play_hand.py   headless demo
```

## Roadmap

- Phase 0, deterministic core. Done.
- Phase 1, one LLM agent that plays a legal hand by calling equity and pot-odds tools.
- Phase 2, a full table of agents with different personalities, run by LangGraph.
- Phase 3, a commentator agent plus a live coach for the human player.
- Phase 4, a headless evaluation harness. Win rates in big blinds per 100 hands with
  confidence intervals, variance reduction using duplicate hands, and model vs model
  tournaments.
- Phase 5, a web table with a live reasoning panel and human controls.
- Phase 6, make the environment swappable, publish the numbers, and deploy it.
