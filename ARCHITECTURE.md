# Architecture

A short tour of how the pieces fit and, honestly, what was built here versus what stands
on the shoulders of good libraries.

## The one idea everything hangs on

**A `Seat` is anything that turns a `SeatView` into an `Action`.** That's the entire
contract. Because of it, a human, a scripted bot, a free equity bot, a plain LLM, and a
tool-calling LLM agent are all interchangeable, and nothing above the seat knows or cares
which is which. The same abstraction is why the *same* evaluation harness scores agents in
a completely different game (the auction environment).

```
SeatView (what a seat may see: its own cards + public state)  ->  Seat.decide()  ->  Action
```

The `SeatView` is the enforcement point for hidden information: it is built to contain only
the acting seat's own cards plus public state, so no seat, memory read, commentator, or
coach can ever see a folded or hidden hand. A test suite proves this over hundreds of hands.

## The layers

```
   run_hand_graph (LangGraph)  |  play_hand (loop)  |  play_hand_streaming (web events)
                    \                    |                    /
                              PokerHand  (engine)                    <- the rules
                                   |
     Seat.decide(SeatView) -> Action, validated + clamped legal before it is applied
      |            |              |                 |
   Human      EquitySeat      LLMSeat       ToolCallingSeat
              (heuristic)   (tools injected) (chooses/chains tools)
                    \_______________|________________/
                          deterministic tools: monte_carlo_equity, range_equity, pot_odds
```

Threaded through every decision: `TableMemory` (opponent reads, tilt, caught bluffs),
`TableChat` (table talk), and per-hand `HandHistory` (JSONL). On top sit the commentator,
the coach, the bb/100 + confidence-interval eval harness, and an Elo ladder.

## What was actually built here (vs. dependencies)

- **`pokerkit`** owns the hard, error-prone poker *rules* (betting legality, side pots, hand
  ranking). Reusing it instead of reimplementing was a deliberate call: the rules are exactly
  the part you should not hand-roll. The value added on top is the `PokerHand` wrapper, the
  no-leak per-seat views, the betting log, and legal-action validation.
- **`treys`** provides fast 5/7-card hand evaluation, used inside the equity tools.
- **`LangGraph`** models the turn loop as an explicit state machine. The loop is
  simple enough not to need it: the plain `play_hand` runner gives the same result (tested),
  and the server and browser tables play through a third runner that streams each event.

Everything else, the agents, the reasoning/computation split, the memory and reads, the
range-aware equity, the eval harness with variance reduction and confidence intervals, the
Elo ladder, the streaming web server, the browser table, and the auction environment, is
original.

## The design decisions worth defending

- **Reasoning vs. computation split.** LLMs are unreliable at probability, so deterministic
  tools compute equity/pot odds and the LLM only reasons. The `ToolCallingSeat` takes this
  further: the model *decides which tools to call* and chains them (a ReAct loop), rather than
  being handed the numbers.
- **Guardrails over trust.** Every action an LLM proposes is validated and clamped to a legal
  move, so a model can never break the game; illegal/fallback rates are tracked as a quality
  signal.
- **Honest evaluation.** Poker is high-variance, so results are reported as bb/100 with 95%
  confidence intervals and duplicate-hand variance reduction, and a run is flagged unreliable
  if a model was rate-limited into fallback actions.
- **Generalize by construction.** The auction environment reuses the agent + Elo machinery and
  *recovers known game theory* (truthful bidding wins a second-price auction, shading wins a
  first-price one), which is the evidence that this is a platform, not just a poker bot.

## Known limitations (the README's "Things that went wrong" has more)

The equity bots play sound fundamentals but are not solvers; rigorous LLM-vs-LLM benchmarking
is impractical on free API tiers; and the browser site runs only the free equity bots (LLM
seats and LLM commentary need the local server). The coach and a human seat work in both the
browser and the terminal.
