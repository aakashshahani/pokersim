# 1. Deck seeds and intervals in measured matches

Date: 2026-12-21

## Problem

`run_match` seeded deck `b` with `seed + b`. A 200-deck match with seed 0 and another with seed 1
share 199 decks, so repeating a match "with a new seed" mostly replayed the same cards.

It also used 1.96 standard errors for the 95% interval. That is right for many blocks, but matches
with a language model are short. With 6 decks the correct factor is 2.57, and 1.96 calls about 11%
of break-even players winners or losers instead of 5%.

## Decision

- Each deck's seed comes from hashing the match seed and the deck number together.
- The interval uses Student's t with (decks - 1) degrees of freedom, from a small table and a series,
  so the browser build needs no SciPy.

## Consequences

- The same command now deals different cards than before, so results from `run_match` made earlier
  cannot be reproduced exactly. `docs/experiment_results.txt` is one of them; its 18-hand intervals
  should be read as about 31% wider. The Elo table uses its own script and is unchanged.
- Poker results have heavier tails than the t interval assumes, so very short matches can still mislead.
