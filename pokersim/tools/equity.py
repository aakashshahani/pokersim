"""Monte Carlo hand equity.

Given the hero's hole cards and the current board, estimate the probability of
winning (ties counted as half) against N random opponent hands by simulating many
random runouts. This is the number an LLM agent is bad at guessing and must ask for.

Uses treys for fast hand evaluation. treys scores are "lower is better", so the best
hand at showdown is the minimum score.
"""

from __future__ import annotations

import random

from treys import Card, Evaluator

_RANKS = "23456789TJQKA"
_SUITS = "shdc"
_FULL_DECK = [r + s for r in _RANKS for s in _SUITS]
_EVAL = Evaluator()


def monte_carlo_equity(
    hole: tuple[str, ...] | list[str],
    board: tuple[str, ...] | list[str],
    n_opponents: int = 1,
    iters: int = 2000,
    rng: random.Random | None = None,
) -> float:
    """Return hero's equity in [0, 1].

    `hole` and `board` use short codes like "Ah", "Td". `n_opponents` is how many
    live opponents to simulate. `iters` trades accuracy for speed (~2000 is plenty
    for play; the eval harness can crank it up). `rng` makes results reproducible.
    """
    if n_opponents < 1:
        return 1.0  # everyone else folded; hero holds the pot uncontested
    rng = rng or random.Random()

    hero = [Card.new(c) for c in hole]
    board_cards = [Card.new(c) for c in board]
    known = set(hole) | set(board)
    deck = [Card.new(c) for c in _FULL_DECK if c not in known]

    need_board = 5 - len(board_cards)
    draw = n_opponents * 2 + need_board

    wins = ties = 0
    for _ in range(iters):
        sample = rng.sample(deck, draw)
        opp_hands = [sample[i * 2 : i * 2 + 2] for i in range(n_opponents)]
        full_board = board_cards + sample[n_opponents * 2 :]
        hero_score = _EVAL.evaluate(full_board, hero)
        best_opp = min(_EVAL.evaluate(full_board, oh) for oh in opp_hands)
        if hero_score < best_opp:
            wins += 1
        elif hero_score == best_opp:
            ties += 1
    return (wins + ties * 0.5) / iters
