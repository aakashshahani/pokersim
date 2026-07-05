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
_RVAL = {r: i for i, r in enumerate(_RANKS, start=2)}  # '2'->2 ... 'A'->14


def _combo_score(a: str, b: str) -> float:
    """Heuristic preflop strength of a two-card combo, only used to rank hands into
    ranges. Pairs and high suited connectors score high; junk scores low."""
    r1, r2 = _RVAL[a[0]], _RVAL[b[0]]
    hi, lo = max(r1, r2), min(r1, r2)
    if r1 == r2:  # pocket pair
        return 30 + hi * 6
    score = hi * 2 + lo
    if a[1] == b[1]:      # suited
        score += 6
    gap = hi - lo
    score += {1: 5, 2: 3, 3: 1}.get(gap, 0)  # connectedness
    if lo >= 10:          # both broadway
        score += 4
    return score


# Rank every one of the 1326 combos and store each one's percentile (0..1). A "range
# of the top 20%" is then just the combos whose percentile <= 0.20.
_ALL_COMBOS = [(_FULL_DECK[i], _FULL_DECK[j])
               for i in range(52) for j in range(i + 1, 52)]
_RANKED = sorted(_ALL_COMBOS, key=lambda ab: -_combo_score(*ab))
_COMBO_PCT = {frozenset(ab): (idx + 1) / len(_RANKED) for idx, ab in enumerate(_RANKED)}


def _sample_in_range(avail: list[str], frac: float, rng: random.Random):
    """Draw a two-card hand from `avail` that falls in the top-`frac` of all hands."""
    if len(avail) < 2:
        return None
    for _ in range(40):  # rejection sampling; ranges are rarely tighter than a few %
        a, b = rng.sample(avail, 2)
        if _COMBO_PCT[frozenset((a, b))] <= frac:
            return (a, b)
    return tuple(rng.sample(avail, 2))  # give up and take any legal hand


def range_equity(
    hole: tuple[str, ...] | list[str],
    board: tuple[str, ...] | list[str],
    opponent_ranges: list[float],
    iters: int = 1000,
    rng: random.Random | None = None,
) -> float:
    """Hero equity when each opponent holds a hand from an estimated RANGE, not a random
    two cards. `opponent_ranges[i]` is the fraction of hands opponent i would play here
    (0.2 = top 20%). Tighter ranges mean stronger opponents and lower hero equity, which
    is exactly the realism a raise should imply.
    """
    n = len(opponent_ranges)
    if n == 0:
        return 1.0
    rng = rng or random.Random()
    hero_t = [Card.new(c) for c in hole]
    board_t = [Card.new(c) for c in board]
    known = set(hole) | set(board)
    deck = [c for c in _FULL_DECK if c not in known]
    need = 5 - len(board_t)

    wins = ties = played = 0
    for _ in range(iters):
        used = set(known)
        opp_hands = []
        ok = True
        for frac in opponent_ranges:
            avail = [c for c in deck if c not in used]
            hand = _sample_in_range(avail, frac, rng)
            if hand is None:
                ok = False
                break
            used.update(hand)
            opp_hands.append([Card.new(x) for x in hand])
        if not ok:
            continue
        remaining = [c for c in deck if c not in used]
        runout = [Card.new(x) for x in rng.sample(remaining, need)] if need else []
        full = board_t + runout
        hero_score = _EVAL.evaluate(full, hero_t)
        best_opp = min(_EVAL.evaluate(full, oh) for oh in opp_hands)
        played += 1
        if hero_score < best_opp:
            wins += 1
        elif hero_score == best_opp:
            ties += 1
    return (wins + ties * 0.5) / played if played else 0.0


def exact_equities(
    holes: list[tuple[str, ...] | list[str]],
    board: tuple[str, ...] | list[str],
    iters: int = 1200,
    rng: random.Random | None = None,
) -> list[float]:
    """Win probability for each player when ALL hole cards are known.

    This is the "TV graphic" equity: given every live player's actual cards and the
    current board, simulate the remaining board runouts and return each player's share
    of the pot (ties split). Updates naturally as the board fills in. Only meaningful
    in broadcast mode, where every hand is visible.
    """
    n = len(holes)
    if n == 0:
        return []
    if n == 1:
        return [1.0]
    rng = rng or random.Random()

    thands = [[Card.new(c) for c in h] for h in holes]
    board_cards = [Card.new(c) for c in board]
    known = {c for h in holes for c in h} | set(board)
    deck = [Card.new(c) for c in _FULL_DECK if c not in known]
    need = 5 - len(board_cards)

    wins = [0.0] * n
    runs = 1 if need == 0 else iters
    for _ in range(runs):
        full = board_cards + (rng.sample(deck, need) if need else [])
        scores = [_EVAL.evaluate(full, th) for th in thands]
        best = min(scores)
        winners = [i for i, s in enumerate(scores) if s == best]
        share = 1.0 / len(winners)
        for i in winners:
            wins[i] += share
    return [w / runs for w in wins]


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
