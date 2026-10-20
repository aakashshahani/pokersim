"""Monte Carlo hand equity.

Given the hero's hole cards and the current board, estimate the hero's expected
share of the pot (a k-way tie earns 1/k) against N random opponent hands by
simulating many random runouts. This is the number an LLM agent is bad at guessing and must ask for.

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


def _pot_share(hero_score: int, opp_scores: list[int]) -> float:
    """Hero's share of the pot for one runout (treys: lower score is better).
    A k-way split earns 1/k — counting every tie as half a win overstated
    multiway equity (a three-way chop is a third of the pot, not half)."""
    best_opp = min(opp_scores)
    if hero_score < best_opp:
        return 1.0
    if hero_score > best_opp:
        return 0.0
    return 1.0 / (1 + sum(1 for s in opp_scores if s == hero_score))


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
# Precompute the treys integer for every card once, so the hot loop never calls Card.new.
_CARD_INT = {c: Card.new(c) for c in _FULL_DECK}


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

    Opponents are sampled independently from their ranges (a small approximation: it
    ignores card-removal correlation between opponents), which keeps the hot loop fast.
    """
    n = len(opponent_ranges)
    if n == 0:
        return 1.0
    rng = rng or random.Random()
    hero_t = [_CARD_INT[c] for c in hole]
    board_t = [_CARD_INT[c] for c in board]
    known = set(hole) | set(board)
    deck = [c for c in _FULL_DECK if c not in known]
    need = 5 - len(board_t)

    # Precompute each opponent's in-range combos ONCE (excluding the fixed known cards),
    # so the loop just samples from a ready list instead of rebuilding+filtering the deck
    # every iteration. This is the whole speed-up.
    range_combos = []
    for frac in opponent_ranges:
        combos = [ab for ab in _RANKED
                  if _COMBO_PCT[frozenset(ab)] <= frac
                  and ab[0] not in known and ab[1] not in known]
        range_combos.append(combos or [ab for ab in _ALL_COMBOS
                                       if ab[0] not in known and ab[1] not in known])

    share = 0.0
    played = 0
    randrange, sample = rng.randrange, rng.sample
    for _ in range(iters):
        used = set()
        opp_ints = []
        ok = True
        for combos in range_combos:
            hand = None
            for _try in range(20):  # a few tries to avoid colliding with earlier opponents
                a, b = combos[randrange(len(combos))]
                if a not in used and b not in used:
                    hand = (a, b)
                    break
            if hand is None:
                ok = False
                break
            used.add(hand[0])
            used.add(hand[1])
            opp_ints.append((_CARD_INT[hand[0]], _CARD_INT[hand[1]]))
        if not ok:
            continue
        if need:
            remaining = [c for c in deck if c not in used]
            runout = [_CARD_INT[c] for c in sample(remaining, need)]
        else:
            runout = []
        full = board_t + runout
        hero_score = _EVAL.evaluate(full, hero_t)
        played += 1
        share += _pot_share(hero_score, [_EVAL.evaluate(full, list(oi)) for oi in opp_ints])
    return share / played if played else 0.0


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

    share = 0.0
    for _ in range(iters):
        sample = rng.sample(deck, draw)
        opp_hands = [sample[i * 2 : i * 2 + 2] for i in range(n_opponents)]
        full_board = board_cards + sample[n_opponents * 2 :]
        hero_score = _EVAL.evaluate(full_board, hero)
        share += _pot_share(hero_score, [_EVAL.evaluate(full_board, oh) for oh in opp_hands])
    return share / iters
