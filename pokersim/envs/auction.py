"""A sealed-bid auction environment.

Same shape as the poker table: several agents act under hidden information (here, each
knows only its own private value for the item), the outcome is adversarial and zero-ish
sum, and every result is measurable. An agent is again just "something that turns what it
can see into an action", here, a private value into a bid.

Two mechanisms, with known game-theoretic answers that a correct evaluation must recover:

  * second-price (Vickrey): bidding your true value is a DOMINANT strategy. Over- or
    under-bidding can only hurt you. So the truthful bidder should win the money race.
  * first-price: you should shade your bid BELOW your value; the symmetric equilibrium
    for values uniform on [0, V] with n bidders is to bid value * (n-1)/n. A truthful
    bidder wins auctions but pays its whole value, netting ~0.

If the platform's evaluation recovers those, it is measuring strategy correctly in a
completely different game from poker, which is the point.
"""

from __future__ import annotations

import random


class Bidder:
    """An auction agent. Given its private value and the number of rivals, it bids."""

    def __init__(self, name: str) -> None:
        self.name = name

    def bid(self, value: float, n_rivals: int) -> float:  # pragma: no cover - abstract
        raise NotImplementedError


class LinearBidder(Bidder):
    """Bids a fixed fraction of its value. shade=1.0 is truthful; <1 shades down.

    With shade set to n/(n+1) it plays the first-price equilibrium for n_rivals rivals.
    """

    def __init__(self, name: str, shade: float) -> None:
        super().__init__(name)
        self.shade = shade

    def bid(self, value: float, n_rivals: int) -> float:
        return value * self.shade


class EquilibriumBidder(Bidder):
    """Plays the first-price symmetric equilibrium: bid value * n_rivals/(n_rivals+1)."""

    def bid(self, value: float, n_rivals: int) -> float:
        return value * (n_rivals / (n_rivals + 1))


class AdaptiveBidder(Bidder):
    """A learning bidder: it has no idea what shade is best and discovers it by hill-
    climbing on its own profit. Every `window` rounds it compares its recent average
    payoff to its best-so-far; if the last move helped it keeps going that way, if it hurt
    it reverses. Given a first-price auction it drifts down from truthful toward a shading
    strategy on its own, no theory hard-coded, just feedback.
    """

    def __init__(self, name: str, shade: float = 0.98, step: float = 0.04,
                 window: int = 300) -> None:
        super().__init__(name)
        self.shade = shade
        self.step = step
        self.window = window
        self._n = 0
        self._sum = 0.0
        self._best: float | None = None
        self._dir = -1   # start by trying to shade down

    def bid(self, value: float, n_rivals: int) -> float:
        return value * self.shade

    def observe(self, payoff: float) -> None:
        """Feedback after a round; run_auction calls this automatically."""
        self._n += 1
        self._sum += payoff
        if self._n >= self.window:
            avg = self._sum / self._n
            if self._best is None or avg >= self._best - 1e-9:
                self._best = max(self._best or avg, avg)   # last move helped: keep going
            else:
                self._dir *= -1                            # it hurt: turn around
            self.shade = min(0.99, max(0.2, self.shade + self._dir * self.step))
            self._n = 0
            self._sum = 0.0


def resolve(values: list[float], bids: list[float], mechanism: str) -> list[float]:
    """Payoff per bidder for one round. Winner (highest bid) gets value - price; the
    price is its own bid (first-price) or the second-highest bid (second-price)."""
    n = len(bids)
    winner = max(range(n), key=lambda i: bids[i])          # ties: lowest index wins
    ordered = sorted(bids, reverse=True)
    price = bids[winner] if mechanism == "first" else ordered[1]
    payoff = [0.0] * n
    payoff[winner] = values[winner] - price
    return payoff


def run_auction(
    bidders: list[Bidder],
    rounds: int,
    *,
    mechanism: str = "second",
    value_max: float = 100.0,
    seed: int = 0,
) -> dict[str, float]:
    """Run many independent auctions and return each bidder's total profit.

    Seeded and reproducible, like the poker runners.
    """
    if mechanism not in ("first", "second"):
        raise ValueError("mechanism must be 'first' or 'second'")
    rng = random.Random(seed)
    n = len(bidders)
    profit = {b.name: 0.0 for b in bidders}
    for _ in range(rounds):
        values = [rng.uniform(0, value_max) for _ in bidders]
        bids = [b.bid(values[i], n - 1) for i, b in enumerate(bidders)]
        payoffs = resolve(values, bids, mechanism)
        for i, pay in enumerate(payoffs):
            profit[bidders[i].name] += pay
            if hasattr(bidders[i], "observe"):   # let learning bidders adapt
                bidders[i].observe(pay)
    return profit
