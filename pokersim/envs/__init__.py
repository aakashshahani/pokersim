"""Environments beyond poker.

The whole point of the project is that the agent + evaluation machinery is general:
players act under hidden information, results are measurable, and the same tools (Elo,
per-round profit, seeded reproducible runs) score them. Poker is the first environment;
`auction` is a second, deliberately different one that reuses the same ideas to show the
platform generalizes past cards.
"""

from .auction import AdaptiveBidder, Bidder, EquilibriumBidder, LinearBidder, resolve, run_auction

__all__ = ["Bidder", "LinearBidder", "EquilibriumBidder", "AdaptiveBidder",
           "resolve", "run_auction"]
