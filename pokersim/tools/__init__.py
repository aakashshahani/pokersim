"""Deterministic tools the agents call instead of doing math in their heads.

This is the "computation" half of the reasoning/computation split. Everything here
is pure Python, exact (up to Monte Carlo sampling), free to run, and independently
testable. An LLM agent's job is to decide *whether* to trust these numbers and what
to do with them, never to compute them itself.
"""

from .equity import exact_equities, monte_carlo_equity, range_equity
from .pot_odds import call_price, pot_odds, required_equity

__all__ = ["monte_carlo_equity", "exact_equities", "range_equity",
           "pot_odds", "required_equity", "call_price"]
