"""pokersim — a deterministic multi-seat poker engine.

Phase 0: the bulletproof core. No AI yet. Everything above this (LLM agents, tools,
memory, web UI, eval) will be built on the guarantees this package provides:
correct rules, correct pots, and per-seat views that never leak hidden information.
"""

from .engine import IllegalActionError, PokerHand
from .orchestrator import play_hand
from .types import Action, ActionType, HandResult, LegalActions, SeatView

__all__ = [
    "PokerHand",
    "IllegalActionError",
    "play_hand",
    "Action",
    "ActionType",
    "SeatView",
    "LegalActions",
    "HandResult",
]
