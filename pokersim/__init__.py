"""pokersim — a deterministic multi-seat poker engine.

Phase 0: the bulletproof core. No AI yet. Everything above this (LLM agents, tools,
memory, web UI, eval) will be built on the guarantees this package provides:
correct rules, correct pots, and per-seat views that never leak hidden information.
"""

from .chat import TableChat
from .coach import Advice, LLMCoach, TemplateCoach, coached_input, follow_coach
from .commentary import LLMCommentator, TemplateCommentator, summarize_hand
from .engine import IllegalActionError, PokerHand
from .evaluation import PlayerResult, format_results, run_match
from .graph import run_hand_graph
from .history import HandHistory, read_hands
from .memory import SeatStats, TableMemory
from .orchestrator import play_hand
from .replay import format_replay
from .session import Session
from .types import Action, ActionType, HandResult, LegalActions, SeatView

__all__ = [
    "PokerHand",
    "IllegalActionError",
    "play_hand",
    "run_hand_graph",
    "TableMemory",
    "SeatStats",
    "TableChat",
    "Session",
    "HandHistory",
    "read_hands",
    "TemplateCommentator",
    "LLMCommentator",
    "summarize_hand",
    "TemplateCoach",
    "LLMCoach",
    "Advice",
    "coached_input",
    "follow_coach",
    "run_match",
    "format_results",
    "PlayerResult",
    "format_replay",
    "Action",
    "ActionType",
    "SeatView",
    "LegalActions",
    "HandResult",
]
