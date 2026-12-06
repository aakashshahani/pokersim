"""pokersim: a platform for building and evaluating AI agents under hidden information.

The core is a deterministic multi-seat poker engine (correct rules and pots, and
per-seat views that never leak hidden cards); on top of it sit the tools, bots, LLM
agents, opponent memory, commentary, coaching, evaluation and the live table.

`run_hand_graph` and `Session` use LangGraph and are imported on first use, so the
rest of the package (and the in-browser build) loads without it.
"""

from importlib import import_module

from .chat import TableChat
from .coach import Advice, LLMCoach, TemplateCoach, coached_input, follow_coach
from .commentary import LLMCommentator, TemplateCommentator, summarize_hand
from .engine import IllegalActionError, PokerHand
from .evaluation import PlayerResult, format_results, run_match
from .history import HandHistory, read_hands
from .memory import SeatStats, TableMemory
from .orchestrator import play_hand
from .replay import format_replay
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

_LAZY = {"run_hand_graph": ".graph", "Session": ".session"}


def __getattr__(name: str):
    if name in _LAZY:
        value = getattr(import_module(_LAZY[name], __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
