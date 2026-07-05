"""Agents: seats that reason about the game.

`EquitySeat` is a free, no-LLM baseline that plays off the deterministic tools.
`LLMSeat` wraps a language model (Ollama by default, so it runs locally for free).
Both are ordinary Seats, so they slot into the same table as humans and bots.
"""

from .llm import LLMClient, LLMConfig, PROVIDERS
from .llm_agent import LLMSeat
from .policy import EquitySeat
from .prompt import render_view
from .react import ToolCallingSeat

__all__ = ["EquitySeat", "LLMSeat", "ToolCallingSeat", "LLMClient", "LLMConfig",
           "PROVIDERS", "render_view"]
