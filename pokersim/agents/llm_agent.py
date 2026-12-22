"""LLMSeat: a language model playing a legal hand.

The flow per decision:

  1. Compute equity and pot odds with the deterministic tools (the model never does
     this math itself).
  2. Serialize the seat's view plus those tool outputs into a prompt.
  3. Ask the model for a JSON decision, biased toward small open models by keeping the
     schema dead simple.
  4. Parse, then *validate and clamp* the result against the engine's legal actions,
     so the model can never make an illegal move. This is the guardrail.

The model's stated reasoning is kept on `last_reasoning` for the future live panel.
Different models behind different seats is exactly how the model-vs-model tournament
works, and with Ollama every seat can be a different free local model.
"""

from __future__ import annotations

import json
import logging
import random
import re
import time

from ..seats.base import Seat
from ..tools import monte_carlo_equity, range_equity
from ..types import Action, ActionType, SeatView
from .llm import LLMClient, LLMError
from .prompt import render_view
from .ranges import estimate_opponent_ranges

_log = logging.getLogger("pokersim.agents")

_SYSTEM = (
    "You are a disciplined poker player at a No-Limit Texas Hold'em table. "
    "You are given the exact game state and the outputs of trusted math tools "
    "(your equity and the pot odds). Trust those numbers; do not recompute them. "
    "Play sound poker FIRST, then color it with your style: fold weak hands, especially "
    "before the flop and out of position; only continue when your equity beats the pot "
    "odds; do not raise or re-raise without a real hand or a clear reason. Most hands "
    "should be a fold or a call, not a raise. {persona}\n"
    "Respond with ONLY a JSON object of the form:\n"
    '{{"action": "fold" | "check_call" | "raise", "amount": <int, only for raise>, '
    '"reasoning": "<one short sentence>", "table_talk": "<optional short line said '
    'out loud to the table, or empty>"}}\n'
    "Choose only from the legal actions listed. For a raise, amount is the total to "
    "raise TO and must be within the stated band."
)


class LLMSeat(Seat):
    def __init__(
        self,
        name: str,
        client: LLMClient,
        persona: str = "You play solid, balanced poker.",
        iters: int = 1200,
        rng: random.Random | None = None,
        memory=None,
        status_fn=None,
        chat=None,
    ) -> None:
        super().__init__(name)
        self.client = client
        self.persona = persona
        self.iters = iters
        self._rng = rng or random.Random()
        self.memory = memory  # optional shared TableMemory for opponent reads
        # Optional callable(view) -> str for a dynamic self-status line (e.g. tilt).
        self.status_fn = status_fn
        self.chat = chat      # optional shared TableChat: hear and speak table talk
        self.last_reasoning: str = ""
        self.last_table_talk: str = ""
        # Decision-quality counters (a key model-vs-model metric for the eval harness):
        # how often did the model error out or propose an illegal action we had to fix?
        self.n_decisions = 0
        self.n_fallbacks = 0   # no usable reply -> safe default
        self.n_network_failures = 0  # the part of n_fallbacks where the model was never reached
        self.n_illegal = 0     # parsed fine but the chosen action was not legal
        # Observability: one entry per decision (prompt, latency, reasoning, action).
        # This is the built-in trace that feeds debugging and the future reasoning panel.
        self.decision_log: list[dict] = []
        self.last_latency: float = 0.0

    def legality_rate(self) -> float:
        """Fraction of decisions the model made cleanly (no fallback, no illegal fix)."""
        if not self.n_decisions:
            return 1.0
        return 1.0 - (self.n_fallbacks + self.n_illegal) / self.n_decisions

    def avg_latency(self) -> float:
        lats = [d["latency"] for d in self.decision_log]
        return sum(lats) / len(lats) if lats else 0.0

    def _trace(self, view, prompt, action, ok: bool) -> None:
        self.decision_log.append({
            "street": view.street,
            "prompt": prompt,
            "latency": self.last_latency,
            "reasoning": self.last_reasoning,
            "action": str(action),
            "clean": ok,
        })

    def decide(self, view: SeatView) -> Action:
        self.n_decisions += 1
        # Range-aware equity: vs the hands opponents would actually play, not random cards.
        if view.street == "preflop":
            n_opp = max(1, sum(view.active) - 1)
            equity = monte_carlo_equity(view.hole_cards, view.board, n_opp, self.iters, self._rng)
        else:
            ranges = estimate_opponent_ranges(view, self.memory)
            equity = range_equity(view.hole_cards, view.board, ranges,
                                  max(400, self.iters // 2), self._rng)
        reads = (
            self.memory.read_opponents(view.seat_name, view.opponent_names())
            if self.memory else ""
        )
        status = self.status_fn(view) if self.status_fn else ""
        chat_text = self.chat.recent_text() if self.chat is not None else ""
        prompt = render_view(view, equity, reads, status, chat_text)
        system = _SYSTEM.format(persona=self.persona)

        t0 = time.perf_counter()
        try:
            raw = self.client.chat(system, prompt)
            decision = _extract_json(raw)
        except (LLMError, ValueError) as e:  # not reached, or the reply was not a JSON object
            self.last_latency = time.perf_counter() - t0
            self.n_fallbacks += 1
            self.n_network_failures += isinstance(e, LLMError)
            _log.warning("%s fell back to a safe action: %s", self.name, e)
            self.last_reasoning = f"(fell back to a safe action: {e})"
            self.last_table_talk = ""
            action = _safe_default(view)
            self._trace(view, prompt, action, ok=False)
            return action
        self.last_latency = time.perf_counter() - t0

        self.last_reasoning = str(decision.get("reasoning", "")).strip()
        self.last_table_talk = str(decision.get("table_talk", "")).strip()
        if self.chat is not None and self.last_table_talk:
            self.chat.say(self.name, self.last_table_talk)
        action = self._legalize(decision, view)
        self._trace(view, prompt, action, ok=True)
        return action

    def _legalize(self, decision: dict, view: SeatView) -> Action:
        """Coerce the model's choice into a guaranteed-legal action."""
        legal = view.legal
        kind = str(decision.get("action", "")).lower().strip()

        if kind == "fold" and legal.can_fold:
            return Action(ActionType.FOLD)
        if kind == "check_call" and legal.can_check_call:
            return Action(ActionType.CHECK_CALL)
        if kind == "raise" and legal.can_raise:
            try:
                amount = int(decision.get("amount"))
            except (TypeError, ValueError, OverflowError):  # missing, junk, NaN or Infinity
                amount = legal.min_raise_to
            amount = max(legal.min_raise_to, min(legal.max_raise_to, amount))  # clamp
            return Action(ActionType.RAISE, amount)

        # Illegal or missing choice: never crash the table, take a safe action.
        self.n_illegal += 1
        self.last_reasoning += "  [illegal/absent choice -> safe default]"
        return _safe_default(view)


def _safe_default(view: SeatView) -> Action:
    if view.legal.can_check_call and view.legal.to_call == 0:
        return Action(ActionType.CHECK_CALL)  # free check
    return Action(ActionType.FOLD) if view.legal.can_fold else Action(ActionType.CHECK_CALL)


def _extract_json(text: str) -> dict:
    """Parse a JSON object, tolerating models that wrap it in prose or code fences."""
    try:
        return _as_object(json.loads(text))
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON object found in model output: {text!r}")
    return _as_object(json.loads(match.group(0)))


def _as_object(value) -> dict:
    """A reply has to be a JSON object; a bare number, string, list or null is not a move."""
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, got {type(value).__name__}")
    return value
