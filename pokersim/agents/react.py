"""A tool-calling (ReAct) poker agent.

The plain LLMSeat is handed the equity and pot odds in its prompt. This agent is *not*:
it is given the state and a set of TOOLS, and it must decide for itself which to call and
in what order before committing to an action, an observe -> think -> call a tool -> observe
-> ... -> act loop. That is the difference between "a prompt with numbers filled in" and an
actual agent.

Tools it can call:
  * equity     - its win probability (range-aware once there is a board),
  * pot_odds   - the equity it needs to call profitably,
  * reads      - what its opponents have been doing.

The tools are asked for in JSON described in the prompt, not through a provider's native
function-calling API, so the same agent runs on any chat model, including small local ones.

Every proposed action is still validated and clamped to a legal move, and the number of
tool calls per decision is tracked (a nice observability signal).
"""

from __future__ import annotations

import json
import random
import re

from ..seats.base import Seat
from ..tools import call_price, monte_carlo_equity, range_equity
from ..types import Action, ActionType, SeatView
from .llm import LLMClient, LLMError
from .prompt import render_view
from .ranges import estimate_opponent_ranges

_SYSTEM = (
    "You are a disciplined No-Limit Texas Hold'em agent that thinks step by step using "
    "tools. {persona}\n"
    "You do NOT know your equity or the pot odds until you ask for them. Work it out by "
    "calling tools, then act. Respond with ONLY one JSON object per turn:\n"
    '  to use a tool:  {{"tool": {tools}}}\n'
    '  to act:         {{"action": "fold" | "check_call" | "raise", "amount": <int for raise>, '
    '"reasoning": "<one sentence>"}}\n'
    "Typically: check your equity, compare it to the pot odds{then_reads}, then "
    "act. Only continue when the math supports it. Choose only from the legal actions."
)

_TOOLS = {"equity": "your win probability", "pot_odds": "equity needed to call",
          "reads": "opponent tendencies"}


_ACT_NOW = ("You have no tool calls left. Decide now from the results above. Reply with "
            '{{"action": ..., "reasoning": "<one sentence>"}} where action is one of: {legal}.')


def _legal_words(view: SeatView) -> str:
    legal = view.legal
    words = ["fold"] * legal.can_fold + ["check_call"] * legal.can_check_call
    if legal.can_raise:
        words.append(f'raise (with "amount" from {legal.min_raise_to} to {legal.max_raise_to})')
    return ", ".join(words)


class ToolCallingSeat(Seat):
    def __init__(self, name, client: LLMClient, persona: str = "", iters: int = 800,
                 rng: random.Random | None = None, memory=None, max_steps: int = 4) -> None:
        super().__init__(name)
        self.client = client
        self.persona = persona
        self.iters = iters
        self._rng = rng or random.Random()
        self.memory = memory
        self.max_steps = max_steps
        self.last_reasoning = ""
        self.last_table_talk = ""
        self.n_decisions = self.n_fallbacks = self.n_illegal = self.n_tool_calls = 0
        self.n_network_failures = 0  # the part of n_fallbacks where the model was never reached
        self.decision_log: list[dict] = []

    def legality_rate(self) -> float:
        if not self.n_decisions:
            return 1.0
        return 1.0 - (self.n_fallbacks + self.n_illegal) / self.n_decisions

    def decide(self, view: SeatView) -> Action:
        self.n_decisions += 1
        # without a memory there is nothing to read, so that tool is not offered
        tools = {k: v for k, v in _TOOLS.items() if k != "reads" or self.memory is not None}
        system = _SYSTEM.format(persona=self.persona, tools=" | ".join(f'"{k}"' for k in tools),
                                then_reads=", glance at the reads" if "reads" in tools else "")
        transcript = (render_view(view) + "\nTools available: "
                      + ", ".join(f"{k} ({v})" for k, v in tools.items())
                      + ". Ask for what you need, then act.\nWhat is your next step?")
        used: list[str] = []

        for step in range(self.max_steps):
            if step and step == self.max_steps - 1:
                # Small models keep asking for tools until the steps run out, which would
                # fold the hand. The last step is for the decision only.
                transcript += "\n" + _ACT_NOW.format(legal=_legal_words(view))
            try:
                reply = self.client.chat(system, transcript)
            except LLMError as e:   # already retried by the client
                self.n_fallbacks += 1
                self.n_network_failures += 1
                self.last_reasoning = f"(fell back: {e})"
                return _safe_default(view)
            try:
                msg = _extract_json(reply)
            except ValueError:
                # The model answered, just not in JSON: say so and let it try again
                # within the same step budget.
                transcript += "\n[your last reply was not one JSON object]\nNext step?"
                continue

            if "tool" in msg and "action" not in msg:
                tool = str(msg["tool"]).lower().strip()
                result = ("you already have this result above; use another tool or act"
                          if tool in used else self._run_tool(tool, view))
                self.n_tool_calls += 1
                used.append(tool)
                transcript += f'\n[you called "{tool}"] result: {result}\nNext step?'
                continue

            if "action" in msg:
                self.last_reasoning = f"{str(msg.get('reasoning', '')).strip()} [tools: {', '.join(used) or 'none'}]"
                self.last_table_talk = str(msg.get("table_talk", "")).strip()
                self.decision_log.append({"tools": list(used), "reasoning": self.last_reasoning})
                return self._legalize(msg, view)
            transcript += '\n[your last reply had neither "tool" nor "action"]\nNext step?'

        # Ran out of steps without committing.
        self.n_illegal += 1
        self.last_reasoning = f"(no action within tool budget; tools tried: {', '.join(used)})"
        return _safe_default(view)

    def _run_tool(self, tool: str, view: SeatView) -> str:
        if tool == "equity":
            if view.board:
                ranges = estimate_opponent_ranges(view, self.memory)
                eq = range_equity(view.hole_cards, view.board, ranges, 500, self._rng)
            else:
                n_opp = max(1, sum(view.active) - 1)
                eq = monte_carlo_equity(view.hole_cards, view.board, n_opp, self.iters, self._rng)
            return f"your win probability is about {eq:.0%}"
        if tool == "pot_odds":
            if view.legal.to_call <= 0:
                return "there is nothing to call; checking is free"
            return f"you need at least {call_price(view):.0%} equity to call profitably"
        if tool == "reads":
            if self.memory is not None:
                return self.memory.read_opponents(view.seat_name, view.opponent_names()) or "no reads yet"
            return "no opponent data available"
        return f"unknown tool '{tool}' (valid: equity, pot_odds, reads)"

    def _legalize(self, decision: dict, view: SeatView) -> Action:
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
            return Action(ActionType.RAISE, max(legal.min_raise_to, min(legal.max_raise_to, amount)))
        self.n_illegal += 1
        return _safe_default(view)


def _safe_default(view: SeatView) -> Action:
    if view.legal.can_check_call and view.legal.to_call == 0:
        return Action(ActionType.CHECK_CALL)
    return Action(ActionType.FOLD) if view.legal.can_fold else Action(ActionType.CHECK_CALL)


def _extract_json(text: str) -> dict:
    try:
        return _as_object(json.loads(text))
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"no JSON in model output: {text!r}")
    return _as_object(json.loads(match.group(0)))


def _as_object(value) -> dict:
    """A reply has to be a JSON object; a bare number, string, list or null is not a move."""
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object, got {type(value).__name__}")
    return value
