"""The coach: real-time advice for a human player, plus a post-hand review.

When it is your turn, the coach calls the same deterministic tools the bots use
(Monte Carlo equity and pot odds), then tells you the profitable play and *why*, in
plain language. After the hand it reviews your decisions against what it would have
recommended and flags the spots you deviated.

This is the honest, precise half of coaching: the math is exact, so the recommendation
is trustworthy. It only ever sees your own view (your cards plus the board), so it
cannot cheat, and it works whether your opponents are bots or other humans.

TemplateCoach is free and deterministic. LLMCoach wraps the advice in natural language.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .tools import monte_carlo_equity, required_equity
from .types import Action, ActionType, SeatView

# Thresholds for turning equity into a recommendation, mirroring EquitySeat.
_VALUE_BAR = 0.68   # raise for value at or above this
_BET_BAR = 0.58     # bet a checked pot at or above this


@dataclass
class Advice:
    equity: float
    required_equity: float          # 0 when there is nothing to call
    recommended: Action
    rationale: str

    def headline(self) -> str:
        return f"Coach: {self.rationale}"


class TemplateCoach:
    """Free, deterministic advice straight from the equity and pot-odds tools."""

    name = "coach"

    def __init__(self, iters: int = 1500, rng: random.Random | None = None) -> None:
        self.iters = iters
        self._rng = rng or random.Random()

    def advise(self, view: SeatView) -> Advice:
        legal = view.legal
        n_opp = max(1, sum(view.active) - 1)
        equity = monte_carlo_equity(view.hole_cards, view.board, n_opp, self.iters, self._rng)

        if legal.to_call > 0:
            req = required_equity(legal.to_call, view.pot)
            if equity >= req:
                if equity >= _VALUE_BAR and legal.can_raise:
                    rec = Action(ActionType.RAISE, legal.min_raise_to)
                    why = (f"You have {equity:.0%} equity and only need {req:.0%} to call. "
                           f"That is a clear value spot, so raise for value.")
                else:
                    rec = Action(ActionType.CHECK_CALL)
                    why = (f"You have {equity:.0%} equity and need {req:.0%} to call. "
                           f"Calling is profitable in the long run.")
            else:
                rec = Action(ActionType.FOLD)
                why = (f"You have {equity:.0%} equity but need {req:.0%} to call. "
                       f"Calling loses money over time, so fold.")
        else:
            req = 0.0
            if equity >= _BET_BAR and legal.can_raise:
                rec = Action(ActionType.RAISE, legal.min_raise_to)
                why = (f"You have {equity:.0%} equity with no bet to face. "
                       f"Bet for value and build the pot.")
            else:
                rec = Action(ActionType.CHECK_CALL)
                why = (f"You have {equity:.0%} equity. It is free to check, and you are "
                       f"not strong enough to bet, so take the free card.")
        return Advice(equity, req, rec, why)

    def review(self, decisions: list[tuple[Advice, Action]]) -> list[str]:
        """Compare each of the hero's actions to the advice and flag deviations."""
        notes: list[str] = []
        for i, (advice, taken) in enumerate(decisions, start=1):
            if taken.type is advice.recommended.type:
                notes.append(f"Decision {i}: good, {taken.type.value} matched the read.")
            else:
                notes.append(
                    f"Decision {i}: you chose {taken.type.value}, but the profitable play "
                    f"was {advice.recommended.type.value} ({advice.rationale})"
                )
        if not notes:
            notes.append("No decisions to review this hand.")
        return notes


def coached_input(coach, decisions: list, ask) -> "callable":
    """Build a HumanSeat input_fn that coaches before each decision and logs it.

    `ask(view, advice) -> Action` supplies the actual choice: read from stdin for a real
    human, or `follow_coach` to have the "human" take the recommended play (great for a
    non-interactive demo or a test). Every (advice, action) pair is appended to
    `decisions` so the hand can be reviewed afterward.
    """
    def input_fn(view: SeatView) -> Action:
        advice = coach.advise(view)
        action = ask(view, advice)
        decisions.append((advice, action))
        return action
    return input_fn


def follow_coach(view: SeatView, advice: "Advice") -> Action:
    """An `ask` that simply takes the coach's recommended action."""
    return advice.recommended


_SYSTEM = (
    "You are a friendly, sharp poker coach. You are given the exact game state and the "
    "output of trusted math tools (the player's equity, the pot odds, and the "
    "recommended play). Explain in 1 to 2 short sentences what the player should do and "
    "why, in encouraging plain language. Trust the tool numbers; do not recompute them."
)


class LLMCoach:
    """Wraps the deterministic advice in natural-language coaching from a model."""

    name = "coach"

    def __init__(self, client, base: TemplateCoach | None = None) -> None:
        self.client = client
        self.base = base or TemplateCoach()

    def advise(self, view: SeatView) -> Advice:
        advice = self.base.advise(view)  # exact math first
        legal = view.legal
        brief = (
            f"Your cards: {' '.join(view.hole_cards)}  Board: {' '.join(view.board) or 'none'}\n"
            f"Pot: {view.pot}  To call: {legal.to_call}\n"
            f"Equity: {advice.equity:.0%}  Needed to call: {advice.required_equity:.0%}\n"
            f"Recommended: {advice.recommended.type.value}"
        )
        try:
            text = self.client.chat(_SYSTEM, brief, json_mode=False).strip()
        except Exception:
            return advice  # fall back to the exact-math rationale
        return Advice(advice.equity, advice.required_equity, advice.recommended, text)

    def review(self, decisions):
        return self.base.review(decisions)
