"""The tool-calling (ReAct) agent: it actually calls tools before acting."""

from __future__ import annotations

from pokersim import ActionType
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.agents.react import ToolCallingSeat
from pokersim.engine import PokerHand


class _ScriptedClient(LLMClient):
    """Returns a fixed sequence of replies, one per chat() call."""

    def __init__(self, replies):
        super().__init__(LLMConfig(model="fake"))
        self._replies = list(replies)

    def chat(self, system, user, *, json_mode=True):
        return self._replies.pop(0)


def _view():
    return PokerHand([200, 200, 200]).build_view(0)


def test_agent_calls_tools_then_acts():
    # Ask for equity, then pot odds, then fold. The loop must execute both tools and act.
    seat = ToolCallingSeat("react", _ScriptedClient([
        '{"tool": "equity"}',
        '{"tool": "pot_odds"}',
        '{"action": "fold", "reasoning": "equity below the odds"}',
    ]), iters=50)
    action = seat.decide(_view())
    assert action.type is ActionType.FOLD
    assert seat.n_tool_calls == 2
    assert "tools: equity, pot_odds" in seat.last_reasoning


def test_agent_can_act_immediately_without_tools():
    seat = ToolCallingSeat("react", _ScriptedClient(['{"action": "check_call"}']), iters=50)
    assert seat.decide(_view()).type is ActionType.CHECK_CALL
    assert seat.n_tool_calls == 0


def test_illegal_action_is_clamped_and_budget_is_respected():
    # Keeps asking for tools and never acts -> falls back safely, still legal.
    seat = ToolCallingSeat("react", _ScriptedClient(['{"tool": "reads"}'] * 10),
                           iters=50, max_steps=3)
    action = seat.decide(_view())
    assert action.type in (ActionType.CHECK_CALL, ActionType.FOLD)
    assert seat.legality_rate() < 1.0     # it failed to commit -> counted against it


def test_reads_tool_uses_memory_when_present():
    from pokersim.memory import TableMemory
    mem = TableMemory(names=["react", "seat1", "seat2"])
    seat = ToolCallingSeat("react", _ScriptedClient([
        '{"tool": "reads"}', '{"action": "fold"}']), iters=50, memory=mem)
    seat.decide(_view())
    assert seat.n_tool_calls == 1


import pytest  # noqa: E402

from pokersim.agents.llm_agent import LLMSeat  # noqa: E402


@pytest.mark.parametrize("reply", ["5", "null", '"hi"', "[1]", "true"])
@pytest.mark.parametrize("make", [
    lambda c: ToolCallingSeat("react", c, iters=50),
    lambda c: LLMSeat("plain", c, iters=50),
])
def test_a_reply_that_is_not_an_object_falls_back_instead_of_crashing(make, reply):
    view = _view()
    seat = make(_ScriptedClient([reply]))
    action = seat.decide(view)
    assert action.type in (ActionType.FOLD, ActionType.CHECK_CALL)   # the safe default
    assert seat.n_fallbacks == 1


@pytest.mark.parametrize("reply", ['{"action": "raise", "amount": Infinity}',
                                   '{"action": "raise", "amount": 1e999}',
                                   '{"action": "raise", "amount": NaN}'])
@pytest.mark.parametrize("make", [
    lambda c: ToolCallingSeat("react", c, iters=50),
    lambda c: LLMSeat("plain", c, iters=50),
])
def test_a_non_finite_raise_amount_becomes_the_minimum_raise(make, reply):
    view = _view()
    action = make(_ScriptedClient([reply])).decide(view)
    assert action.type is ActionType.RAISE and action.amount == view.legal.min_raise_to
