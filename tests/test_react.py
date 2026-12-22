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
    # A raise far over (or under) the limits is brought back inside them.
    legal = _view().legal
    for amount, expected in [(10**9, legal.max_raise_to), (-5, legal.min_raise_to)]:
        raiser = ToolCallingSeat("react", _ScriptedClient(
            [f'{{"action": "raise", "amount": {amount}}}']), iters=50)
        action = raiser.decide(_view())
        assert (action.type, action.amount) == (ActionType.RAISE, expected)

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
    seat = make(_ScriptedClient([reply] * 4))   # the tool-calling seat asks again, up to 4 steps
    action = seat.decide(view)
    assert action.type in (ActionType.FOLD, ActionType.CHECK_CALL)   # the safe default
    assert seat.legality_rate() == 0 and seat.n_network_failures == 0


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


@pytest.mark.parametrize("bad", ["I think I should fold.", "[1]", '{"thought": "hmm"}'])
def test_a_bad_reply_can_be_corrected_on_the_next_step(bad):
    seat = ToolCallingSeat("react", _ScriptedClient([bad, '{"action": "check_call"}']), iters=50)
    assert seat.decide(_view()).type is ActionType.CHECK_CALL
    assert seat.legality_rate() == 1.0


class _BrokenClient(LLMClient):
    def __init__(self, error):
        super().__init__(LLMConfig(model="fake"))
        self._error = error

    def chat(self, system, user, *, json_mode=True):
        raise self._error


_SEATS = [lambda c: ToolCallingSeat("react", c, iters=50), lambda c: LLMSeat("plain", c, iters=50)]


@pytest.mark.parametrize("make", _SEATS)
def test_an_unreachable_model_is_counted_apart_from_a_bad_reply(make):
    from pokersim.agents.llm import LLMError
    seat = make(_BrokenClient(LLMError("HTTP 429")))
    assert seat.decide(_view()).type in (ActionType.FOLD, ActionType.CHECK_CALL)
    assert (seat.n_fallbacks, seat.n_network_failures) == (1, 1)


@pytest.mark.parametrize("make", _SEATS)
def test_a_bug_is_not_hidden_as_a_fold(make):
    with pytest.raises(AttributeError):
        make(_BrokenClient(AttributeError("bug"))).decide(_view())


@pytest.mark.parametrize("body", [b"<html>busy</html>", b'{"choices": [{"message": {"content": [1]}}]}'])
def test_a_broken_provider_response_is_an_llm_error(monkeypatch, body):
    import io

    from pokersim.agents.llm import LLMError
    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: io.BytesIO(body))
    with pytest.raises(LLMError):
        LLMClient(LLMConfig(model="fake")).chat("s", "u")


class _KeepsAsking:
    """A small model that asks for the same tool until it is told to decide."""

    def __init__(self):
        self.calls = []

    def chat(self, system, user, *, json_mode=True):
        self.calls.append((system, user))
        return '{"action": "check_call"}' if "no tool calls left" in user else '{"tool": "equity"}'


def test_the_last_step_asks_for_a_decision_instead_of_folding():
    model = _KeepsAsking()
    seat = ToolCallingSeat("A", model, iters=50)
    action = seat.decide(_view())
    assert action.type.value == "check_call"
    assert (seat.n_illegal, seat.n_tool_calls, len(model.calls)) == (0, 3, 4)
    assert "you already have this result" in model.calls[-1][1]
    assert model.calls[-1][1].count("your win probability is about") == 1


def test_reads_are_only_offered_when_there_is_a_memory():
    model = _KeepsAsking()
    ToolCallingSeat("A", model, iters=50).decide(_view())
    assert "reads" not in model.calls[0][0] + model.calls[0][1]
