"""Agent behavior: the free EquitySeat, the prompt serializer, and the LLM guardrail.

None of these tests touch a network or a model. The LLM seat is exercised with a fake
client that returns canned JSON, so the important part (validating and clamping the
model's output into a legal action) is tested for free.
"""

from __future__ import annotations

import random

from pokersim import ActionType
from pokersim.agents import EquitySeat, render_view
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.agents.llm_agent import LLMSeat
from pokersim.engine import PokerHand
from pokersim.orchestrator import play_hand


# --- EquitySeat (free baseline) ---------------------------------------------

def test_equity_seat_plays_legal_full_hands():
    for game in range(30):
        seats = [EquitySeat(f"eq{i}", aggression=0.5, iters=300,
                            rng=random.Random(game * 10 + i)) for i in range(3)]
        result = play_hand(seats, [200, 200, 200], seed=game)
        assert sum(result.payoffs) == 0
        assert sum(result.final_stacks) == 600


def test_prompt_hides_opponent_cards_and_shows_tools():
    hand = PokerHand([200, 200, 200])
    view = hand.build_view(hand.actor)
    text = render_view(view, equity=0.42)
    assert " ".join(view.hole_cards) in text
    assert "equity" in text.lower()
    # No opponent's cards can appear (the view never had them).
    for other in range(3):
        if other == view.seat_index:
            continue
        for card in (str(c.rank.value) + str(c.suit.value)
                     for c in hand.state.hole_cards[other]):
            assert card not in text


# --- LLM seat guardrail (fake client, no network) ---------------------------

class _FakeClient(LLMClient):
    def __init__(self, reply: str):
        super().__init__(LLMConfig(model="fake"))
        self._reply = reply

    def chat(self, system, user, *, json_mode=True):
        return self._reply


def _view():
    return PokerHand([200, 200, 200]).build_view(0)


def test_llm_fold_is_respected():
    seat = LLMSeat("m", _FakeClient('{"action":"fold","reasoning":"weak"}'), iters=50)
    assert seat.decide(_view()).type is ActionType.FOLD


def test_llm_oversized_raise_is_clamped_not_illegal():
    view = _view()
    seat = LLMSeat("m", _FakeClient('{"action":"raise","amount":999999,"reasoning":"jam"}'), iters=50)
    action = seat.decide(view)
    assert action.type is ActionType.RAISE
    assert action.amount <= view.legal.max_raise_to  # clamped into the legal band


def test_llm_garbage_output_falls_back_safely():
    seat = LLMSeat("m", _FakeClient("i refuse to answer in json"), iters=50)
    action = seat.decide(_view())
    assert action.type in (ActionType.CHECK_CALL, ActionType.FOLD)


def test_llm_reasoning_is_captured_for_the_panel():
    seat = LLMSeat("m", _FakeClient('{"action":"check_call","reasoning":"pot control"}'), iters=50)
    seat.decide(_view())
    assert "pot control" in seat.last_reasoning


def test_llm_client_retries_timeouts_and_honors_retry_after(monkeypatch):
    import io
    import json as _json
    import urllib.error

    from pokersim.agents import llm

    sleeps, calls = [], []

    class _Resp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

    def fake_urlopen(req, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise TimeoutError("read timed out")
        if len(calls) == 2:
            raise urllib.error.HTTPError(req.full_url, 429, "slow down",
                                         {"Retry-After": "7"}, io.BytesIO(b""))
        return _Resp(_json.dumps({"choices": [{"message": {"content": None}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(llm.time, "sleep", sleeps.append)
    out = llm.LLMClient(llm.LLMConfig(model="m")).chat("s", "u")
    assert out == "" and len(calls) == 3 and sleeps == [2.0, 7.0]
