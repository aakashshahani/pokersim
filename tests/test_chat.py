"""Table-talk channel: banter emission, hearing, and the persona set."""

from __future__ import annotations

from pokersim import ActionType, TableChat
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.agents.llm_agent import LLMSeat
from pokersim.engine import PokerHand
from pokersim.personas import PERSONAS, get


class _FakeClient(LLMClient):
    def __init__(self, reply):
        super().__init__(LLMConfig(model="fake"))
        self._reply = reply
        self.last_prompt = ""

    def chat(self, system, user, *, json_mode=True):
        self.last_prompt = user
        return self._reply


def _view():
    return PokerHand([200, 200, 200]).build_view(0)


def test_chat_collects_and_returns_recent():
    c = TableChat()
    c.say("A", "nice hand")
    c.say("B", "")           # empty is ignored
    c.say("C", "your move")
    assert len(c) == 2
    assert c.recent(1) == [("C", "your move")]
    assert "A:" in c.recent_text()


def test_llm_seat_emits_table_talk_into_channel():
    chat = TableChat()
    reply = '{"action":"check_call","reasoning":"ok","table_talk":"you scared?"}'
    seat = LLMSeat("Needler", _FakeClient(reply), iters=30, chat=chat)
    seat.decide(_view())
    assert seat.last_table_talk == "you scared?"
    assert ("Needler", "you scared?") in chat.lines


def test_llm_seat_hears_recent_talk_in_prompt():
    chat = TableChat()
    chat.say("Villain", "I always bluff the river")
    client = _FakeClient('{"action":"fold","reasoning":"nope","table_talk":""}')
    seat = LLMSeat("Hero", client, iters=30, chat=chat)
    seat.decide(_view())
    assert "I always bluff the river" in client.last_prompt


def test_new_impressive_personas_present():
    for key in ("trickster", "chameleon", "detective", "needler"):
        assert get(key).prompt
    assert {"trickster", "chameleon", "detective", "needler"} <= set(PERSONAS)
