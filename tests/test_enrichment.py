"""Pre-Phase-5 trio: bluff detection, hand replay, and LLM decision logging."""

from __future__ import annotations

import random

from pokersim import TableMemory, format_replay, run_hand_graph
from pokersim.agents import EquitySeat
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.agents.llm_agent import LLMSeat
from pokersim.engine import PokerHand


# --- bluff detection ---------------------------------------------------------

def test_bluff_detection_flags_air_shown_after_firing():
    mem = TableMemory(names=["Hero", "Villain"])
    record = {
        "players": ["Hero", "Villain"],
        "board": ["2c", "7d", "9h", "Js", "Kd"],
        "actions": [
            {"seat": 1, "name": "Villain", "street": "river",
             "action": {"type": "raise", "amount": 40}},
            {"seat": 0, "name": "Hero", "street": "river",
             "action": {"type": "check_call", "amount": None}},
        ],
        "showdown": {"Villain": ["3c", "4d"], "Hero": ["Ah", "Kh"]},  # Villain fired with air
        "payoffs": [40, -40],
    }
    mem.observe_showdown(record)
    assert mem.stats["Villain"].bluffs_shown == 1
    assert mem.stats["Hero"].bluffs_shown == 0  # Hero did not fire, is not judged

    # And the read surfaces the tell once there is enough data.
    mem.stats["Villain"].decisions = 10
    assert "caught bluffing 1x" in mem.read("Villain")


def test_bluff_detection_ignores_value_bets():
    mem = TableMemory(names=["A", "B"])
    record = {
        "players": ["A", "B"],
        "board": ["Kc", "Kd", "9h", "2s", "3d"],
        "actions": [{"seat": 0, "name": "A", "street": "river",
                     "action": {"type": "raise", "amount": 20}}],
        "showdown": {"A": ["Kh", "Qc"]},  # trip kings: a value bet, not a bluff
        "payoffs": [20, -20],
    }
    mem.observe_showdown(record)
    assert mem.stats["A"].bluffs_shown == 0
    assert mem.stats["A"].showdowns == 1


# --- replay ------------------------------------------------------------------

def test_replay_renders_a_saved_hand():
    seats = [EquitySeat(f"p{i}", iters=150, rng=random.Random(i)) for i in range(3)]
    record = run_hand_graph(seats, [200, 200, 200], seed=3).record
    lines = format_replay(record)
    text = "\n".join(lines)
    assert "Hand #" in text and "Result:" in text
    assert any("--" in ln for ln in lines)  # street headers present
    # Only shown cards appear; the replay works off the public record.
    shown = {c for cs in record["showdown"].values() for c in cs}
    board = set(record["board"])
    for tok in text.split():
        if len(tok) == 2 and tok[0] in "AKQJT98765432" and tok[1] in "shdc":
            assert tok in shown or tok in board


# --- LLM decision logging ----------------------------------------------------

class _FakeClient(LLMClient):
    def __init__(self, reply):
        super().__init__(LLMConfig(model="fake"))
        self._reply = reply

    def chat(self, system, user, *, json_mode=True):
        return self._reply


def test_llm_seat_logs_prompt_latency_and_reasoning():
    seat = LLMSeat("m", _FakeClient('{"action":"check_call","reasoning":"pot control"}'), iters=30)
    view = PokerHand([200, 200, 200]).build_view(0)
    seat.decide(view)
    seat.decide(view)
    assert len(seat.decision_log) == 2
    entry = seat.decision_log[0]
    assert entry["latency"] >= 0.0
    assert entry["reasoning"] == "pot control"
    assert "hole cards" in entry["prompt"].lower()
    assert seat.avg_latency() >= 0.0
