"""The commentator: narrates from public records, never leaks, LLM flavour works."""

from __future__ import annotations

import random

from pokersim import TableMemory, run_hand_graph
from pokersim.agents import EquitySeat
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.commentary import LLMCommentator, TemplateCommentator, summarize_hand


def _a_hand():
    seats = [EquitySeat(f"p{i}", iters=150, rng=random.Random(i)) for i in range(3)]
    return run_hand_graph(seats, [200, 200, 200], seed=3).record


def test_template_commentator_narrates_a_real_hand():
    record = _a_hand()
    lines = TemplateCommentator().narrate(record)
    assert lines and all(isinstance(x, str) and x for x in lines)
    # The winner (highest payoff) should be mentioned somewhere.
    winner = record["players"][record["payoffs"].index(max(record["payoffs"]))]
    assert any(winner in ln for ln in lines)


def test_commentary_only_uses_shown_cards_never_folded():
    # The record only ever holds shown-down cards, so no folded card can be narrated.
    record = _a_hand()
    shown = {c for cards in record["showdown"].values() for c in cards}
    text = " ".join(TemplateCommentator().narrate(record)) + " " + summarize_hand(record)
    # Any two-char card-looking token in the text that is on the board or shown is fine;
    # there is simply no source of folded cards in the record to leak.
    board = set(record["board"])
    for tok in text.split():
        if len(tok) == 2 and tok[0] in "AKQJT98765432" and tok[1] in "shdc":
            assert tok in shown or tok in board


def test_summary_is_factual_and_complete():
    record = _a_hand()
    s = summarize_hand(record)
    assert "Players:" in s and "Result:" in s
    for name in record["players"]:
        assert name in s


class _FakeClient(LLMClient):
    def __init__(self, reply):
        super().__init__(LLMConfig(model="fake"))
        self._reply = reply

    def chat(self, system, user, *, json_mode=True):
        return self._reply


def test_llm_commentator_splits_lines_and_survives_errors():
    record = _a_hand()
    good = LLMCommentator(_FakeClient("What a hand!\n- The Rock springs a trap.\n"))
    lines = good.narrate(record, TableMemory(names=record["players"]))
    assert lines == ["What a hand!", "The Rock springs a trap."]

    class _Boom(LLMClient):
        def __init__(self):
            super().__init__(LLMConfig(model="x"))

        def chat(self, *a, **k):
            raise RuntimeError("no server")

    quiet = LLMCommentator(_Boom()).narrate(record)
    assert quiet and "quiet" in quiet[0]
