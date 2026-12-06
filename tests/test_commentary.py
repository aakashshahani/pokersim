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


def test_a_contested_showdown_is_not_called_a_fold():
    """pokerkit mucks hands that can't win, so a three-way showdown can record only
    the winner's cards. The commentary must still call it a showdown."""
    from pokersim.seats import ScriptedSeat
    from pokersim.stream import _winning_hand, play_hand_streaming

    for seed in range(5):
        seats = [ScriptedSeat(f"p{i}", []) for i in range(3)]  # all check/call to the river
        record = play_hand_streaming(seats, [200, 200, 200], (1, 2), lambda e: None, seed=seed).record
        assert sorted(record["at_showdown"]) == ["p0", "p1", "p2"]
        last = TemplateCommentator().narrate(record)[-1]
        assert "showdown" in last and "folds" not in last
        assert _winning_hand(record)  # the winning hand gets a name


def test_an_uncontested_pot_is_still_a_fold():
    from pokersim.seats.base import Seat
    from pokersim.stream import play_hand_streaming
    from pokersim.types import Action, ActionType

    class Folder(Seat):
        def decide(self, view):
            return Action(ActionType.FOLD) if view.legal.can_fold else Action(ActionType.CHECK_CALL)

    class Raiser(Seat):
        def decide(self, view):
            legal = view.legal
            return Action(ActionType.RAISE, legal.min_raise_to) if legal.can_raise else Action(ActionType.CHECK_CALL)

    seats = [Folder("a"), Folder("b"), Raiser("c")]
    record = play_hand_streaming(seats, [200, 200, 200], (1, 2), lambda e: None, seed=1).record
    assert record["at_showdown"] == []
    assert "folds" in TemplateCommentator().narrate(record)[-1]
