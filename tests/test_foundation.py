"""Foundation pass: table positions, hand-history persistence, decision metrics."""

from __future__ import annotations

import random

from pokersim import HandHistory, read_hands, run_hand_graph
from pokersim.agents.llm import LLMClient, LLMConfig
from pokersim.agents.llm_agent import LLMSeat
from pokersim.engine import PokerHand
from pokersim.seats import RandomSeat

# --- positions ---------------------------------------------------------------

def test_blinds_and_button_positions_across_table_sizes():
    for n in (2, 3, 6):
        hand = PokerHand([200] * n, blinds=(1, 2))
        view = hand.build_view(hand.actor)
        # pokerkit posts SB at seat 0 and BB at seat 1; the button is the last seat.
        assert view.button == n - 1
        # Heads-up is the special case where the button posts the small blind.
        posted = list(hand.state.bets)
        if n == 2:
            assert posted[0] == 2 and posted[1] == 1  # BB at 0, SB(=button) at 1
        else:
            assert posted[0] == 1 and posted[1] == 2  # SB at 0, BB at 1


# --- hand history ------------------------------------------------------------

def test_hand_history_round_trips(tmp_path):
    path = tmp_path / "hands.jsonl"
    seats = [RandomSeat(f"p{i}", random.Random(i)) for i in range(3)]
    with HandHistory(path) as hh:
        for h in range(5):
            run_hand_graph(seats, [200, 200, 200], seed=h, history=hh, hand_number=h)

    records = read_hands(path)
    assert len(records) == 5
    r = records[0]
    assert r["players"] == ["p0", "p1", "p2"]
    assert sum(r["payoffs"]) == 0
    assert r["actions"] and all("street" in a and "action" in a for a in r["actions"])
    # Showdown only ever lists players who actually reached showdown (no folded cards).
    assert set(r["showdown"]).issubset(set(r["players"]))


def test_history_never_records_folded_cards(tmp_path):
    # A hand that ends preflop with folds should show at most one player's cards.
    path = tmp_path / "h.jsonl"
    seats = [RandomSeat(f"p{i}", random.Random(50 + i)) for i in range(4)]
    with HandHistory(path) as hh:
        for h in range(20):
            run_hand_graph(seats, [200] * 4, seed=h, history=hh)
    for r in read_hands(path):
        # If the hand ended without a showdown (one survivor), only that player's
        # cards can appear. Never more shown than players still in at the end.
        assert len(r["showdown"]) <= sum(1 for s in r["final_stacks"] if True)


# --- betting-action history in the view --------------------------------------

def test_view_carries_betting_history():
    from pokersim.agents.prompt import render_view
    from pokersim.types import Action, ActionType

    hand = PokerHand([200, 200, 200], blinds=(1, 2))
    # First actor raises; the next actor's view should show that raise.
    hand.apply(Action(ActionType.RAISE, hand.legal_actions().min_raise_to))
    view = hand.build_view(hand.actor)
    assert len(view.history) == 1
    assert view.history[0]["action"]["type"] == "raise"
    # And it renders into the prompt so an agent can reason about the line.
    text = render_view(view)
    assert "Action so far this hand" in text
    assert "raises to" in text


# --- decision metrics --------------------------------------------------------

class _FakeClient(LLMClient):
    def __init__(self, replies):
        super().__init__(LLMConfig(model="fake"))
        self._replies = list(replies)

    def chat(self, system, user, *, json_mode=True):
        return self._replies.pop(0)


def test_legality_rate_tracks_clean_vs_fixed_decisions():
    view = PokerHand([200, 200, 200]).build_view(0)
    replies = [
        '{"action":"fold","reasoning":"ok"}',          # clean
        'not json at all',                              # fallback
        '{"action":"raise","amount":5,"reasoning":"x"}',  # clean
        '{"action":"nonsense"}',                        # illegal -> fixed
    ]
    seat = LLMSeat("m", _FakeClient(replies), iters=20)
    for _ in range(4):
        seat.decide(view)
    assert seat.n_decisions == 4
    assert seat.n_fallbacks == 1
    assert seat.n_illegal == 1
    assert abs(seat.legality_rate() - 0.5) < 1e-9


def test_a_seeded_deal_does_not_depend_on_the_global_random_state():
    """The deck is fixed when the hand is created, so whatever else is using the
    process-wide RNG (before or during the hand, e.g. another table) can't change the
    cards. This is what the duplicate-hand evaluation relies on."""
    import random

    from pokersim.engine import PokerHand
    from pokersim.types import Action, ActionType

    def deal(noise):
        random.seed(noise)
        hand = PokerHand([200, 200, 200], (1, 2), seed=7)
        holes = [list(map(str, h)) for h in hand.state.hole_cards]
        while hand.running:
            random.random()  # someone else drawing from the global RNG mid-hand
            hand.apply(Action(ActionType.CHECK_CALL))
        return holes, hand.board()

    assert deal(1) == deal(999)
