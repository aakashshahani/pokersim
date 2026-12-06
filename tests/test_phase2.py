"""Phase 2: LangGraph runner, personas, and the opponent memory."""

from __future__ import annotations

import random

from pokersim import ActionType, TableMemory, play_hand, run_hand_graph
from pokersim.agents import EquitySeat
from pokersim.engine import PokerHand
from pokersim.personas import PERSONAS, get
from pokersim.seats import RandomSeat
from pokersim.types import Action

# --- LangGraph runner --------------------------------------------------------

def _seats(seed):
    return [RandomSeat(f"p{i}", random.Random(1000 + i)) for i in range(3)]


def test_graph_matches_plain_loop():
    # Same deck (seed) and same deterministic seats should give the same hand,
    # whether driven by the plain loop or the LangGraph state machine.
    a = play_hand(_seats(0), [200, 200, 200], seed=99)
    b = run_hand_graph(_seats(0), [200, 200, 200], seed=99)
    assert a.payoffs == b.payoffs
    assert a.board == b.board
    assert [e["seat"] for e in a.actions] == [e["seat"] for e in b.actions]


def test_graph_conserves_chips_over_many_hands():
    for game in range(40):
        seats = [EquitySeat(f"eq{i}", iters=200, rng=random.Random(game * 7 + i)) for i in range(3)]
        r = run_hand_graph(seats, [200, 200, 200], seed=game)
        assert sum(r.payoffs) == 0
        assert sum(r.final_stacks) == 600


# --- personas ----------------------------------------------------------------

def test_personas_present_and_typed():
    expected = {"tag", "lag", "passive", "maniac", "gto",
                "nit", "exploiter", "herocaller", "trapper", "fish", "tilter"}
    for key in expected:
        p = get(key)
        assert p.prompt and 0.0 <= p.aggression <= 1.0
    assert set(PERSONAS) >= expected


def test_tilt_triggers_on_big_loss_and_decays():
    mem = TableMemory(names=["a", "b"], tilt_hands=3)
    assert not mem.on_tilt("a")                            # calm to start
    mem.record_result({"a": -100, "b": 100}, bb=2, big_loss_bb=25)
    assert mem.on_tilt("a")                                # a got stacked -> tilt
    assert not mem.on_tilt("b")                            # b won, stays calm
    mem.record_result({"a": 5, "b": -5})                   # small results
    mem.record_result({"a": 5, "b": -5})
    assert mem.on_tilt("a")                                # still within tilt window
    mem.record_result({"a": 5, "b": -5})
    assert not mem.on_tilt("a")                            # cooled off after 3 calm hands


# --- memory ------------------------------------------------------------------

def _preflop_raise_view():
    hand = PokerHand([200, 200, 200])
    return hand.build_view(hand.actor)  # preflop, first to act faces the big blind


def test_memory_counts_vpip_and_pfr():
    mem = TableMemory(names=["a", "b", "c"])
    view = _preflop_raise_view()
    # Player "a" raises preflop five times: fully loose-aggressive preflop.
    for _ in range(5):
        mem.observe("a", Action(ActionType.RAISE, view.legal.min_raise_to), view)
    s = mem.stats["a"]
    assert s.vpip == 5 and s.pfr == 5
    assert s.vpip_pct() == 1.0 and s.pfr_pct() == 1.0


def test_memory_read_reports_style_and_leaks_no_cards():
    mem = TableMemory(names=["hero", "villain", "c"])
    view = _preflop_raise_view()
    for _ in range(6):
        mem.observe("villain", Action(ActionType.RAISE, view.legal.min_raise_to), view)
    read = mem.read("villain")
    assert "villain" in read and "aggressive" in read.lower()
    # No card codes should ever appear in a read (memory only stores actions).
    assert not any(ch.isupper() and after in "shdc"
                   for ch, after in zip(read, read[1:], strict=False) if ch in "AKQJT98765432")


def test_memory_fills_in_over_a_match_via_graph():
    names = ["eq0", "eq1", "eq2"]
    mem = TableMemory(names=names)
    seats = [EquitySeat(names[i], aggression=0.5, iters=150,
                        rng=random.Random(i)) for i in range(3)]
    for h in range(12):
        run_hand_graph(seats, [200, 200, 200], seed=h, memory=mem)
    # After a dozen hands everyone has acted enough to produce a real read.
    assert all(mem.stats[n].decisions > 0 for n in names)
    assert "not enough data" not in mem.read_opponents("eq0", ["eq1", "eq2"])
