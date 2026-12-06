"""Session: persistent stacks, chip conservation across a whole game, and bust-outs."""

from __future__ import annotations

import random

from pokersim import Session, TableMemory
from pokersim.agents import EquitySeat
from pokersim.seats import RandomSeat


def _seats(n):
    return [EquitySeat(f"p{i}", aggression=0.5, iters=150, rng=random.Random(i)) for i in range(n)]


def test_chips_conserved_across_a_session():
    seats = _seats(4)
    sng = Session(seats, starting_stack=300, blinds=(1, 2))
    total = 4 * 300
    for _ in range(30):
        if sng.over():
            break
        sng.play_hand(seed=sng.hand_count)
        assert sum(sng.stacks.values()) == total  # no chips created or destroyed, ever


def test_session_runs_to_a_single_winner():
    seats = [RandomSeat(f"p{i}", random.Random(100 + i)) for i in range(3)]
    sng = Session(seats, starting_stack=120, blinds=(1, 2))
    standings = sng.run(max_hands=500, seed=1)
    # Either one winner remains or we hit the cap; if it ended, exactly one has chips.
    if sng.over():
        alive = [n for n in sng.stacks if sng.stacks[n] > 0]
        assert len(alive) == 1
        assert standings[0][0] == 1 and standings[0][1] == alive[0]
    # Standings cover everyone exactly once.
    assert sorted(name for _, name, _ in standings) == sorted(s.name for s in seats)


def test_busted_players_are_recorded_and_ranked_last():
    seats = [RandomSeat(f"p{i}", random.Random(200 + i)) for i in range(4)]
    sng = Session(seats, starting_stack=80, blinds=(1, 2))
    sng.run(max_hands=500, seed=5)
    for name in sng.busted_order:
        assert sng.stacks[name] == 0
    # A busted player never places above a survivor.
    places = {name: place for place, name, _ in sng.standings()}
    survivors = [n for n in sng.stacks if sng.stacks[n] > 0]
    if survivors and sng.busted_order:
        assert max(places[n] for n in survivors) < min(places[n] for n in sng.busted_order)


def test_memory_persists_by_name_across_a_session():
    names = ["A", "B", "C"]
    mem = TableMemory(names=names)
    seats = [EquitySeat(names[i], aggression=0.5, iters=120, rng=random.Random(i)) for i in range(3)]
    sng = Session(seats, starting_stack=200, blinds=(1, 2), memory=mem)
    for _ in range(15):
        if sng.over():
            break
        sng.play_hand(seed=sng.hand_count)
    # Reads accumulate against the player's identity, not their shifting seat.
    assert any(mem.stats[n].decisions > 0 for n in names)


def test_same_hand_busts_rank_the_bigger_starting_stack_higher(monkeypatch):
    import pokersim.session as session_mod
    from pokersim.session import Session
    from pokersim.types import HandResult

    class _Seat:
        def __init__(self, name):
            self.name = name

    # "big" sits first: ordering by seat would wrongly rank it below "short".
    seats = [_Seat("big"), _Seat("short"), _Seat("winner")]
    s = Session(seats=seats, starting_stack=100)
    s.stacks = {"short": 20, "big": 80, "winner": 100}

    def fake_hand(table, stacks, blinds, **kw):
        finals = [0 if t.name != "winner" else sum(stacks) for t in table]
        return HandResult(payoffs=[f - st for f, st in zip(finals, stacks, strict=True)],
                          final_stacks=finals, board=[], record=None)

    monkeypatch.setattr(session_mod, "run_hand_graph", fake_hand)
    s.play_hand()
    places = {name: place for place, name, _ in s.standings()}
    assert places == {"winner": 1, "big": 2, "short": 3}


def test_elo_is_order_independent_and_zero_sum():
    from pokersim.elo import Elo

    res = {"a": 50, "b": -20, "c": -30}
    e1, e2 = Elo(["a", "b", "c"]), Elo(["a", "b", "c"])
    e1.rating.update({"a": 1600.0, "b": 1450.0})
    e2.rating.update({"a": 1600.0, "b": 1450.0})
    e1.update_hand(res)
    e2.update_hand(dict(reversed(list(res.items()))))
    for n in res:
        assert abs(e1.rating[n] - e2.rating[n]) < 1e-9
    assert abs(sum(e1.rating.values()) - (1600 + 1450 + 1500)) < 1e-9
