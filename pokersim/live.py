"""The live-session loop, shared by every front end.

A session is a run of hands with stacks carried over until one player has every chip
(or a hand limit is reached). `iter_session` plays it as a generator: it yields each
event the table view renders (hand start, actions, streets, showdown, result,
commentary, session end), and when the human is to act it yields a ``your_turn`` event
and waits for the move to be sent back in with ``generator.send(msg)``.

Keeping the loop a generator is what lets two very different hosts drive the same
code:

- the FastAPI server (``server.py``) runs it in a thread, forwards events over a
  WebSocket and blocks on a queue for the human's click;
- the browser build (``browser.py``) runs it inside Pyodide and steps it from
  JavaScript, one beat at a time, with the animation timing done on the page.

Nothing here imports FastAPI, threads or LangGraph, so it runs in WebAssembly.
"""

from __future__ import annotations

import random
from collections.abc import Generator, Mapping

from .agents.policy import EquitySeat
from .coach import TemplateCoach
from .commentary import TemplateCommentator
from .memory import TableMemory
from .personas import PERSONAS, blurb, get, looseness
from .seats.base import Seat
from .stream import iter_hand
from .types import Action, ActionType, LegalActions

HUMAN = "You"
MAX_SEATS = 9  # pokerkit's full ring
BLINDS = (1, 2)

SessionEvents = Generator[dict, "dict | None", None]


def personas_payload() -> dict:
    """The persona picker's data: key -> display name and one-line description."""
    return {k: {"name": p.name, "blurb": blurb(k)} for k, p in PERSONAS.items()}


def equity_seats(persona_keys: list[str], memory: TableMemory | None, iters: int = 300) -> list[Seat]:
    """Free, deterministic bots: each persona is the equity bot with its dials set."""
    seats: list[Seat] = []
    for i, key in enumerate(persona_keys):
        p = get(key)
        seats.append(EquitySeat(p.name, aggression=p.aggression, looseness=looseness(key),
                                iters=iters, rng=random.Random(i + 1), memory=memory))
    return seats


def parse_human_action(msg: Mapping | None, legal: LegalActions) -> Action | None:
    """Turn a click from the page into a legal Action, or None if it isn't one.
    Raise sizes are clamped into the legal range rather than trusted."""
    if not isinstance(msg, Mapping):   # None, or junk like [1, 2] from the socket
        return None
    a = str(msg.get("action", "")).lower()
    if a == "fold" and legal.can_fold:
        return Action(ActionType.FOLD)
    if a == "check_call" and legal.can_check_call:
        return Action(ActionType.CHECK_CALL)
    if a == "raise" and legal.can_raise:
        try:
            amt = int(msg.get("amount", legal.min_raise_to))
        except (TypeError, ValueError, OverflowError):  # junk, NaN or Infinity
            amt = legal.min_raise_to
        return Action(ActionType.RAISE, max(legal.min_raise_to, min(legal.max_raise_to, amt)))
    return None


def _bounded(q: Mapping, key: str, default, cast, lo, hi):
    """`cast(q[key])` clamped to [lo, hi]; ValueError with a readable message."""
    raw = q.get(key)
    if raw in (None, ""):
        return default
    try:
        value = cast(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{key} must be a number, got {raw!r}") from None
    return max(lo, min(hi, value))


def parse_config(q: Mapping) -> dict:
    """Validate a session's settings (query parameters on the server, a dict from the
    page in the browser). Unknown personas or garbage numbers are rejected up front,
    and every number is clamped, so a request can't start an unbounded session or
    crash the game loop (a negative delay used to reach time.sleep)."""
    personas = [k.strip() for k in (q.get("personas") or "tag,lag,maniac,fish").split(",") if k.strip()]
    unknown = [k for k in personas if k not in PERSONAS]
    if unknown:
        raise ValueError(f"unknown personas: {', '.join(unknown)}")
    if len(set(personas)) < len(personas):  # chips are counted by name
        raise ValueError("choose each player only once")
    human = str(q.get("human", "0")) == "1"
    if not (1 if human else 2) <= len(personas) <= MAX_SEATS - (1 if human else 0):
        raise ValueError(f"choose between 2 and {MAX_SEATS} players")
    return {
        "personas": personas,
        "engine": q.get("engine", "eq"),
        "stack": _bounded(q, "stack", 300, int, 10, 100_000),
        "delay": _bounded(q, "delay", 0.7, float, 0.0, 10.0),
        "reveal": str(q.get("reveal", "1")) != "0",
        "seed": _bounded(q, "seed", 0, int, 0, 2**31 - 1),
        "max_hands": _bounded(q, "max_hands", 60, int, 1, 1000),
        "commentary": q.get("commentary", "template"),
        "hand_pause": _bounded(q, "hand_pause", 1.6, float, 0.0, 10.0),
        "human": human,
    }


def iter_session(
    seats: list[Seat],
    *,
    stack: int,
    max_hands: int,
    seed: int = 0,
    reveal: bool = True,
    memory: TableMemory | None = None,
    caster=None,
    hero: str | None = None,
    coach: TemplateCoach | None = None,
    equity_iters: int = 500,
) -> SessionEvents:
    """Play hands until one player has every chip or `max_hands` is reached.

    `hero` names the human's seat: their cards are dealt face up to them only, every
    other seat's cards stay hidden, and their decisions come from ``send()`` (see the
    module docstring). The button rotates by rotating the lineup each hand.
    """
    memory = memory if memory is not None else TableMemory(names=[s.name for s in seats])
    caster = caster or TemplateCommentator()
    if hero is not None:
        reveal = False  # a human at the table never sees opponents' hole cards
        coach = coach or TemplateCoach(iters=400)
    stacks = {s.name: stack for s in seats}

    hand_no = 0
    while sum(v > 0 for v in stacks.values()) >= 2 and hand_no < max_hands:
        alive = [s for s in seats if stacks[s.name] > 0]
        k = hand_no % len(alive)
        lineup = alive[k:] + alive[:k]
        result = yield from iter_hand(
            lineup, [stacks[s.name] for s in lineup], BLINDS,
            seed=seed + hand_no, memory=memory, hand_number=hand_no, reveal=reveal,
            hero=hero, coach=coach, equity_iters=equity_iters,
        )
        for s, fin in zip(lineup, result.final_stacks, strict=True):
            stacks[s.name] = fin
        memory.record_result({s.name: p for s, p in zip(lineup, result.payoffs, strict=True)})
        yield {"type": "commentary", "lines": caster.narrate(result.record, memory)}
        hand_no += 1

    standings = sorted(stacks.items(), key=lambda kv: kv[1], reverse=True)
    yield {"type": "session_end", "standings": standings, "hands": hand_no}


def bot_session(cfg: dict, *, bot_iters: int = 300, equity_iters: int = 500) -> SessionEvents:
    """A session of equity bots (plus the human, if `cfg["human"]`) with template
    commentary: everything that runs without a model server."""
    from .seats import HumanSeat

    human = cfg.get("human", False)
    names = ([HUMAN] if human else []) + [get(k).name for k in cfg["personas"]]
    memory = TableMemory(names=names)
    seats = equity_seats(cfg["personas"], memory, iters=bot_iters)
    if human:
        seats = [HumanSeat(HUMAN)] + seats  # decides through send(), never through stdin
    return iter_session(seats, stack=cfg["stack"], max_hands=cfg["max_hands"], seed=cfg["seed"],
                        reveal=cfg["reveal"], memory=memory, hero=HUMAN if human else None,
                        equity_iters=equity_iters)
