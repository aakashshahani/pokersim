"""TableMemory: what each player has been doing, so agents can adapt.

This is deliberately NOT a vector store. Opponent modeling in poker is structured:
how often does a player voluntarily play a hand, how often do they raise preflop, how
aggressive are they after the flop. We track those directly and turn them into a short
plain-language "read" that gets dropped into an agent's prompt.

Stats are keyed by PLAYER NAME, not seat position, so a read follows a player even as
they change seats, sit out, or bust across a session.

Everything here is built from PUBLIC information only: the actions players take and
the context they take them in. Folded hole cards are never seen, so nothing here can
leak hidden information. The orchestrator feeds observations in; seats read summaries
out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from treys import Card as _TCard
from treys import Evaluator as _TEvaluator

from .types import Action, ActionType, SeatView

# treys rank classes: 1=straight flush ... 8=pair, 9=high card. A player who fired
# aggressively and showed high card was very likely bluffing.
_EVAL = _TEvaluator()
_HIGH_CARD_CLASS = 9


@dataclass
class SeatStats:
    preflop_decisions: int = 0
    vpip: int = 0                 # voluntarily put money in preflop
    pfr: int = 0                  # preflop raises
    postflop_aggressive: int = 0  # bets / raises after the flop
    postflop_passive: int = 0     # calls after the flop
    folds: int = 0
    decisions: int = 0
    hands_since_big_loss: int = 999  # small = recently stacked = tilt fuel
    showdowns: int = 0               # times seen at showdown after firing postflop
    bluffs_shown: int = 0            # of those, how many were caught with air

    def vpip_pct(self) -> float:
        return self.vpip / self.preflop_decisions if self.preflop_decisions else 0.0

    def pfr_pct(self) -> float:
        return self.pfr / self.preflop_decisions if self.preflop_decisions else 0.0

    def aggression(self) -> float:
        """Bets+raises over calls, postflop. High means pushy, low means passive."""
        denom = self.postflop_passive
        return self.postflop_aggressive / denom if denom else float(self.postflop_aggressive)

    def fold_pct(self) -> float:
        return self.folds / self.decisions if self.decisions else 0.0


@dataclass
class TableMemory:
    names: list[str]
    stats: dict[str, SeatStats] = field(default_factory=dict)
    tilt_hands: int = 3  # how many calm hands until a stacked player cools off

    def __post_init__(self) -> None:
        for name in self.names:
            self.stats.setdefault(name, SeatStats())

    def _stats(self, name: str) -> SeatStats:
        return self.stats.setdefault(name, SeatStats())

    def observe(self, name: str, action: Action, view: SeatView) -> None:
        """Record one public action by `name`, with the context it was taken in."""
        s = self._stats(name)
        s.decisions += 1
        preflop = view.street == "preflop"

        if preflop:
            s.preflop_decisions += 1
            if action.type is ActionType.RAISE:
                s.vpip += 1
                s.pfr += 1
            elif action.type is ActionType.CHECK_CALL and view.legal.to_call > 0:
                s.vpip += 1  # calling a bet/blind is voluntary; a free check is not
        else:
            if action.type is ActionType.RAISE:
                s.postflop_aggressive += 1
            elif action.type is ActionType.CHECK_CALL and view.legal.to_call > 0:
                s.postflop_passive += 1

        if action.type is ActionType.FOLD:
            s.folds += 1

    def record_result(self, results: dict[str, int], *, bb: int = 2, big_loss_bb: int = 25) -> None:
        """Called at the end of a hand with each player's net chips. Flags big losers
        as recently stacked (tilt fuel). Pure bookkeeping over public results, no cost.
        """
        threshold = big_loss_bb * bb
        for name, net in results.items():
            s = self._stats(name)
            s.hands_since_big_loss = 0 if net <= -threshold else s.hands_since_big_loss + 1

    def on_tilt(self, name: str) -> bool:
        return self._stats(name).hands_since_big_loss < self.tilt_hands

    def observe_showdown(self, record: dict) -> None:
        """Learn from shown-down cards: catch players who fired with air (a bluff).

        Uses only public information (cards actually shown at showdown and the public
        betting line), so it cannot leak folded hands.
        """
        board = record.get("board", [])
        showdown = record.get("showdown", {})
        if len(board) < 3 or not showdown:
            return
        # Who put in a raise after the flop this hand.
        fired = {
            e["name"] for e in record.get("actions", [])
            if e["street"] in ("flop", "turn", "river") and e["action"]["type"] == "raise"
        }
        tboard = [_TCard.new(c) for c in board[:5]]
        for name, cards in showdown.items():
            if name not in fired or len(cards) != 2:
                continue
            try:
                rank = _EVAL.evaluate(tboard, [_TCard.new(cards[0]), _TCard.new(cards[1])])
            except Exception:
                continue
            s = self._stats(name)
            s.showdowns += 1
            if _EVAL.get_rank_class(rank) >= _HIGH_CARD_CLASS:
                s.bluffs_shown += 1

    def read(self, name: str, min_hands: int = 4) -> str:
        """A short natural-language read on a player, or a note that it's too early."""
        s = self._stats(name)
        if s.decisions < min_hands:
            return f"{name}: not enough data yet"
        tell = f", caught bluffing {s.bluffs_shown}x" if s.bluffs_shown else ""
        return (
            f"{name}: {_style_label(s)} "
            f"(VPIP {s.vpip_pct():.0%}, PFR {s.pfr_pct():.0%}, "
            f"postflop aggression {s.aggression():.1f}{tell})"
        )

    def read_opponents(self, hero: str, opponents: list[str]) -> str:
        """Reads for the given live opponents, formatted for a prompt block."""
        return "\n".join(self.read(name) for name in opponents if name != hero)


def _style_label(s: SeatStats) -> str:
    loose = s.vpip_pct() >= 0.40
    aggressive = s.aggression() >= 1.5 or s.pfr_pct() >= 0.30
    if loose and aggressive:
        return "loose and aggressive, applies pressure"
    if loose and not aggressive:
        return "loose and passive, calls a lot and rarely raises"
    if not loose and aggressive:
        return "tight and aggressive, folds often but bets hard when in"
    return "tight and passive, plays few hands cautiously"
