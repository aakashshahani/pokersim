"""TableMemory: what each seat has been doing, so agents can adapt.

This is deliberately NOT a vector store. Opponent modeling in poker is structured:
how often does a seat voluntarily play a hand, how often does it raise preflop, how
aggressive is it after the flop. We track those directly and turn them into a short
plain-language "read" that gets dropped into an agent's prompt.

Everything here is built from PUBLIC information only: the actions players take and
the context they take them in. Folded hole cards are never seen, so nothing here can
leak hidden information. The orchestrator feeds observations in; seats read summaries
out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .types import Action, ActionType, SeatView


@dataclass
class SeatStats:
    preflop_decisions: int = 0
    vpip: int = 0                 # voluntarily put money in preflop
    pfr: int = 0                  # preflop raises
    postflop_aggressive: int = 0  # bets / raises after the flop
    postflop_passive: int = 0     # calls after the flop
    folds: int = 0
    decisions: int = 0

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
    stats: dict[int, SeatStats] = field(default_factory=dict)
    # Hands since each seat last took a big loss. Large = calm; small = on tilt.
    hands_since_big_loss: list[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        for i in range(len(self.names)):
            self.stats.setdefault(i, SeatStats())
        if not self.hands_since_big_loss:
            self.hands_since_big_loss = [999] * len(self.names)

    def observe(self, seat: int, action: Action, view: SeatView) -> None:
        """Record one public action, with the context it was taken in."""
        s = self.stats[seat]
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

    def record_result(
        self,
        payoffs: list[int],
        *,
        bb: int = 2,
        big_loss_bb: int = 25,
        tilt_hands: int = 3,
    ) -> None:
        """Called at the end of a hand. Flags a seat as recently stacked (tilt fuel).

        This is pure bookkeeping over public chip results, so it adds no model cost.
        """
        threshold = big_loss_bb * bb
        for i, p in enumerate(payoffs):
            if p <= -threshold:
                self.hands_since_big_loss[i] = 0
            else:
                self.hands_since_big_loss[i] += 1
        self._tilt_hands = tilt_hands

    def on_tilt(self, seat: int) -> bool:
        return self.hands_since_big_loss[seat] < getattr(self, "_tilt_hands", 3)

    def read(self, seat: int, min_hands: int = 4) -> str:
        """A short natural-language read on `seat`, or a note that it's too early."""
        s = self.stats[seat]
        if s.decisions < min_hands:
            return f"{self.names[seat]}: not enough data yet"
        style = _style_label(s)
        return (
            f"{self.names[seat]}: {style} "
            f"(VPIP {s.vpip_pct():.0%}, PFR {s.pfr_pct():.0%}, "
            f"postflop aggression {s.aggression():.1f})"
        )

    def read_opponents(self, hero: int, active: tuple[bool, ...]) -> str:
        """Reads for every live opponent, formatted for a prompt block."""
        lines = [
            self.read(i)
            for i in range(len(self.names))
            if i != hero and active[i]
        ]
        return "\n".join(lines)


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
