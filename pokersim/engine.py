"""Deterministic poker engine — a thin, opinionated wrapper over pokerkit.

pokerkit owns all the hard rules (betting legality, pot/side-pot management, hand
evaluation). This module's only jobs are:

  1. Create a No-Limit Texas Hold'em state with the automations we want.
  2. Expose a tiny surface (`legal_actions`, `apply`, `build_view`) so the rest of
     the codebase never touches pokerkit directly.
  3. Build per-seat `SeatView`s that leak no hidden information.

Keeping this layer small and boring is the whole point: everything above it trusts
that the rules are correct.
"""

from __future__ import annotations

import random
import threading

from pokerkit import Automation, NoLimitTexasHoldem

from .types import Action, ActionType, LegalActions, SeatView

# We automate everything that is not a betting decision (posting blinds, dealing,
# showdown, pushing chips). The only thing left for us to drive is voluntary
# player actions: fold / check-call / raise.
_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_DEALING,
    Automation.BOARD_DEALING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)

_STREET_NAMES = ("preflop", "flop", "turn", "river")

# pokerkit shuffles its deck from the global `random` module once, when the state is
# created. Seeding happens under this lock (and the global state is restored after)
# so concurrent hands — e.g. several web tables — can't disturb each other's decks.
# (During dealing pokerkit also shuffles its reserved, mucked cards with the global RNG,
# as a fallback for a deck that runs out; in Hold'em it never does, so the cards dealt
# still come from the deck fixed here.)
_SHUFFLE_LOCK = threading.Lock()


def _card(card) -> str:
    """Short, prompt-friendly card code, e.g. 'Ah', 'Td', '5c'."""
    return f"{card.rank.value}{card.suit.value}"


class IllegalActionError(ValueError):
    """Raised when a seat proposes an action the engine forbids."""


class PokerHand:
    """A single hand of No-Limit Hold'em in progress."""

    def __init__(
        self,
        starting_stacks: list[int],
        blinds: tuple[int, int] = (1, 2),
        *,
        seed: int | None = None,
        names: list[str] | None = None,
    ) -> None:
        self.starting_stacks = list(starting_stacks)
        self.blinds = blinds
        self._total_chips = sum(starting_stacks)
        # Player identities per table position; default to generic seat labels.
        self.names = list(names) if names else [f"seat{i}" for i in range(len(starting_stacks))]
        # Public betting history for this hand, appended as each action is applied.
        self.action_log: list[dict] = []

        # pokerkit's deck is shuffled (via the `random` module) right here, at state
        # creation; a `seed` makes the deal — hole cards and board — reproducible.
        if seed is None:
            self.state = self._create_state(starting_stacks, blinds)
        else:
            with _SHUFFLE_LOCK:
                saved = random.getstate()
                random.seed(seed)
                try:
                    self.state = self._create_state(starting_stacks, blinds)
                finally:
                    random.setstate(saved)

    @staticmethod
    def _create_state(starting_stacks: list[int], blinds: tuple[int, int]):
        return NoLimitTexasHoldem.create_state(
            automations=_AUTOMATIONS,
            ante_trimming_status=True,
            raw_antes=0,
            raw_blinds_or_straddles=blinds,
            min_bet=blinds[1],
            raw_starting_stacks=starting_stacks,
            player_count=len(starting_stacks),
        )

    # --- queries -----------------------------------------------------------

    @property
    def running(self) -> bool:
        return self.state.status and self.state.actor_index is not None

    @property
    def actor(self) -> int | None:
        return self.state.actor_index

    @property
    def street(self) -> str:
        idx = self.state.street_index
        if idx is None:
            return "complete"
        return _STREET_NAMES[idx] if idx < len(_STREET_NAMES) else "river"

    @property
    def pot(self) -> int:
        # Total committed chips = everything no longer behind a stack. This is
        # always correct regardless of which street's bets are collected yet.
        return self._total_chips - sum(self.state.stacks)

    def legal_actions(self) -> LegalActions:
        st = self.state
        seat = st.actor_index
        assert seat is not None, "no actor to move"
        # A short stack can only call off what it has left.
        to_call = min(max(st.bets) - st.bets[seat], st.stacks[seat])
        can_raise = st.can_complete_bet_or_raise_to()
        return LegalActions(
            can_fold=st.can_fold(),
            can_check_call=st.can_check_or_call(),
            can_raise=can_raise,
            to_call=to_call,
            min_raise_to=st.min_completion_betting_or_raising_to_amount if can_raise else None,
            max_raise_to=st.max_completion_betting_or_raising_to_amount if can_raise else None,
        )

    # --- the no-leak view --------------------------------------------------

    def build_view(self, seat: int) -> SeatView:
        """Assemble the SeatView for `seat`. Only `seat`'s own hole cards appear."""
        st = self.state
        own_cards = tuple(_card(c) for c in st.hole_cards[seat])
        board = tuple(_card(c) for row in st.board_cards for c in row)
        active = tuple(st.statuses)  # True = still contesting the pot
        return SeatView(
            seat_index=seat,
            street=self.street,
            hole_cards=own_cards,
            board=board,
            stacks=tuple(st.stacks),
            bets=tuple(st.bets),
            pot=self.pot,
            active=active,
            button=self._button_index(),
            blinds=self.blinds,
            legal=self.legal_actions(),
            names=tuple(self.names),
            history=tuple(self.action_log),
        )

    def _button_index(self) -> int:
        # pokerkit posts the blinds from seat 0 (SB) and seat 1 (BB) at a full table,
        # so the button (dealer) is the last seat. Heads-up it reverses them: seat 1
        # posts the small blind and is the button, which is again the last seat.
        n = len(self.state.stacks)
        return n - 1

    # --- mutation ----------------------------------------------------------

    def apply(self, action: Action) -> None:
        """Validate `action` against the engine and apply it. Raises on illegal."""
        st = self.state
        if st.actor_index is None:
            raise IllegalActionError("no actor is to move")

        # Capture who is acting and on which street before the state advances.
        seat, street = st.actor_index, self.street

        if action.type is ActionType.FOLD:
            if not st.can_fold():
                raise IllegalActionError("folding is not legal here")
            st.fold()

        elif action.type is ActionType.CHECK_CALL:
            if not st.can_check_or_call():
                raise IllegalActionError("check/call is not legal here")
            st.check_or_call()

        elif action.type is ActionType.RAISE:
            if action.amount is None:
                raise IllegalActionError("raise requires an amount")
            if not st.can_complete_bet_or_raise_to(action.amount):
                lo = st.min_completion_betting_or_raising_to_amount
                hi = st.max_completion_betting_or_raising_to_amount
                raise IllegalActionError(
                    f"raise to {action.amount} illegal (allowed {lo}..{hi})"
                )
            st.complete_bet_or_raise_to(action.amount)
        else:  # pragma: no cover - exhaustive
            raise IllegalActionError(f"unknown action type {action.type!r}")

        # Only reached on a successful (legal) action.
        self.action_log.append({
            "seat": seat,
            "name": self.names[seat],
            "street": street,
            "action": {"type": action.type.value, "amount": action.amount},
        })

    # --- results -----------------------------------------------------------

    def payoffs(self) -> list[int]:
        return list(self.state.payoffs)

    def final_stacks(self) -> list[int]:
        return list(self.state.stacks)

    def board(self) -> list[str]:
        return [_card(c) for row in self.state.board_cards for c in row]
