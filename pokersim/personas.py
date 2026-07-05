"""Player personas: the personalities that make a table interesting.

A persona is just a name plus a system-prompt fragment handed to an LLMSeat, and a
matching aggression value so the free EquitySeat can imitate the same style without a
model. Same four archetypes either way, so a persona table can be run for free with
EquitySeats or with real models.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Persona:
    key: str
    name: str
    prompt: str        # appended to the LLM system prompt
    aggression: float  # 0..1, used when an EquitySeat stands in for this persona


PERSONAS: dict[str, Persona] = {
    "tag": Persona(
        key="tag",
        name="The Rock",
        prompt=(
            "You are a tight-aggressive player. You fold most hands, but when you "
            "enter a pot you bet and raise hard for value. You rarely bluff and you "
            "respect big bets. Discipline first."
        ),
        aggression=0.6,
    ),
    "lag": Persona(
        key="lag",
        name="The Shark",
        prompt=(
            "You are a loose-aggressive player. You play many hands, apply constant "
            "pressure, and use position and aggression to win pots without the best "
            "hand. You bluff selectively but believably."
        ),
        aggression=0.8,
    ),
    "passive": Persona(
        key="passive",
        name="The Calling Station",
        prompt=(
            "You are a loose-passive player. You love to call and see cards, and you "
            "hate folding once you are curious about a hand. You rarely raise and "
            "almost never bluff. You chase draws."
        ),
        aggression=0.2,
    ),
    "maniac": Persona(
        key="maniac",
        name="The Maniac",
        prompt=(
            "You are a maniac. You raise and re-raise relentlessly, pile on pressure, "
            "and are happy to gamble. You bluff often and put opponents to the test "
            "at every turn."
        ),
        aggression=0.95,
    ),
    "gto": Persona(
        key="gto",
        name="The Solver",
        prompt=(
            "You approximate game-theory-optimal play. You balance value bets and "
            "bluffs, size bets by the strength of your range, and avoid predictable "
            "patterns. You defend the correct amount against aggression."
        ),
        aggression=0.5,
    ),
}


def get(key: str) -> Persona:
    if key not in PERSONAS:
        raise KeyError(f"unknown persona {key!r}; known: {list(PERSONAS)}")
    return PERSONAS[key]
