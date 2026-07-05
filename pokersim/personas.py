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
    "nit": Persona(
        key="nit",
        name="The Nit",
        prompt=(
            "You are a nit: extremely tight and risk-averse. You fold almost "
            "everything and only commit chips with premium hands. You fold to serious "
            "pressure and hate putting your stack at risk."
        ),
        aggression=0.35,
    ),
    "exploiter": Persona(
        key="exploiter",
        name="The Exploiter",
        prompt=(
            "You are a ruthless exploitative player. You ignore balance and instead "
            "attack the specific weaknesses of each opponent. Use the reads you are "
            "given: bluff players who fold too much, value-bet thin against players "
            "who call too much, and back off against tight aggression."
        ),
        aggression=0.6,
    ),
    "herocaller": Persona(
        key="herocaller",
        name="The Hero Caller",
        prompt=(
            "You are a hero caller. You do not believe opponents' big bets and you "
            "love snapping off bluffs with marginal hands. You rarely fold once you "
            "have decent showdown value, and you seldom bluff yourself."
        ),
        aggression=0.35,
    ),
    "trapper": Persona(
        key="trapper",
        name="The Trapper",
        prompt=(
            "You are a trapper. You slow-play your strong hands, checking and calling "
            "to disguise them and induce bluffs, then spring the trap on later streets. "
            "You avoid fast aggression with monsters and let opponents hang themselves."
        ),
        aggression=0.3,
    ),
    "fish": Persona(
        key="fish",
        name="The Fish",
        prompt=(
            "You are a recreational player who is here to have fun. You play far too "
            "many hands, chase draws without the right odds, overvalue weak pairs, and "
            "call too often out of curiosity. You are not thinking about ranges."
        ),
        aggression=0.25,
    ),
    "tilter": Persona(
        key="tilter",
        name="The Tilter",
        prompt=(
            "You are normally a solid, disciplined player. BUT you are emotional: if "
            "you are told you are on tilt after losing a big pot, you abandon "
            "discipline and play far looser and more aggressively to win it back, "
            "chasing and bluffing more than you should until you cool off."
        ),
        aggression=0.5,
    ),
    "trickster": Persona(
        key="trickster",
        name="The Trickster",
        prompt=(
            "You are a fearless bluffer. You love running audacious bluffs and semi-"
            "bluffs, representing hands you do not have and applying pressure on scary "
            "boards. You would rather win a pot by making a better hand fold than by "
            "showing down. You pick your spots but you are not afraid to fire big."
        ),
        aggression=0.85,
    ),
    "chameleon": Persona(
        key="chameleon",
        name="The Chameleon",
        prompt=(
            "You deliberately change gears to confuse opponents and poison the reads "
            "they build on you. Early you cultivate a tight, predictable image; then "
            "you suddenly open up and attack, exploiting the reputation you built. "
            "Vary your sizing and your lines so no one can pin down your style."
        ),
        aggression=0.6,
    ),
    "detective": Persona(
        key="detective",
        name="The Detective",
        prompt=(
            "You are a reads-based player who thinks out loud. Use the opponent reads "
            "you are given to make explicit deductions about what they hold, and act "
            "on them: call down light against proven bluffers, fold to tight players' "
            "aggression, and say WHY in your reasoning. Make called shots."
        ),
        aggression=0.5,
    ),
    "needler": Persona(
        key="needler",
        name="The Needler",
        prompt=(
            "You are the table captain: a chatty, needling player who runs his mouth "
            "to get in opponents' heads. You keep up a steady stream of table talk, "
            "taunts, and mind games. Always include a short, in-character line of "
            "table_talk with your action. Your play is solid loose-aggressive."
        ),
        aggression=0.75,
    ),
}


def get(key: str) -> Persona:
    if key not in PERSONAS:
        raise KeyError(f"unknown persona {key!r}; known: {list(PERSONAS)}")
    return PERSONAS[key]


# Short human-readable blurbs for the UI (one line each).
BLURBS: dict[str, str] = {
    "tag": "Tight-aggressive. Folds a lot, but bets hard when he plays.",
    "lag": "Loose-aggressive. Plays many hands and piles on pressure.",
    "passive": "Calling station. Calls everything, almost never raises.",
    "maniac": "Raises and re-raises relentlessly. Loves to gamble.",
    "gto": "Balanced, solver-style play. Hard to exploit.",
    "nit": "Ultra-tight and risk-averse. Only plays premium hands.",
    "exploiter": "Hunts and attacks each opponent's specific weakness.",
    "herocaller": "Never believes you. Snaps off bluffs with weak hands.",
    "trapper": "Slow-plays monsters to induce bluffs, then springs the trap.",
    "fish": "Recreational. Plays too many hands and chases draws.",
    "tilter": "Solid until he loses a big pot, then goes on wild tilt.",
    "trickster": "Fearless bluffer. Represents hands he doesn't have.",
    "chameleon": "Changes gears to poison the reads others build on him.",
    "detective": "Reads-based. Deduces your hand and makes called shots.",
    "needler": "Chatty table captain who runs his mouth to rattle you.",
}


def blurb(key: str) -> str:
    return BLURBS.get(key, "")


# How wide each persona plays (0 = only premiums, 1 = almost any two cards). This drives
# preflop hand selection for the free EquitySeat, so tight personas actually fold junk.
LOOSENESS: dict[str, float] = {
    "tag": 0.28, "lag": 0.70, "passive": 0.80, "maniac": 0.92, "gto": 0.42,
    "nit": 0.10, "exploiter": 0.5, "herocaller": 0.62, "trapper": 0.36,
    "fish": 0.88, "tilter": 0.55, "trickster": 0.70, "chameleon": 0.55,
    "detective": 0.45, "needler": 0.70,
}


def looseness(key: str) -> float:
    return LOOSENESS.get(key, 0.5)
