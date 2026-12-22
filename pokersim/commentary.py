"""The analyst / commentator.

A non-playing agent that watches the table and narrates it, sports-broadcast style.
This is an honest use of an LLM: colour commentary and pattern-spotting, not exact math.

It narrates from a finished hand's history record, which by construction contains only
public information (cards that were actually shown at showdown, never folded ones). So
the commentator cannot leak hidden information no matter what it says, and the very same
code narrates a live hand or a saved replay.

Two flavours, matching the rest of the codebase:
  * TemplateCommentator - free, deterministic, no model. Factual play-by-play.
  * LLMCommentator      - a model doing lively colour commentary. The text it produces
                          is exactly what you would hand to a text-to-speech engine for
                          audio commentary later.
"""

from __future__ import annotations

from .memory import TableMemory


def _describe(entry: dict) -> str:
    a = entry["action"]
    if a["type"] == "fold":
        return f'{entry["name"]} folds'
    if a["type"] == "check_call":
        return f'{entry["name"]} checks or calls'
    return f'{entry["name"]} raises to {a["amount"]}'


def summarize_hand(record: dict) -> str:
    """A compact factual summary of a hand, used to brief the LLM commentator."""
    players = record["players"]
    lines = [
        f"Players: {', '.join(players)}",
        f"Starting stacks: {record['starting_stacks']}  Blinds: {record['blinds']}",
    ]
    street = None
    for e in record["actions"]:
        if e["street"] != street:
            street = e["street"]
            lines.append(f"[{street}]")
        lines.append("  " + _describe(e))
    if record["board"]:
        lines.append(f"Board: {' '.join(record['board'])}")
    if record["showdown"]:
        shown = "; ".join(f"{n} {' '.join(c)}" for n, c in record["showdown"].items())
        mucked = [n for n in record.get("at_showdown", []) if n not in record["showdown"]]
        lines.append(f"Showdown: {shown}" + (f" ({', '.join(mucked)} mucked)" if mucked else ""))
    win = _winner(record)
    lines.append(f"Result: {win} nets {record['payoffs'][players.index(win)]:+d}")
    return "\n".join(lines)


def _contested(record: dict) -> bool:
    """Did two or more players reach showdown? Records written before `at_showdown`
    existed fall back to counting shown hands."""
    if "at_showdown" in record:
        return len(record["at_showdown"]) >= 2
    return len(record.get("showdown", {})) >= 2


def _winner(record: dict) -> str:
    payoffs = record["payoffs"]
    return record["players"][max(range(len(payoffs)), key=lambda i: payoffs[i])]


class TemplateCommentator:
    """Free, deterministic play-by-play. No model, always available."""

    name = "template"

    def narrate(self, record: dict, memory: TableMemory | None = None) -> list[str]:
        players, actions, board = record["players"], record["actions"], record["board"]
        payoffs, showdown = record["payoffs"], record["showdown"]
        lines: list[str] = []

        raises = [e for e in actions if e["action"]["type"] == "raise"]
        if raises:
            first = raises[0]
            lines.append(f'{first["name"]} comes out firing, raising to {first["action"]["amount"]}.')
        else:
            lines.append("A quiet one, checked around before the flop.")

        reached = {e["street"] for e in actions}
        if "river" in reached:
            lines.append(f'It goes all the way to the river: {" ".join(board)}.')
        elif "turn" in reached:
            lines.append(f'They see a turn: {" ".join(board[:4])}.')
        elif "flop" in reached:
            lines.append(f'The flop comes {" ".join(board[:3])}.')

        winner = _winner(record)
        net = payoffs[players.index(winner)]
        if _contested(record):
            hand = " ".join(showdown.get(winner, [])) or "the winner"
            lines.append(f'{winner} drags it at showdown with {hand}, good for {net:+d}!')
        else:
            lines.append(f'Everyone folds and {winner} takes it down, {net:+d}.')
        return lines


_SYSTEM = (
    "You are a hyped-up poker commentator calling the action live, like a boxing or "
    "sports announcer at the mic. You get a plain summary of one hand. React with real "
    "energy and emotion: build the drama, pop off on the big moments, needle the losers, "
    "hype the winner. Keep it to ONE or TWO short, punchy spoken lines. Talk like a human, "
    "not a report. NEVER cite stats, percentages, VPIP, or jargon. Do not invent cards or "
    "actions beyond the summary. Output only the spoken lines, no preamble."
)


class LLMCommentator:
    """Lively colour commentary from a language model."""

    def __init__(self, client, persona: str = "", name: str = "commentator") -> None:
        self.client = client
        self.persona = persona
        self.name = name

    def narrate(self, record: dict, memory: TableMemory | None = None) -> list[str]:
        # Deliberately no numeric reads: the summary of the action is enough, and stats
        # make the commentary sound robotic.
        brief = summarize_hand(record)
        system = _SYSTEM + (f"\n{self.persona}" if self.persona else "")
        try:
            text = self.client.chat(system, brief, json_mode=False)
        except Exception as e:
            return [f"(commentator went quiet: {e})"]
        lines = [ln.strip(" -*") for ln in text.splitlines() if ln.strip()]
        return lines[:2]  # keep it tight so it stays ahead of the next hand
