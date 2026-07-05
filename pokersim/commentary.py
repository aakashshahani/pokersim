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
        lines.append(f"Showdown: {shown}")
    win = _winner(record)
    lines.append(f"Result: {win} nets {record['payoffs'][players.index(win)]:+d}")
    return "\n".join(lines)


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
        if len(showdown) >= 2:
            hand = " ".join(showdown.get(winner, [])) or "the winner"
            lines.append(f'At showdown {winner} takes it with {hand} (net {net:+d}).')
        else:
            lines.append(f'{winner} scoops it uncontested (net {net:+d}).')

        if memory is not None:
            read = memory.read(winner)
            if "not enough" not in read:
                lines.append(f'The book on {winner}: {read.split(":", 1)[1].strip()}.')
        return lines


_SYSTEM = (
    "You are an energetic, witty poker commentator calling the action live, like a "
    "sportscaster. You are given a factual summary of one hand plus scouting reads on "
    "the players. Deliver 2 to 3 punchy lines of colour commentary: name the drama, "
    "call out reads and patterns, and react to the result. Do not invent cards or "
    "actions beyond the summary. Output plain text lines only, no preamble."
)


class LLMCommentator:
    """Lively colour commentary from a language model."""

    def __init__(self, client, persona: str = "", name: str = "commentator") -> None:
        self.client = client
        self.persona = persona
        self.name = name

    def narrate(self, record: dict, memory: TableMemory | None = None) -> list[str]:
        brief = summarize_hand(record)
        if memory is not None:
            reads = "\n".join(
                memory.read(p) for p in record["players"]
            )
            brief += "\n\nReads:\n" + reads
        system = _SYSTEM + (f"\n{self.persona}" if self.persona else "")
        try:
            text = self.client.chat(system, brief, json_mode=False)
        except Exception as e:
            return [f"(commentator went quiet: {e})"]
        return [ln.strip(" -") for ln in text.splitlines() if ln.strip()]
