"""TableChat: the table-talk channel.

Agents can emit a line of banter alongside their action. This module just collects
those lines and lets seats read the recent ones, so the talk becomes a real social
signal the agents can react to (taunts, needling, mind games), not just decoration.

It is public by nature, so nothing here can leak hidden information: agents choose
what to say, the same way real players choose what to reveal at the table.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TableChat:
    lines: list[tuple[str, str]] = field(default_factory=list)  # (speaker_name, text)

    def say(self, speaker: str, text: str) -> None:
        text = (text or "").strip()
        if text:
            self.lines.append((speaker, text))

    def recent(self, k: int = 6) -> list[tuple[str, str]]:
        return self.lines[-k:]

    def recent_text(self, k: int = 6) -> str:
        return "\n".join(f"{name}: \"{text}\"" for name, text in self.recent(k))

    def __len__(self) -> int:
        return len(self.lines)
