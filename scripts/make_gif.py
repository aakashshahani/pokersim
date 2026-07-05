"""Render captured demo output as an animated terminal-style GIF.

Not a screen recording: it draws the text onto frames (dark terminal theme, monospace,
light keyword colouring) and reveals it line by line, like a session playing out. Good
enough for a README demo without any screen-capture tooling.

    python scripts/sitngo.py --stack 300 --seed 4 tag lag passive maniac fish > out.txt
    python scripts/make_gif.py out.txt docs/demo.gif --title "python scripts/sitngo.py ..."
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

BG = (13, 17, 23)          # GitHub dark
FG = (201, 209, 217)
DIM = (110, 118, 129)
GREEN = (63, 185, 80)
YELLOW = (210, 168, 60)
CYAN = (57, 197, 207)
RED = (248, 120, 100)
PAD = 22
LINE_SPACING = 8


def _font(size: int = 20) -> ImageFont.FreeTypeFont:
    for path in ("C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _color(line: str):
    low = line.lower()
    if "winner" in low:
        return GREEN
    if "busts out" in low or "fold" in low:
        return YELLOW
    if line.startswith("$"):
        return GREEN
    if line.startswith("--") or "hand #" in low or "player" in low and "bb/100" in low:
        return CYAN
    if line.strip().startswith("|"):
        return YELLOW
    if "+/-" in line or "bb/100" in low:
        return FG
    return FG


def render(lines: list[str], out: Path, title: str | None = None) -> None:
    font = _font(20)
    if title:
        lines = [f"$ {title}", ""] + lines
    lines = [ln.rstrip("\n") for ln in lines]

    ascent, descent = font.getmetrics()
    lh = ascent + descent + LINE_SPACING
    char_w = font.getbbox("M")[2]
    width = PAD * 2 + max((len(ln) for ln in lines), default=20) * char_w
    top_bar = 34
    height = top_bar + PAD * 2 + len(lines) * lh

    def frame(n_visible: int) -> Image.Image:
        img = Image.new("RGB", (width, height), BG)
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, width, top_bar], fill=(22, 27, 34))
        for i, c in enumerate((RED, YELLOW, GREEN)):
            d.ellipse([PAD + i * 22 - 6, 11, PAD + i * 22 + 6, 23], fill=c)
        y = top_bar + PAD
        for ln in lines[:n_visible]:
            d.text((PAD, y), ln, font=font, fill=_color(ln))
            y += lh
        return img

    frames = [frame(i) for i in range(1, len(lines) + 1)]
    # Hold the completed screen at the end.
    frames += [frames[-1]] * 12
    durations = [180] * (len(lines)) + [200] * 12
    durations[-1] = 3000

    frames[0].save(
        out, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )
    print(f"wrote {out}  ({width}x{height}, {len(frames)} frames)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", help="text file of captured demo output")
    ap.add_argument("output", help="path to write the .gif")
    ap.add_argument("--title", help="command line to show as the first prompt line")
    ap.add_argument("--max-lines", type=int, default=24)
    args = ap.parse_args()

    lines = Path(args.input).read_text(encoding="utf-8").splitlines()[: args.max_lines]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    render(lines, out, title=args.title)


if __name__ == "__main__":
    main()
