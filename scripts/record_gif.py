"""Record an animated GIF of the live web table by capturing frames with Playwright.

    python scripts/serve.py                 # server running on :8000
    python scripts/record_gif.py --out docs/table.gif

Needs: playwright (+ chromium) and pillow.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

from PIL import Image
from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--out", default="docs/table.gif")
    ap.add_argument("--frames", type=int, default=22)
    ap.add_argument("--interval", type=int, default=650, help="ms between captured frames")
    ap.add_argument("--width", type=int, default=980)
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1440, "height": 810})
        page.goto(args.url, wait_until="networkidle")
        page.wait_for_selector("#pgrid .pcard.sel")
        page.fill("#delay", "0.6")          # brisk so a lot happens on screen
        page.click("#go")
        page.wait_for_timeout(1200)         # let the first hand deal in

        frames = []
        for _ in range(args.frames):
            png = page.screenshot()
            frames.append(Image.open(io.BytesIO(png)).convert("RGB"))
            page.wait_for_timeout(args.interval)
        browser.close()

    h = int(args.width * frames[0].height / frames[0].width)
    frames = [f.resize((args.width, h), Image.LANCZOS) for f in frames]
    # Quantize every frame to one shared 128-colour palette, which shrinks the GIF a lot.
    palette = frames[0].quantize(colors=128)
    frames = [f.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG) for f in frames]
    durations = [args.interval] * len(frames)
    durations[-1] = 2000                # hold the last frame a beat, then loop
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations,
                   loop=0, optimize=True)
    kb = out.stat().st_size / 1024
    print(f"wrote {out}  ({args.width}x{h}, {len(frames)} frames, {kb:.0f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
