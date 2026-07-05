"""Render the live web table in a real browser and screenshot it (Playwright).

    python scripts/serve.py            # in one terminal (or use --port here)
    python scripts/screenshot.py       # captures docs/table.png

Needs: pip install playwright && python -m playwright install chromium
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8010")
    ap.add_argument("--out", default="docs/table.png")
    ap.add_argument("--actions", type=int, default=14, help="how many actions to watch before capturing")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1280, "height": 760})
        page.goto(args.url, wait_until="networkidle")
        # Default personas are preselected; just start it.
        page.wait_for_selector("#pgrid .pcard.sel")
        page.fill("#delay", "0")
        page.click("#go")
        # Wait until a few actions have streamed so cards, pot, and log are populated.
        page.wait_for_function(
            "() => document.querySelectorAll('#feed div').length >= %d" % args.actions,
            timeout=20000,
        )
        page.wait_for_timeout(400)
        page.screenshot(path=str(out))
        browser.close()
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
