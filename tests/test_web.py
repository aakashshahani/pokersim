"""Static checks on the table page: labelled controls, live regions, escaped names."""

from __future__ import annotations

import re
from pathlib import Path

HTML = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")


def test_every_label_names_its_control():
    labels = re.findall(r"<label\b[^>]*>.*?</label>", HTML, re.S)
    assert labels
    for label in labels:
        assert 'for="' in label or "<input" in label, label
    for target in re.findall(r'<label\b[^>]*\bfor="([^"]+)"', HTML):
        assert f'id="{target}"' in HTML, target


def test_the_raise_box_and_live_regions_are_announced():
    assert re.search(r'<input id="raiseAmt"[^>]*aria-label=', HTML)
    assert re.search(r'<div id="feed"[^>]*aria-live="polite"', HTML)
    assert re.search(r'id="turnAdv"[^>]*aria-live="polite"', HTML)


def test_names_from_the_server_are_escaped_before_innerHTML():
    assert "${info.name}<" not in HTML and "${info.blurb}" not in HTML
    assert "${esc(info.name)}" in HTML and "${esc(info.blurb)}" in HTML
    assert "m=esc(m)" in HTML


def test_the_page_says_what_it_is_and_never_seats_more_than_the_engine_takes():
    from pokersim.live import MAX_SEATS

    assert 'id="goWatch"' in HTML and 'id="goPlay"' in HTML
    assert f'?{MAX_SEATS - 1}:{MAX_SEATS};' in HTML
