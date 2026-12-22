"""The report of the tools-versus-prompt experiment, on rows whose answer is known."""
from scripts.tools_vs_prompt import interval, report


def _row(arm, deck, net, **kw):
    return {"arm": arm, "model": "m", "deck": deck, "net": net, "seconds": 1.0, "n_decisions": 4,
            "n_fallbacks": 0, "n_network_failures": 0, "n_illegal": 1, "n_tool_calls": 2, **kw}


def test_interval_is_in_bb100_and_uses_student_t():
    mean, half = interval([6, 12])          # chips over 3 hands with a big blind of 2
    assert mean == 150
    assert abs(half - 12.706 * 50) < 1


def test_decks_are_compared_with_each_other_and_only_finished_ones_count():
    rows = []
    for deck, luck in enumerate([-90, 40, 0, 75]):      # the same swings in every arm
        rows += [_row("prompt", deck, luck), _row("tools", deck, luck + 6 + deck % 2), _row("bot", deck, luck)]
    rows.append(_row("prompt", 99, 10_000))             # no partner in the other arms
    text = report(rows)
    assert text.startswith("4 decks x 3 seats = 12 hands")
    assert "Tools minus prompt, same decks: +108 bb/100" in text and "a real difference" in text
    assert "Prompt minus bot, same decks: +0 bb/100 (+0 to +0): no difference" in text
    assert "75% of 16" in text
