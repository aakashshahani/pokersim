# pokersim: notes for AI coding agents

A multi-agent poker platform: deterministic engine (`pokersim/engine.py`, on `pokerkit`), seats (`pokersim/agents/`), evaluation (`evaluation.py`, `elo.py`), a second environment (`envs/auction.py`) and a web table that also runs in the browser under Pyodide. See `README.md` and `CASE_STUDY.md`.

## Rules the code and tests enforce (do not weaken them)

- **No seat sees another seat's hole cards.** A `SeatView` holds the seat's own cards plus public state; the commentator and coach read public records only. Any new field on a view needs a leak test.
- **Models never do the math.** Equity and pot odds come from the deterministic tools; do not ask a model to estimate them.
- **Every model action is legalized.** LLM output goes through `_legalize` before the engine sees it; the engine must never receive an illegal action.
- **Chips are conserved** across every hand, including side pots.
- **Untrustworthy runs are flagged, not reported.** A seat under 90% legal actions was forced into fallbacks (`n_network_failures` counts the ones where the model was never reached); evaluation marks it, and results must say so.
- **Results are reproducible.** Scripts take a seed; keep duplicate-hand variance reduction on by default.
- **Free to run.** No code path may require a paid API; LLM seats use any OpenAI-compatible endpoint (local Ollama by default).

## Commands

```bash
pip install -e ".[web,dev]"
pytest -q                                   # 170 tests, no network
python scripts/evaluate.py --base-hands 300 tag lag passive maniac
python scripts/build_site.py                # the Pyodide site in site_dist/
```
