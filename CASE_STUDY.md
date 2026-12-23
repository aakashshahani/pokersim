# pokersim: case study

Live table: https://pokersim-ai.vercel.app (the Python engine runs in the browser under Pyodide). Code: this repository.

## The question it answers

When you put LLM agents in a game with hidden information, which ones actually play well, and is a difference between two agents real or just luck? Poker is swingy enough that a few hundred hands can make a bad player look good, so the platform's job is to make agent comparisons trustworthy: correct rules, no information leaks, and results with error bars.

## One technical tradeoff: the model decides, code computes

The LLM agents choose actions, read opponents and talk at the table, but they do not do arithmetic. Equity (a Monte Carlo simulation) and pot odds are deterministic tools; the plain agent gets the numbers in its prompt, and the ReAct agent decides which tools to call and chains them.

What that buys: every number an agent acts on is exact, and a bad decision can be traced to strategy rather than to a model guessing a probability.

What it costs: the ReAct agent makes more model calls per decision (one per tool step), so each hand takes longer and uses more of a rate-limited quota. The platform tracks the effect of rate limits instead of hiding it (below).

## Where the model sits, and what code decides

- **Legality.** Every action a model returns is validated and clamped to a legal move (`_legalize` in `agents/llm_agent.py` and `agents/react.py`), so a model can never break the game.
- **What each seat sees.** Each seat gets only its own cards plus the board; tests check no view leaks an opponent's hole cards, and the commentator works only from public records.
- **Whether a run counts.** Each LLM seat tracks its legal-action rate. Under 90% means too many moves were forced fallbacks, because the model could not be reached or answered badly (counted separately), and the evaluation marks the run untrustworthy instead of reporting it (`evaluation.py`).
- **The score.** bb/100 with 95% confidence intervals (Student's t, because matches with a language model are short), duplicate-hand variance reduction (every deck replayed with seats rotated), and an Elo ladder.

## Measured results

| What | Result | How |
|---|---|---|
| Elo ladder, 8 equity-bot settings, 1,200 hands | ratings from 1617 (The Nit) to 1406 (The Calling Station); Elo and net chips disagree, and both are shown | `python scripts/elo.py --hands 1200 ...` (seed 0, command in the README) |
| Second environment: sealed-bid auction | second-price: the truthful bidder wins (+10.8 per round); first-price: shaders win and the truthful bidder nets exactly 0.00, matching auction theory | `pokersim/envs/auction.py` |
| Tool-calling against numbers in the prompt, gemma2:2b, 60 decks x 3 seats | -1050 bb/100 for tools, 95% interval -1706 to -393: worse, and 2.2 times slower | `scripts/tools_vs_prompt.py --report --out docs/tools_vs_prompt_2.jsonl` |
| Tests | 170 passing, 93% coverage, CI on Python 3.11 and 3.12 | `pytest -q` |
| Cost | $0: the LLM client talks to any OpenAI-compatible endpoint, so local Ollama models run every experiment | design |

## Not measured

- Frontier models against each other (GPT, Claude, Gemini). Deliberately out of scope: a fair comparison needs thousands of hands per pair, which free-tier quotas cannot run. LLM seats are a live, qualitative showcase.
- Whether tool-calling beats numbers in the prompt on a stronger model. On gemma2:2b it was worse.
- Play against a real solver. The equity bot is a disciplined baseline, not game-theory optimal.

## Limits

Deep stacks reset every hand make bb/100 numbers look large; compare them only within the same settings. The auction is a second environment to show the evaluation generalizes, not a study of auctions.
