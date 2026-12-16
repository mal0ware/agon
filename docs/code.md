# Code map

One run goes through these steps.

1. `scripts/fetch_data.py` downloads SEC XBRL frames into `data/`.
2. `filings.py` joins the frames into one small table per filing.
3. `questions.py` turns each table into one true-or-false claim and computes its truth.
4. `systems.py` defines each system. A system yields batches of requests and returns an outcome.
5. `runner.py` executes the requests stage by stage, so each model is loaded a few times instead of once per call. Identical requests run once and are charged to every system that uses them.
6. `report.py` turns `results/outcomes.csv` into the tables and figures.

| module | what it holds |
|---|---|
| `src/agon/backends.py` | the backend interface, the local Ollama backend and the fake |
| `src/agon/budget.py` | the token ledger |
| `src/agon/prompts.py` | every prompt |
| `src/agon/parsing.py` | reading a verdict and a confidence from a reply |
| `src/agon/replay.py` | writing the committed logs and rebuilding outcomes from them |
| `src/agon/scoring.py` | intervals, Brier score, calibration error and paired tests |

To test another model source, write a class with the `complete` method of `Backend` in `backends.py`. Protocol, formulas and sources are in [`PAPER.md`](../PAPER.md). Setup and reproduction are in [`reproduce.md`](reproduce.md).
