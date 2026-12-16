# v0.1.0

First tagged version: a test of multi-agent debate against a majority vote on 250 true-or-false claims about SEC filings, with qwen2.5 7B and gemma4 e4b running locally.

## Results

With two-line answers, debate scored 1.0 to 2.8 points above a vote of six at the same generated-token budget. None of those differences survives the Holm correction. With five-line answers debate was ahead by 2.0 points for gemma and 4.8 for qwen, also not significant after correction. Answer length mattered most: five lines of working instead of two added 16 to 24 points.

## Contents

The harness, the question builder, the logs of both runs and both pilots, the tables and figures, and `PAPER.md`. `uv run python scripts/reproduce.py` rebuilds the results from the logs without a model.

## Known limits

Two small quantised models, one task, one prompt wording per system. A rerun from a fresh SEC download draws different questions. See the Limits section of the README.
