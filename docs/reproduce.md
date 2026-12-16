# Reproducing the results

## What you need

Git and [uv](https://docs.astral.sh/uv/). The project requires Python 3.12, and `uv sync` downloads it if it is missing. The replay needs no GPU, no model and, once the packages are installed, no network.

```
git clone https://github.com/mal0ware/agon.git
cd agon
uv sync
```

## Replay the logged run

```
uv run python scripts/reproduce.py
git status --short
```

This reads the 14,500 logged calls in `logs/`, runs every system again against them, writes `results/outcomes.csv` with 7,750 rows, and rebuilds the tables and figures. On the Windows machine used for the run, `git status --short` then printed nothing. CI checks the CSV and Markdown tables on Linux. It does not compare the PNG files.

## Run the pipeline without a model

```
uv run python scripts/reproduce.py --fast
```

A fake backend answers 60 made-up filings. Its accuracies come from the fake and say nothing about any model. Output goes to `runs/fast/`, which git ignores.

## Checks

```
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
```

## Run the models again

This needs [Ollama](https://ollama.com), both models and several hours on a GPU. The committed run took 4.3 hours of model time on an RTX 3080 with 10 GB.

```
ollama pull qwen2.5:7b-instruct
ollama pull gemma4:e4b-it-q4_K_M
uv run python scripts/fetch_data.py
uv run python scripts/reproduce.py --run-models
```

It overwrites `results/` and `logs/`, so use a separate branch or clone. Two things will differ from the committed run.

The questions change. The SEC keeps adding filings to the source files. A download on 16 December 2026 had 2,243 qualifying filings against 2,207 for the committed run, and only 5 of the 250 questions drawn from it were among the committed ones.

The model files may change. `results/run_info.md` records the digests of the two models used, which `ollama list` lets you compare.

The model run itself was not repeated on 16 December 2026. The download and the question building were.

## The pilots

`logs/pilot_a/` and `logs/pilot_b/` hold the prompts and responses of the two pilots. Their question files are not committed and no script replays them, so the pilot accuracies in `PAPER.md` section 5 cannot be rebuilt with one command.
