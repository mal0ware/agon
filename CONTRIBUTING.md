# Contributing

Issues and pull requests are welcome. For anything larger than a small fix, open an issue first so we can agree on the approach.

## Setup

```bash
uv sync
```

## Checks

CI runs these, so run them before you open a pull request.

```bash
uv run ruff check
uv run ruff format --check
uv run mypy
uv run pytest
uv run python scripts/reproduce.py --fast
git diff --exit-code -- results/*.csv results/*.md
```

## What a change needs

- A test.
- The committed logs in `logs/` are the record of the runs and are not edited.
- A change that moves a number in `results/` says so and why. A new comparison added after seeing results is labelled that way.


Contributions are released under the licence in [LICENSE](LICENSE).
