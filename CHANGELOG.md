# Changelog

Dates and entries come from the commit history.

## Unreleased

- A run that was killed while writing its call log can resume: the half-written last line is dropped and that call runs again. Committed logs and results are unchanged.

## 0.1.0 (2026-11-23 to 2026-12-24)

- Harness, question builder, token budgets, scoring and report, tested against a fake backend.
- Evaluation run on 250 claims with two local models, then the five-line follow-up run.
- Permutation p-values with Holm adjustment, raw logs committed, offline reproduce script.
- Documentation and figures.
