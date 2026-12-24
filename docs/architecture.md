# Architecture

```
SEC XBRL frames -> filings.py -> questions.py -> systems.py <-> runner.py <-> backends.py
                                                                   |
                                                                call log
                                                                   |
                                          replay.py -> outcomes.csv -> report.py -> results/
```

A system (`systems.py`) is a generator. It yields a batch of model requests and receives the replies, and it never calls a model itself. That gives `runner.py` control of the order: it runs one stage across all questions at a time, so each model is loaded a few times and identical requests run once. Every system is charged for the calls it uses on its own token ledger (`budget.py`).

The call log doubles as the checkpoint of a run and as the committed record. `replay.py` rebuilds every outcome from it with no model, which is what CI and `scripts/reproduce.py` do.

The module list is in [code.md](code.md). The protocol and formulas are in [PAPER.md](../PAPER.md).
