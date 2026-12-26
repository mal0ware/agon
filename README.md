<div align="center">

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/hero-dark.svg">
  <img src="assets/hero-light.svg" alt="Agon. Does a debate between AI agents beat a simple vote? A chart of debate minus a vote of six in accuracy points with 95% intervals: gemma +2.8, qwen +1.2 and the mixed pair +1.0 with two-line answers, gemma +2.0 and qwen +4.8 with five-line answers. Holm-corrected p-values run from 0.12 to 1.00." width="100%">
</picture>

[![CI](https://github.com/mal0ware/agon/actions/workflows/ci.yml/badge.svg)](https://github.com/mal0ware/agon/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-c23b22)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](pyproject.toml)
[![Tests: 63](https://img.shields.io/badge/tests-63-2a3240)](#how-it-is-tested)
[![Replay: no GPU needed](https://img.shields.io/badge/replay-no%20GPU%20needed-1f6f8b)](docs/reproduce.md)
[![Status: research code](https://img.shields.io/badge/status-research%20code-b7791f)](#limits)

[Result](#the-result) &nbsp;·&nbsp; [Run it](#run-it) &nbsp;·&nbsp; [How it works](#how-it-works) &nbsp;·&nbsp; [Reproduce](#reproduce) &nbsp;·&nbsp; [Limits](#limits) &nbsp;·&nbsp; [Docs](#documentation)

</div>

I measured it. I gave two small local models 250 true-or-false claims about fresh SEC filings. A two-round debate of three agents went up against a majority vote of six answers, on the same budget of generated tokens.

Mostly, no. With two-line answers the debate scored 1.0 to 2.8 points higher, and none of those gaps survives a multiple-testing correction. Room to work mattered far more. Five lines of working in place of two added 16 to 24 points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/meters-dark.svg">
  <img src="assets/meters-light.svg" alt="Agon at a glance: 250 claims, 14,500 logged model calls, 4.3 hours of model time on one RTX 3080, 63 tests, and a smallest Holm p-value of 0.20 for debate against a vote with two-line answers." width="100%">
</picture>

State of this repo (2026-12-24): finished experiment. CI is green on `main`, and every table and figure rebuilds from the committed logs without a GPU. A rerun with real models needs Ollama and will not be byte-identical.

## The result

| accuracy | qwen2.5 7B | gemma4 e4b |
|---|---|---|
| one answer, two lines | 66.4% | 78.4% |
| one answer, five lines | 82.4% | 95.6% |
| vote of six, five lines | 86.8% | 95.6% |
| debate, five lines | 91.6% | 97.6% |

I added the five-line systems after seeing the first results. There, qwen's debate finished 4.8 points above its vote (Holm p 0.12, so I don't call it settled). Its second round added 6.0 points over its first, and that gain does survive the correction within the follow-up.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/length-dark.svg">
  <img src="assets/length-light.svg" alt="For each of two models, the accuracy of one answer, a vote of six and a debate with two-line answers and with five-line answers. Gemma goes from 78.4, 77.2 and 80.0 percent to 95.6, 95.6 and 97.6. Qwen goes from 66.4, 66.4 and 67.6 to 82.4, 86.8 and 91.6." width="100%">
</picture>

The figure above uses the same claims and the same systems. Only the allowed answer length changed.

![Accuracy of each system with 95% intervals, for each model and for the two mixed](results/fig_headline.png)

The vote of six has one more weakness. Six voters can split three to three, and the protocol scores a split with cancelling confidences as wrong. A debate of three agents cannot tie. Scoring those questions as half right takes gemma's two-line gap from +2.8 to +1.4 points.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/ties-dark.svg">
  <img src="assets/ties-light.svg" alt="For five set-ups, the gap of debate over the vote of six when a vote with no verdict is scored wrong, and when it is scored half right. The gaps are +2.8 to +1.4, +1.2 to 0.0, +1.0 to -1.0, +2.0 to +0.6 and +4.8 to +3.8 points." width="100%">
</picture>

The full tables, the judge panel, the lean towards TRUE, the recall control, calibration and cost are in [`docs/results.md`](docs/results.md).

## Run it

No GPU or model needed. With Git and [uv](https://docs.astral.sh/uv/) (`uv sync` downloads Python 3.12 if you lack it):

```
git clone https://github.com/mal0ware/agon.git
cd agon
uv sync
uv run python scripts/reproduce.py
```

That replays all 14,500 logged model calls and rebuilds every table and figure.

## The question

Multi-agent debate is a popular design for AI trading systems. I could not find a head-to-head test of it against a single model on finance tasks at the same cost. General studies say debate does not reliably win. This repository tests it on a task with checkable answers. Every model runs locally through Ollama on one RTX 3080, and nothing was paid for.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/flow-dark.svg">
  <img src="assets/flow-light.svg" alt="One true-or-false claim goes to two systems. The vote of six asks six independent answers and takes the majority, or gives no verdict on a tie. The debate asks three agents, lets them read each other, asks again, and takes the majority of the second round. Both get 768 generated tokens per question." width="100%">
</picture>

- A question set: 250 true-or-false claims, one per filing, each about numbers in that filing's income statement and balance sheet for the quarter ended 30 September 2026. Half are true. The threshold in each claim sits 1%, 2% or 4% from the real value, so the model has to do the sum.
- Systems, each run on each model:
  - `single`: one greedy answer.
  - `vote of 5` and `vote of 6`: independent sampled answers and a majority vote.
  - `bull, bear, judge`: one agent told to argue the claim is true, one told to argue it is false, and a judge who reads both.
  - `debate`: three agents answer, read each other's answers, and answer again. Majority of the second round.
  - `single, long`: one greedy answer with five lines of working allowed and twice the token cap. Added after the first results.
  - `vote of 6, long` and `debate, long`: the vote and the debate with five-line answers and twice the cap. The follow-up run.
- A mixed set-up that puts both models in the same vote, debate or judge panel. It was only run with two-line answers.
- A token ledger. The vote of 6, the judge panel and the debate each get 768 generated tokens per question; the long vote and the long debate get 1,536. A call that would break the budget raises an error.
- Accuracy, Brier score, calibration error and token counts for every system, with paired comparisons.

The debate's first round is the same three calls as the first three samples of the vote, with the same seeds. So debate against the vote of 6 compares two ways to spend the second half of the budget: let three agents read each other and answer again, or draw three more independent answers. The long versions keep that pairing.

## Reproduce

```
uv run python scripts/reproduce.py          # replay the logged run and rebuild every table and figure
uv run python scripts/reproduce.py --fast   # also run the whole pipeline against a fake model
```

Neither command needs a GPU, a model or the network. The first one reads every prompt and response from `logs/`, runs each system again with a backend that can only return logged responses, writes `results/outcomes.csv`, and rebuilds the tables and figures from it. A call missing from the logs stops it with an error. CI checks that the rebuilt tables match the committed ones.

Output of the replay and the tests from a fresh clone on Windows, 16 December 2026, with the local folder path shortened to `<repo>`:

```
$ uv run python scripts/reproduce.py
[00:09:17] rebuilt outcomes.csv from logs/: 7750 rows, no model calls
[00:09:22] rebuilt 7 tables and 3 figures in <repo>\results
$ uv run pytest
...........................................................              [100%]
63 passed in 44.80s
```

To run the models again:

```
ollama pull qwen2.5:7b-instruct
ollama pull gemma4:e4b-it-q4_K_M
uv run python scripts/fetch_data.py
uv run python scripts/reproduce.py --run-models
```

That overwrites `results/` and `logs/`. The SEC adds filings to the source files over time, so a later download draws a different set of 250. A download on 16 December 2026 had 2,243 qualifying filings against 2,207 for the committed run, and the 250 drawn from it shared only 5 questions with the committed ones. A rerun on the models is therefore a new sample, and `--run-models` has no option to reuse the old questions. `logs/questions.json.gz` holds the questions this run used, with the tables the models were shown. `docs/reproduce.md` has more detail.

## Sources

- Xiao, Sun, Luo and Wang, "TradingAgents: Multi-Agents LLM Financial Trading Framework", arXiv 2412.20138, 2024
- Smit et al., "Should we be going MAD? A Look at Multi-Agent Debate Strategies for LLMs", arXiv 2311.17371
- Zhang et al., "Stop Overvaluing Multi-Agent Debate", arXiv 2502.08788
- Du et al., "Improving Factuality and Reasoning in Language Models through Multiagent Debate", arXiv 2305.14325, for the debate procedure

In brief: the result agrees with Smit et al. and Zhang et al. that debate does not reliably beat simpler baselines at the same cost. It does not reproduce Zhang et al.'s finding that mixing models helps debate. It says nothing about TradingAgents' trading results, which were not tested. `PAPER.md` has the protocol, the formulas, the full comparison and every variant tried.

## Data

Public company filings, through the SEC's XBRL frames API at `data.sec.gov`. It is free, needs no key or account, and the data is US government work. `scripts/fetch_data.py` downloads about 23 MB into `data/`, which git ignores.

Every filing is for the quarter ended 30 September 2026 and was filed in October or November 2026. The qwen model dates from 2024. I do not know gemma4's training cutoff, which is why the closed-book control is there.

`logs/` holds every prompt and response from the run, gzipped, one file per model: 14,500 calls in about 2 MB. Each prompt includes the filing table the model saw, about 20 numbers from one filing. `logs/questions.json.gz` has the 250 questions with their tables, and `logs/pilot_a/` and `logs/pilot_b/` have the two pilots. The logs hold the model name, prompt, decoding settings, response, token counts and time per call, and nothing about the machine. Some company names in the source contain a non-breaking space; the prompts keep it, and `results/questions.csv` writes a plain space.

## How it is tested

63 tests, none of which need a GPU or model weights.

- The harness runs end to end against a fake model with known behaviour. A fake with 70% accuracy produces the vote accuracy the binomial formula predicts.
- Token budgets are enforced. A system that asks for more than its budget is stopped, and so is a backend that returns more tokens than its cap.
- The committed logs rebuild the committed `outcomes.csv` byte for byte. A log record whose request does not match its stored hash is refused, and a call missing from the logs raises an error.
- Scoring is deterministic for a fixed set of responses. Building the report twice gives identical tables.
- The Wilson interval, Brier score, calibration error, McNemar test, sign-flip test and Holm correction are checked against closed forms and hand-worked values.
- Every generated claim is re-evaluated from the table by a separate function and must match its stored truth.

CI runs ruff, mypy, the tests and the fast reproduce on a CPU runner, replays the logs, and checks that the committed tables rebuild unchanged.

## Layout

```
src/agon/              the code
tests/                 maths tests first
scripts/reproduce.py   one command rebuilds every figure and table
scripts/fetch_data.py  downloads public data into data/ (never committed)
logs/                  every prompt and response, gzipped
results/               committed figures and small tables
docs/                  results in full, reproduce guide, code map, release notes
assets/                the README figures, drawn from results/*.csv
tools/                tools/figures.py draws them (needs four font files, see its header)
PAPER.md               citations, protocol, formulas, comparison with the sources
```

The model sits behind a one-method interface in `src/agon/backends.py`. Only the local backend, the fake and the log replay are included. The local one refuses any host that is not this machine.

## Limits

- The models are qwen2.5 7B and gemma4 e4b at 4-bit quantisation. A stronger model would likely get nearly all of these claims right alone, which leaves no room to measure anything. Gemma already reaches 95.6% to 98.0% with five-line answers. Nothing here says how debate behaves between frontier models.
- The long single answer and the long vote and debate were added after I saw the first results. The follow-up design is in `PAPER.md`, committed in `4a96a5f` before the follow-up ran. The tie check and the TRUE-lean tables were added after the results were read and are not corrected for multiple testing.
- The tie rule matters. A 3-to-3 vote of six with confidences that cancel is scored wrong, by a rule fixed before the first run. It decides 5 to 10 questions per vote of six, which is as large as most of the gaps between systems.
- One prompt wording per system, one seed, one run. One instruction moved accuracy by 16 points, so other wordings could move the rest.
- 250 questions, one per filing. Intervals on the paired differences for debate against the vote are about 2 to 4 points either side. Across all the comparisons they run from 0.6 to 7.6 points either side, and the judge panel rows are about 5 to 8. A real effect smaller than that would not show.
- The mixed line-ups were only run with two-line answers.
- The task is arithmetic on a table of about 20 numbers. Questions with checkable answers are easier than real investment judgement. A win here would not show that debate picks better stocks, and a loss does not show that it picks worse ones.
- The bull and the bear are assigned a side on a claim that has a right answer. In the pilot log I saw a bull do the sum and concede that the claim was false. That is a weaker version of a bull and bear debate than the one in TradingAgents.
- The judge panel with gemma hit its token cap on 44 of 750 calls, and 8 rulings could not be read and were scored wrong. Its 92.4% would be a little higher with more room.
- The recall control shows the models cannot answer without the table. The thresholds are also my own, so the claims exist nowhere else. I could not check what gemma4 was trained on.
- Truth is computed from the tagged values shown to the model. I did not compare those with the printed filings. A tagging error would change what the claim is about, not whether it is scored correctly.
- The same seed gave the same output in a spot check. I did not run the models twice to confirm that every response repeats. The replay from `logs/` is exact; a rerun on the models may not be.
- The GPU was shared with other work during parts of both runs, so the per-call times in the logs vary widely and are not a clean benchmark. `results/run_info.md` gives the totals: 14,500 calls, 4.3 hours of model time.
- Results belong to the models tested on the dates tested, 23 and 24 November 2026.
- This is research code. It is not investment advice and it does not trade.

Agon is the Greek word for a contest held in front of judges.

Made by Mal0ss. More at [mal0ss.com](https://mal0ss.com).

## Documentation

- [`docs/results.md`](docs/results.md): every table and figure, with the findings in full.
- [`docs/reproduce.md`](docs/reproduce.md): replay the logged run, run without a model, or run the models again.
- [`docs/code.md`](docs/code.md): the steps of one run and what each module holds.
- [`docs/release-notes-v0.1.0.md`](docs/release-notes-v0.1.0.md): notes for the first release.
- [`PAPER.md`](PAPER.md): protocol, formulas, the comparison with the sources and every variant tried.

Agon is the Greek word for a contest held in front of judges.

Made by Mal0ss. More at [mal0ss.com](https://mal0ss.com).

## Licence

MIT. See `LICENSE`.
