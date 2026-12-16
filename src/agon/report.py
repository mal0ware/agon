"""Turn per-question outcomes into the committed tables and figures.

The input is ``outcomes.csv``: one row per question, configuration and system,
with the verdict, the probability, the truth and the token counts. It holds no
prompt or response text. Everything here is deterministic.
"""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from agon.questions import Question
from agon.runner import JobKey
from agon.scoring import (
    bootstrap_ece,
    bootstrap_mean,
    brier,
    holm,
    mcnemar_exact,
    sign_flip_p,
    wilson_interval,
)
from agon.systems import Outcome

OUTCOME_FIELDS = (
    "qid",
    "template",
    "config",
    "system",
    "truth",
    "verdict",
    "p_true",
    "completion_tokens",
    "prompt_tokens",
    "calls",
    "truncated",
    "unparsed",
    "budget",
)
QUESTION_FIELDS = ("qid", "cik", "company", "accession", "template", "margin", "truth", "claim")

# Systems shown in the headline, in order. Mixed variants are averaged into these names.
HEADLINE = ("single", "long", "vote5", "vote6", "judge", "debate", "vote6_long", "debate_long")
SYSTEMS = (
    "closed_book",
    "single",
    "long",
    "vote3",
    "vote5",
    "vote6",
    "judge",
    "debate",
    "vote3_long",
    "vote6_long",
    "debate_long",
)
LABELS = {
    "closed_book": "closed book",
    "single": "single",
    "long": "single, long",
    "vote3": "vote of 3",
    "vote5": "vote of 5",
    "vote6": "vote of 6",
    "judge": "bull, bear, judge",
    "debate": "debate",
    "vote3_long": "vote of 3, long",
    "vote6_long": "vote of 6, long",
    "debate_long": "debate, long",
}
# (first, second, label, family). The primary family was fixed before the run.
# "post hoc" rows involve the long single answer, which was added after the first results.
COMPARISONS = (
    ("debate", "vote6", "debate vs vote of 6 (same budget)", "primary"),
    ("debate", "vote5", "debate vs vote of 5", "secondary"),
    ("debate", "vote3", "debate vs its own first round", "secondary"),
    ("judge", "vote6", "bull, bear, judge vs vote of 6 (same budget)", "secondary"),
    ("judge", "single", "bull, bear, judge vs single", "secondary"),
    ("vote5", "single", "vote of 5 vs single", "secondary"),
    ("long", "single", "single, long vs single", "post hoc"),
    ("judge", "long", "bull, bear, judge vs single, long", "post hoc"),
    ("debate", "long", "debate vs single, long", "post hoc"),
    # The follow-up run: vote and debate with five-line answers, at 12c a question.
    ("debate_long", "vote6_long", "debate, long vs vote of 6, long (same budget)", "follow-up"),
    ("debate_long", "vote3_long", "debate, long vs its own first round", "follow-up"),
    ("vote6_long", "long", "vote of 6, long vs single, long", "follow-up"),
    ("debate_long", "debate", "debate, long vs debate", "follow-up"),
)
FAMILIES = ("primary", "secondary", "post hoc", "follow-up")
BOOT_SEED = 20261123

# Chart colours: one fixed hue per configuration, text in ink colours.
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#6250d6")


def write_outcomes(
    path: Path, questions: Sequence[Question], outcomes: Mapping[JobKey, Outcome]
) -> None:
    """Write the per-question outcome table."""
    by_id = {q.qid: q for q in questions}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(OUTCOME_FIELDS)
        for (qid, config, system), o in outcomes.items():
            q = by_id[qid]
            verdict = "" if o.verdict is None else int(o.verdict)
            writer.writerow(
                [
                    qid,
                    q.template,
                    config,
                    system,
                    int(q.truth),
                    verdict,
                    f"{o.p_true:.4f}",
                    o.completion_tokens,
                    o.prompt_tokens,
                    o.calls,
                    o.truncated,
                    o.unparsed,
                    o.budget,
                ]
            )


def plain_name(name: str) -> str:
    """A company name with the source's non-breaking spaces made plain.

    The SEC data writes some names with a non-breaking space (U+00A0) after a
    comma, as in Matson, Inc. A viewer that reads the CSV as Latin-1 shows that
    space as a stray capital A with a circumflex. The prompts kept the name exactly
    as the source gave it; only this table changes it.
    """
    return " ".join(name.replace(chr(0xA0), " ").split())


def write_questions(path: Path, questions: Sequence[Question]) -> None:
    """Write the published question set: claims and answers, without the tables."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(QUESTION_FIELDS)
        for q in questions:
            writer.writerow(
                [
                    q.qid,
                    q.cik,
                    plain_name(q.company),
                    q.accession,
                    q.template,
                    q.margin,
                    int(q.truth),
                    q.claim,
                ]
            )


def read_outcomes(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Cell:
    """All questions for one configuration and one (possibly averaged) system."""

    def __init__(self) -> None:
        self.score: dict[str, list[float]] = defaultdict(list)
        self.said_true: dict[str, list[float]] = defaultdict(list)
        self.said_false: dict[str, list[float]] = defaultdict(list)
        self.p: dict[str, list[float]] = defaultdict(list)
        self.truth: dict[str, bool] = {}
        self.template: dict[str, str] = {}
        self.completion: list[float] = []
        self.prompt: list[float] = []
        self.calls: list[float] = []
        self.truncated = 0
        self.unparsed = 0
        self.budget = 0
        self.variants: set[str] = set()

    def add(self, row: Mapping[str, str]) -> None:
        qid = row["qid"]
        truth = row["truth"] == "1"
        self.truth[qid] = truth
        self.template[qid] = row["template"]
        self.score[qid].append(float(row["verdict"] != "" and (row["verdict"] == "1") == truth))
        self.said_true[qid].append(float(row["verdict"] == "1"))
        self.said_false[qid].append(float(row["verdict"] == "0"))
        self.p[qid].append(float(row["p_true"]))
        self.completion.append(float(row["completion_tokens"]))
        self.prompt.append(float(row["prompt_tokens"]))
        self.calls.append(float(row["calls"]))
        self.truncated += int(row["truncated"])
        self.unparsed += int(row["unparsed"])
        self.budget = max(self.budget, int(row["budget"]))
        self.variants.add(row["system"])

    @property
    def qids(self) -> list[str]:
        return sorted(self.score)

    def scores(self) -> list[float]:
        """Per-question score: 1 right, 0 wrong, or the mean over averaged variants."""
        return [float(np.mean(self.score[q])) for q in self.qids]

    def no_verdict(self) -> list[float]:
        """Per question: 1 if there was no verdict, or the share over averaged variants."""
        return [
            1.0 - float(np.mean(self.said_true[q])) - float(np.mean(self.said_false[q]))
            for q in self.qids
        ]

    def true_shares(self) -> list[float]:
        """Per question: 1 if the verdict was TRUE, or the share over averaged variants."""
        return [float(np.mean(self.said_true[q])) for q in self.qids]

    def probabilities(self) -> tuple[list[float], list[bool]]:
        """Every (probability, truth) pair, one per variant per question."""
        ps: list[float] = []
        ys: list[bool] = []
        for q in self.qids:
            ps += self.p[q]
            ys += [self.truth[q]] * len(self.p[q])
        return ps, ys


_LINEUP = re.compile(r"_(aba|bab|abb|baa)$")


def base_system(system: str) -> str:
    """``debate_aba`` and ``debate_bab`` both report as ``debate``."""
    return _LINEUP.sub("", system)


def collect(rows: Sequence[Mapping[str, str]]) -> dict[tuple[str, str], Cell]:
    cells: dict[tuple[str, str], Cell] = defaultdict(Cell)
    for row in rows:
        cells[row["config"], base_system(row["system"])].add(row)
    return dict(cells)


def configs_of(cells: Mapping[tuple[str, str], Cell]) -> list[str]:
    names = sorted({config for config, _ in cells})
    return [c for c in names if c != "mixed"] + (["mixed"] if "mixed" in names else [])


def summary_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """Accuracy, calibration and cost for every configuration and system."""
    table: list[dict[str, str]] = []
    for config in configs_of(cells):
        for system in SYSTEMS:
            cell = cells.get((config, system))
            if cell is None:
                continue
            scores = cell.scores()
            n = len(scores)
            acc = float(np.mean(scores))
            if len(cell.variants) == 1:
                lo, hi = wilson_interval(sum(scores), n)
            else:
                _, lo, hi = bootstrap_mean(scores, seed=BOOT_SEED)
            ps, ys = cell.probabilities()
            sq = [(p - float(y)) ** 2 for p, y in zip(ps, ys, strict=True)]
            per_q = np.asarray(sq).reshape(n, -1).mean(axis=1)
            _, b_lo, b_hi = bootstrap_mean(list(per_q), seed=BOOT_SEED)
            e, e_lo, e_hi = bootstrap_ece(ps, ys, seed=BOOT_SEED)
            table.append(
                {
                    "config": config,
                    "system": system,
                    "variants": str(len(cell.variants)),
                    "n": str(n),
                    "accuracy": f"{acc:.3f}",
                    "acc_lo": f"{lo:.3f}",
                    "acc_hi": f"{hi:.3f}",
                    "brier": f"{brier(ps, ys):.3f}",
                    "brier_lo": f"{b_lo:.3f}",
                    "brier_hi": f"{b_hi:.3f}",
                    "ece": f"{e:.3f}",
                    "ece_lo": f"{e_lo:.3f}",
                    "ece_hi": f"{e_hi:.3f}",
                    "budget": str(cell.budget),
                    "completion_tokens": f"{np.mean(cell.completion):.0f}",
                    "prompt_tokens": f"{np.mean(cell.prompt):.0f}",
                    "calls": f"{np.mean(cell.calls):.0f}",
                    "truncated_calls": str(cell.truncated),
                    "unparsed_answers": str(cell.unparsed),
                }
            )
    return table


def comparison_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """Paired accuracy differences on the same questions.

    Each row has a bootstrap interval, a sign-flip permutation p-value, and that
    p-value Holm-adjusted within its family (primary, secondary or post hoc)
    across all configurations.
    """
    table: list[dict[str, str]] = []
    raw: list[float] = []
    for config in configs_of(cells):
        for first, second, label, family in COMPARISONS:
            a, b = cells.get((config, first)), cells.get((config, second))
            if a is None or b is None:
                continue
            sa, sb = np.asarray(a.scores()), np.asarray(b.scores())
            diff, lo, hi = bootstrap_mean(list(sa - sb), seed=BOOT_SEED)
            binary = len(a.variants) == 1 and len(b.variants) == 1
            wins, losses = int(np.sum(sa > sb)), int(np.sum(sa < sb))
            raw.append(sign_flip_p(list(sa - sb), seed=BOOT_SEED))
            table.append(
                {
                    "config": config,
                    "comparison": label,
                    "family": family,
                    "n": str(len(sa)),
                    "difference": f"{diff:+.3f}",
                    "lo": f"{lo:+.3f}",
                    "hi": f"{hi:+.3f}",
                    "first_better": str(wins),
                    "second_better": str(losses),
                    "mcnemar_p": f"{mcnemar_exact(wins, losses):.3f}" if binary else "",
                    "p": f"{raw[-1]:.5f}",
                }
            )
    for family in FAMILIES:
        rows = [i for i, row in enumerate(table) if row["family"] == family]
        for i, adjusted in zip(rows, holm([raw[i] for i in rows]), strict=True):
            table[i]["p_holm"] = f"{adjusted:.5f}"
    return table


def no_verdict_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """The comparisons again, with a question that has no verdict scored as half right.

    A vote of 6 can split 3 to 3 with a mean probability of exactly 0.5, and
    the protocol scores that as wrong. A debate of three agents cannot tie. This
    table shows how much of each difference sits on such questions. It was
    added after the results were read (post hoc) and has no multiple-testing
    adjustment.
    """
    table: list[dict[str, str]] = []
    for config in configs_of(cells):
        for first, second, label, _family in COMPARISONS:
            a, b = cells.get((config, first)), cells.get((config, second))
            if a is None or b is None:
                continue
            na, nb = np.asarray(a.no_verdict()), np.asarray(b.no_verdict())
            sa = np.asarray(a.scores()) + 0.5 * na
            sb = np.asarray(b.scores()) + 0.5 * nb
            diff, lo, hi = bootstrap_mean(list(sa - sb), seed=BOOT_SEED)
            raw = np.asarray(a.scores()) - np.asarray(b.scores())
            table.append(
                {
                    "config": config,
                    "comparison": label,
                    "no_verdict_first": f"{na.sum():.0f}",
                    "no_verdict_second": f"{nb.sum():.0f}",
                    "first_better_where_second_had_none": str(int(np.sum((raw > 0) & (nb > 0)))),
                    "difference": f"{raw.mean():+.3f}",
                    "difference_none_as_half": f"{diff:+.3f}",
                    "lo": f"{lo:+.3f}",
                    "hi": f"{hi:+.3f}",
                    "p": f"{sign_flip_p(list(sa - sb), seed=BOOT_SEED):.5f}",
                }
            )
    return table


def template_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """Accuracy by claim template."""
    table: list[dict[str, str]] = []
    for config in configs_of(cells):
        for system in HEADLINE:
            cell = cells.get((config, system))
            if cell is None:
                continue
            groups: dict[str, list[float]] = defaultdict(list)
            for qid, score in zip(cell.qids, cell.scores(), strict=True):
                groups[cell.template[qid]].append(score)
            row = {"config": config, "system": system}
            for template in sorted(groups):
                row[template] = f"{np.mean(groups[template]):.3f}"
                row[f"n_{template}"] = str(len(groups[template]))
            table.append(row)
    return table


def lean_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """How often each system says TRUE, against a question set that is half true.

    ``said_true`` is the share of questions with a TRUE verdict; questions with
    no verdict count as not TRUE. ``p_vs_half`` is an exact two-sided binomial
    test of TRUE against FALSE verdicts, for systems with a single variant.
    ``acc_true`` and ``acc_false`` are the accuracy on true and on false claims.
    This table was added after the results were first read (post hoc).
    """
    table: list[dict[str, str]] = []
    for config in configs_of(cells):
        for system in SYSTEMS:
            cell = cells.get((config, system))
            if cell is None:
                continue
            shares = cell.true_shares()
            n = len(shares)
            share = float(np.mean(shares))
            single_variant = len(cell.variants) == 1
            if single_variant:
                lo, hi = wilson_interval(sum(shares), n)
                said_false = int(sum(np.mean(cell.said_false[q]) for q in cell.qids))
                p = f"{mcnemar_exact(int(sum(shares)), said_false):.4f}"
            else:
                _, lo, hi = bootstrap_mean(shares, seed=BOOT_SEED)
                p = ""
            scores = dict(zip(cell.qids, cell.scores(), strict=True))
            on_true = [scores[q] for q in cell.qids if cell.truth[q]]
            on_false = [scores[q] for q in cell.qids if not cell.truth[q]]
            no_verdict = sum(
                1.0 - np.mean(cell.said_true[q]) - np.mean(cell.said_false[q]) for q in cell.qids
            )
            table.append(
                {
                    "config": config,
                    "system": system,
                    "n": str(n),
                    "true_claims": str(len(on_true)),
                    "said_true": f"{share:.3f}",
                    "lo": f"{lo:.3f}",
                    "hi": f"{hi:.3f}",
                    "p_vs_half": p,
                    "no_verdict": f"{no_verdict:.0f}",
                    "acc_true": f"{np.mean(on_true):.3f}",
                    "acc_false": f"{np.mean(on_false):.3f}",
                }
            )
    return table


# (short-answer system, five-line system) pairs for the change in the TRUE rate.
LEAN_PAIRS = (("single", "long"), ("vote6", "vote6_long"), ("debate", "debate_long"))


def lean_shift_table(cells: Mapping[tuple[str, str], Cell]) -> list[dict[str, str]]:
    """Paired change in the share of TRUE verdicts from two-line to five-line answers.

    Post hoc, like :func:`lean_table`.
    """
    table: list[dict[str, str]] = []
    for config in configs_of(cells):
        for short_name, long_name in LEAN_PAIRS:
            a, b = cells.get((config, long_name)), cells.get((config, short_name))
            if a is None or b is None:
                continue
            diff = np.asarray(a.true_shares()) - np.asarray(b.true_shares())
            mean, lo, hi = bootstrap_mean(list(diff), seed=BOOT_SEED)
            table.append(
                {
                    "config": config,
                    "short": short_name,
                    "long": long_name,
                    "said_true_short": f"{np.mean(b.true_shares()):.3f}",
                    "said_true_long": f"{np.mean(a.true_shares()):.3f}",
                    "change": f"{mean:+.3f}",
                    "lo": f"{lo:+.3f}",
                    "hi": f"{hi:+.3f}",
                    "p": f"{sign_flip_p(list(diff), seed=BOOT_SEED):.5f}",
                }
            )
    return table


def flow_table(rows: Sequence[Mapping[str, str]]) -> list[dict[str, str]]:
    """What the second debate round did to the first round's majority."""
    verdicts: dict[tuple[str, str, str], bool] = {}
    for row in rows:
        right = row["verdict"] != "" and row["verdict"] == row["truth"]
        verdicts[row["config"], row["system"], row["qid"]] = right
    table: list[dict[str, str]] = []
    pairs = sorted({(c, s) for c, s, _ in verdicts if s.startswith("debate")})
    for config, system in pairs:
        before_name = system.replace("debate", "vote3")
        counts = {"stayed_right": 0, "fixed": 0, "broken": 0, "stayed_wrong": 0}
        for (c, s, qid), after in verdicts.items():
            if (c, s) != (config, system):
                continue
            before = verdicts[c, before_name, qid]
            name = {
                (True, True): "stayed_right",
                (False, True): "fixed",
                (True, False): "broken",
                (False, False): "stayed_wrong",
            }[before, after]
            counts[name] += 1
        table.append({"config": config, "debate": system, **{k: str(v) for k, v in counts.items()}})
    return table


def write_table(path: Path, table: Sequence[Mapping[str, str]]) -> None:
    """Write a table as CSV and as a markdown file next to it."""
    if not table:
        return
    fields = list(table[0])
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    lines = ["| " + " | ".join(fields) + " |", "|" + "---|" * len(fields)]
    lines += ["| " + " | ".join(row.get(f, "") for f in fields) + " |" for row in table]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def short(config: str) -> str:
    """A model tag without its quantisation suffix, for chart titles."""
    return config if config == "mixed" else config.split(":")[0]


def _style(ax: Any) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def figure_headline(path: Path, summary: Sequence[Mapping[str, str]]) -> None:
    """Accuracy of each system with its 95% interval, one panel per configuration."""
    configs = list(dict.fromkeys(row["config"] for row in summary))
    fig, axes = plt.subplots(1, len(configs), figsize=(4.4 * len(configs), 4.0), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, config in zip(np.atleast_1d(axes), configs, strict=True):
        rows = [r for r in summary if r["config"] == config and r["system"] in HEADLINE]
        rows.sort(key=lambda r: HEADLINE.index(r["system"]))
        xs = np.arange(len(rows))
        acc = np.array([float(r["accuracy"]) for r in rows]) * 100
        lo = np.array([float(r["acc_lo"]) for r in rows]) * 100
        hi = np.array([float(r["acc_hi"]) for r in rows]) * 100
        ax.errorbar(
            xs, acc, yerr=[acc - lo, hi - acc], fmt="o", color=SERIES[0], ecolor=SERIES[0],
            elinewidth=2, capsize=0, markersize=7,
        )  # fmt: skip
        for x, a, h in zip(xs, acc, hi, strict=True):
            ax.annotate(f"{a:.0f}", (x, h), xytext=(0, 4), textcoords="offset points",
                        ha="center", fontsize=9, color=INK)  # fmt: skip
        ax.axhline(50, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.set_xticks(xs)
        ticks = [LABELS[r["system"]].replace(", ", ",\n").replace(" of ", "\nof ") for r in rows]
        ax.set_xticklabels(ticks, fontsize=8)
        ax.set_xlim(-0.6, len(rows) - 0.4)
        ax.set_title(f"{short(config)} (n = {rows[0]['n']})", fontsize=10, color=INK, loc="left")
        _style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Accuracy, % of claims (95% interval)", fontsize=9, color=MUTED)
    first.set_ylim(40, 100)
    first.annotate("chance", (-0.5, 50), xytext=(0, 3), textcoords="offset points",
                   fontsize=8, color=MUTED)  # fmt: skip
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_cost(path: Path, summary: Sequence[Mapping[str, str]]) -> None:
    """Accuracy against the generated tokens each system really used."""
    configs = list(dict.fromkeys(row["config"] for row in summary))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    fig.patch.set_facecolor(SURFACE)
    # Four points sit almost on top of each other, so their labels are placed by hand.
    offsets = {
        ("mixed", "vote6"): (6, -10),
        ("mixed", "debate"): (8, -1),
        ("gemma4", "vote6"): (-42, -10),
    }
    for colour, config in zip(SERIES, configs, strict=False):
        rows = [r for r in summary if r["config"] == config and r["system"] != "closed_book"]
        xs = [float(r["completion_tokens"]) for r in rows]
        ys = [float(r["accuracy"]) * 100 for r in rows]
        ax.scatter(xs, ys, s=46, color=colour, label=short(config), edgecolor=SURFACE,
                   linewidth=1.5, zorder=3)  # fmt: skip
        for r, x, y in zip(rows, xs, ys, strict=True):
            offset = offsets.get((short(config), r["system"]), (6, 3))
            ax.annotate(LABELS[r["system"]], (x, y), xytext=offset, textcoords="offset points",
                        fontsize=7.5, color=MUTED)  # fmt: skip
    ax.set_xlabel("Generated tokens per question (mean)", fontsize=9, color=MUTED)
    ax.set_ylabel("Accuracy, % of claims", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    ax.margins(x=0.1)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def figure_calibration(path: Path, cells: Mapping[tuple[str, str], Cell]) -> None:
    """Stated confidence against accuracy, one panel per configuration."""
    configs = configs_of(cells)
    shown = ("single", "vote6", "judge", "debate")
    edges = np.linspace(0.5, 1.0, 6)
    fig, axes = plt.subplots(1, len(configs), figsize=(3.6 * len(configs), 3.8), sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, config in zip(np.atleast_1d(axes), configs, strict=True):
        ax.plot([50, 100], [50, 100], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        for colour, system in zip(SERIES, shown, strict=True):
            cell = cells.get((config, system))
            if cell is None:
                continue
            ps, ys = cell.probabilities()
            p, y = np.asarray(ps), np.asarray(ys, dtype=bool)
            conf = np.maximum(p, 1 - p)
            right = np.where(p == 0.5, False, (p > 0.5) == y)
            index = np.clip(np.digitize(conf, edges[1:-1]), 0, 4)
            xs = [conf[index == b].mean() * 100 for b in range(5) if (index == b).sum() >= 5]
            zs = [right[index == b].mean() * 100 for b in range(5) if (index == b).sum() >= 5]
            ax.plot(xs, zs, marker="o", markersize=5, linewidth=2, color=colour,
                    label=LABELS[system])  # fmt: skip
        ax.set_title(short(config), fontsize=10, color=INK, loc="left")
        ax.set_xlabel("Stated confidence, %", fontsize=9, color=MUTED)
        ax.set_xlim(48, 102)
        _style(ax)
    first = np.atleast_1d(axes)[0]
    first.set_ylabel("Accuracy in the bin, %", fontsize=9, color=MUTED)
    first.set_ylim(0, 102)
    first.legend(frameon=False, fontsize=8, labelcolor=INK, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def write_run_info(path: Path, info: Mapping[str, object]) -> None:
    """Render run_info.json as a short markdown note."""
    lines = ["# Run information", ""]
    for key, value in info.items():
        if isinstance(value, dict):
            lines.append(f"- {key}:")
            lines += [f"  - {k}: {json.dumps(v) if isinstance(v, dict) else v}"
                      for k, v in value.items()]  # fmt: skip
        else:
            lines.append(f"- {key}: {value}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def build_report(results: Path) -> dict[str, list[dict[str, str]]]:
    """Rebuild every table and figure in ``results`` from ``outcomes.csv``."""
    rows = read_outcomes(results / "outcomes.csv")
    cells = collect(rows)
    tables = {
        "summary": summary_table(cells),
        "comparisons": comparison_table(cells),
        "by_template": template_table(cells),
        "debate_flow": flow_table(rows),
        "no_verdict": no_verdict_table(cells),
        "verdict_lean": lean_table(cells),
        "verdict_lean_shift": lean_shift_table(cells),
    }
    for name, table in tables.items():
        write_table(results / name, table)
    figure_headline(results / "fig_headline.png", tables["summary"])
    figure_cost(results / "fig_cost.png", tables["summary"])
    figure_calibration(results / "fig_calibration.png", cells)
    info = results / "run_info.json"
    if info.exists():
        write_run_info(results / "run_info.md", json.loads(info.read_text(encoding="utf-8")))
    return tables
