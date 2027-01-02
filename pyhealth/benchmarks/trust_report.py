# Author: SpiliosDimakopoulos
# Description: RQ4 main analysis over saved benchmark results (BTY-98).

"""Builds the RQ4 tables from saved ``result.json`` files.

RQ4 (:doc:`/research/rq4_trustworthy_benchmarks`) asks whether model rankings
hold up under criteria other than AUROC, how many gaps between models are
significant, and how much of each task a trivial baseline already solves.
:func:`trust_report` answers them from the aggregate results of
:class:`~pyhealth.benchmarks.ModelBenchmark`; it reads no patient data and trains
nothing. The gaps need the predictions, so :func:`paired_gaps` computes their
intervals right after a run.
"""

import json
import math
from collections.abc import Mapping, Sequence
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from pyhealth.metrics.bootstrap import paired_bootstrap_diff

from .robustness import _average_ranks, _is_higher_better, kendall_tau_b

TRUST_CRITERIA = ("pr_auc", "ECE", "brier", "roc_auc__mask_50pct")
"""Default criteria whose rankings are compared with the primary metric's."""


def load_results(results_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Reads every ``<dataset>/<task>/<model>/result.json`` under a folder.

    Args:
        results_dir: Folder such as ``leaderboard/research/rq4``.

    Returns:
        ``{"<dataset>/<task>": {model id: parsed result.json}}``.

    Examples:
        >>> load_results(Path("no_such_folder"))
        {}
    """
    results: dict[str, dict[str, dict[str, Any]]] = {}
    for path in sorted(Path(results_dir).glob("*/*/*/result.json")):
        dataset, task, model = path.parts[-4:-1]
        with open(path, encoding="utf-8") as f:
            results.setdefault(f"{dataset}/{task}", {})[model] = json.load(f)
    return results


def load_gaps(results_dir: Path) -> dict[str, dict[str, Any]]:
    """Reads every ``<dataset>/<task>/paired_gaps.json`` under a folder.

    Each file holds ``{"metric": name, "seeds": {seed: paired_gaps(...)}}``.

    Args:
        results_dir: The folder given to :func:`load_results`.

    Returns:
        ``{"<dataset>/<task>": parsed paired_gaps.json}``.

    Examples:
        >>> load_gaps(Path("no_such_folder"))
        {}
    """
    gaps = {}
    for path in sorted(Path(results_dir).glob("*/*/paired_gaps.json")):
        dataset, task = path.parts[-3:-1]
        with open(path, encoding="utf-8") as f:
            gaps[f"{dataset}/{task}"] = json.load(f)
    return gaps


def paired_gaps(
    y_true: np.ndarray,
    y_prob: Mapping[str, np.ndarray],
    groups: np.ndarray,
    metric: str = "roc_auc",
    n_boot: int = 1000,
) -> list[dict[str, Any]]:
    """Bootstraps the gap of every pair of models on one seed's test split.

    Args:
        y_true: True binary labels, shape (n,).
        y_prob: Model id to predicted probabilities, in the order of ``y_true``.
        groups: Patient ids, resampled as whole patients.
        metric: The metric to compare.
        n_boot: Number of resamples.

    Returns:
        One entry per pair: ``models`` (sorted ids) and the ``estimate``,
        ``lower`` and ``upper`` of the first model's score minus the second's,
        a 95% interval (None if undefined).

    Examples:
        >>> y_true = np.array([0, 1] * 10)
        >>> y_prob = {"rnn": y_true * 0.8, "mlp": 1 - y_true}
        >>> gaps = paired_gaps(y_true, y_prob, np.arange(20), n_boot=50)
        >>> gaps[0]["models"], gaps[0]["upper"]
        (['mlp', 'rnn'], -1.0)
    """
    gaps = []
    for a, b in combinations(sorted(y_prob), 2):
        diff = paired_bootstrap_diff(
            y_true, y_prob[a], y_prob[b], metric, groups=groups, n_boot=n_boot
        )
        bounds = {k: _finite(diff[k]) for k in ("estimate", "lower", "upper")}
        gaps.append({"models": [a, b], **bounds})
    return gaps


def _score(result: Mapping[str, Any], metric: str) -> float:
    """The mean over seeds, or NaN unless every seed has a finite value."""
    seeds = result["metadata"]["seeds"].values()
    values = [seed["metrics"].get(metric) for seed in seeds]
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return math.nan
    return sum(values) / len(values)


def _finite(value: float) -> float | None:
    return value if math.isfinite(value) else None


def _best(scores: Mapping[str, float], higher_is_better: bool) -> str | None:
    finite = {m: v for m, v in scores.items() if math.isfinite(v)}
    if not finite:
        return None
    return (max if higher_is_better else min)(finite, key=finite.__getitem__)


def _significant_gaps(
    results: Mapping[str, Mapping[str, Any]],
    models: Sequence[str],
    metric: str,
    gaps: Mapping[str, Any],
) -> dict[str, Any]:
    """Counts the pairs whose interval excludes 0 on one side in every seed."""
    seeds = next(iter(results.values()))["metadata"]["seeds"]
    by_seed = {
        seed: {tuple(g["models"]): g for g in gaps["seeds"].get(seed, [])}
        for seed in seeds
    }
    significant = counted = 0
    pairs = list(combinations(sorted(models), 2))
    for a, b in pairs:
        if any(math.isnan(_score(results[m], metric)) for m in (a, b)):
            continue  # the runner computes no gaps for such a model
        found = [by_seed[seed].get((a, b)) for seed in seeds]
        if None in found:
            raise ValueError(
                f"The gap of {a} and {b} is missing in a seed; compute the gaps again."
            )
        if any(g["lower"] is None for g in found):
            continue
        for seed, gap in zip(seeds, found):
            score_a, score_b = (
                results[m]["metadata"]["seeds"][seed]["metrics"][metric] for m in (a, b)
            )
            if not math.isclose(gap["estimate"], score_a - score_b, abs_tol=1e-3):
                raise ValueError(
                    f"The gap of {a} and {b} in seed {seed} does not match their "
                    "result.json; compute the gaps again."
                )
        counted += 1
        significant += all(g["lower"] > 0 for g in found) or all(
            g["upper"] < 0 for g in found
        )
    return {
        "significant": significant,
        "counted": counted,
        "undefined": len(pairs) - counted,
        "share": significant / counted if counted else None,
    }


def task_trust_report(
    results: Mapping[str, Mapping[str, Any]],
    baselines: Sequence[str] = (),
    metric: str = "roc_auc",
    criteria: Sequence[str] = TRUST_CRITERIA,
    gaps: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compares one task's rankings and its best model with its best baseline.

    Trivial baselines are left out of the rankings, so that a few weak ones
    can't make two criteria look like they agree. A score that any seed lacks
    is None, since its mean would cover other test splits than its rivals'.

    Args:
        results: Model id to parsed ``result.json``, all from one task.
        baselines: Ids of the trivial baselines among ``results``.
        metric: The primary metric.
        criteria: Metrics whose rankings are compared with the primary one's.
        gaps: The task's parsed ``paired_gaps.json``.

    Returns:
        ``scores`` and ``ranks`` (1 is best) per criterion and model;
        ``kendall_tau_b`` per criterion against ``metric``, with ``n_models``,
        the models that have both scores; ``significant_gaps``, the pairs of
        models whose 95% interval excludes 0 on the same side in every seed, out
        of those ``counted`` (None without ``gaps`` for ``metric``; not corrected
        for the number of pairs); and ``baseline``: the best model,
        the best baseline, the model's ``gain`` (positive when better) and
        ``headroom_share``, the part of the best model's AUROC above 0.5 that
        the baseline reaches (None for other metrics, whose chance level
        depends on the task). Both are picked on the test metric.

    Raises:
        ValueError: If the results do not all cover the same seeds, or a gap
            is missing or does not match the scores of its two models.

    Examples:
        >>> def result(auroc, ece):
        ...     seed = {"metrics": {"roc_auc": auroc, "ECE": ece}}
        ...     return {"metadata": {"seeds": {"42": seed}}}
        >>> results = {
        ...     "rnn": result(0.9, 0.3),
        ...     "mlp": result(0.8, 0.1),
        ...     "length": result(0.7, 0.2),
        ... }
        >>> report = task_trust_report(results, ["length"], criteria=["ECE"])
        >>> report["kendall_tau_b"]
        {'ECE': {'tau': -1.0, 'n_models': 2}}
        >>> round(report["baseline"]["headroom_share"], 2)
        0.5
    """
    seeds = {frozenset(r["metadata"]["seeds"]) for r in results.values()}
    if len(seeds) > 1:
        raise ValueError(
            f"Results cover different seeds: {sorted(sorted(s) for s in seeds)}."
        )
    names = [metric, *(c for c in criteria if c != metric)]
    models = [m for m in results if m not in baselines]
    scores = {n: {m: _score(results[m], n) for m in models} for n in names}
    better = {n: _is_higher_better(n) for n in names}

    tau = {}
    for name in names[1:]:
        both = [
            m
            for m in models
            if math.isfinite(scores[metric][m]) and math.isfinite(scores[name][m])
        ]
        tau[name] = {
            "tau": _finite(
                kendall_tau_b(
                    scores[metric],
                    scores[name],
                    higher_is_better_a=better[metric],
                    higher_is_better_b=better[name],
                )
            ),
            "n_models": len(both),
        }

    trivial = {b: _score(results[b], metric) for b in baselines if b in results}
    model = _best(scores[metric], better[metric])
    baseline = _best(trivial, better[metric])
    gain = share = None
    if model is not None and baseline is not None:
        top, floor = scores[metric][model], trivial[baseline]
        gain = top - floor if better[metric] else floor - top
        if metric == "roc_auc" and top > 0.5:
            share = (floor - 0.5) / (top - 0.5)
    return {
        "metric": metric,
        "scores": {
            n: {m: _finite(v) for m, v in by_model.items()}
            for n, by_model in scores.items()
        },
        "ranks": {
            n: _average_ranks(scores[n], higher_is_better=better[n]) for n in names
        },
        "kendall_tau_b": tau,
        "significant_gaps": (
            _significant_gaps(results, models, metric, gaps)
            if gaps and gaps["metric"] == metric
            else None
        ),
        "baseline": {
            "best_model": model,
            "best_model_score": None if model is None else scores[metric][model],
            "best_baseline": baseline,
            "best_baseline_score": None if baseline is None else trivial[baseline],
            "gain": gain,
            "headroom_share": share,
        },
    }


def trust_report(
    results: Mapping[str, Mapping[str, Mapping[str, Any]]],
    baselines: Sequence[str] = (),
    metric: str = "roc_auc",
    criteria: Sequence[str] = TRUST_CRITERIA,
    gaps: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Runs :func:`task_trust_report` on every task of :func:`load_results`.

    Args:
        results: Task to model id to parsed ``result.json``.
        baselines: Ids of the trivial baselines.
        metric: The primary metric.
        criteria: Metrics whose rankings are compared with the primary one's.
        gaps: Task to parsed ``paired_gaps.json``, from :func:`load_gaps`.

    Returns:
        Task to its report.

    Raises:
        ValueError: If a baseline is in no task: under a mistyped id it would
            be ranked as a model.

    Examples:
        >>> trust_report({}, baselines=["length"])
        Traceback (most recent call last):
            ...
        ValueError: No results for baselines ['length'].
    """
    known = {model for by_model in results.values() for model in by_model}
    if missing := sorted(set(baselines) - known):
        raise ValueError(f"No results for baselines {missing}.")
    return {
        task: task_trust_report(
            by_model, baselines, metric, criteria, (gaps or {}).get(task)
        )
        for task, by_model in results.items()
    }


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_trust_report(report: Mapping[str, Mapping[str, Any]]) -> str:
    """Formats :func:`trust_report` as three Markdown tables.

    Args:
        report: Task to its report.

    Returns:
        The rank agreement, significant gap and baseline tables.

    Examples:
        >>> print(format_trust_report({}).splitlines()[0])
        | Task | Criterion | Kendall tau-b | Models |
    """
    lines = ["| Task | Criterion | Kendall tau-b | Models |", "|---|---|---|---|"]
    for task, entry in report.items():
        for name, row in entry["kendall_tau_b"].items():
            lines.append(
                f"| {task} | {name} | {_cell(row['tau'])} | {row['n_models']} |"
            )
    lines += [
        "",
        "| Task | Significant gaps | Pairs | Undefined pairs | Share |",
        "|---|---|---|---|---|",
    ]
    for task, entry in report.items():
        row = entry["significant_gaps"]
        if row is None:
            lines.append(f"| {task} | n/a | n/a | n/a | n/a |")
        else:
            lines.append(
                f"| {task} | {row['significant']} | {row['counted']} | "
                f"{row['undefined']} | {_cell(row['share'])} |"
            )
    lines += [
        "",
        "Significant: the paired 95% interval excludes 0 on the same side in every seed "
        + "(not corrected for the number of pairs).",
        "",
        "| Task | Best model | Best trivial baseline | Gain | Headroom captured |",
        "|---|---|---|---|---|",
    ]
    for task, entry in report.items():
        row = entry["baseline"]
        model = f"{row['best_model'] or 'n/a'} ({_cell(row['best_model_score'])})"
        trivial = (
            f"{row['best_baseline'] or 'n/a'} ({_cell(row['best_baseline_score'])})"
        )
        lines.append(
            f"| {task} | {model} | {trivial} | {_cell(row['gain'])} | "
            f"{_cell(row['headroom_share'])} |"
        )
    return "\n".join(lines) + "\n"


def plot_trust_report(report: Mapping[str, Mapping[str, Any]], path: Path) -> None:
    """Draws :func:`trust_report`: a rank grid per task, then the baseline gains.

    A grid has one row per model, best on the primary metric first, and one
    column per criterion; each cell shows the rank (1 is best) and the score.
    The last panel sets the best trivial baseline against the best model.

    Args:
        report: Task to its report.
        path: Image file to write; its suffix picks the format.

    Raises:
        ValueError: If ``report`` is empty.

    Examples:
        >>> plot_trust_report({}, Path("report.png"))
        Traceback (most recent call last):
            ...
        ValueError: No tasks to plot.
    """
    if not report:
        raise ValueError("No tasks to plot.")
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.figure import Figure

    ink, muted, light, dark = "#191919", "#666666", "#cce3fd", "#1b64be"
    cmap = LinearSegmentedColormap.from_list("ranks", [dark, light])
    heights = [len(e["ranks"][e["metric"]]) + 1.5 for e in report.values()]
    heights.append(len(report) + 1.5)
    width = 3 + 1.5 * max(len(entry["ranks"]) for entry in report.values())
    figure = Figure(figsize=(width, 0.42 * sum(heights)), layout="constrained")
    *grids, bottom = figure.subplots(len(heights), 1, height_ratios=heights)

    for ax, (task, entry) in zip(grids, report.items()):
        ax.set_facecolor("#efefef")
        ranks, scores = entry["ranks"], entry["scores"]
        primary = ranks[entry["metric"]]
        order = sorted(primary, key=lambda m: primary[m] or math.inf)
        grid = np.array([[ranks[n][m] for n in ranks] for m in order], dtype=float)
        last = max(len(order), 2)
        ax.pcolormesh(
            np.ma.masked_invalid(grid),
            cmap=cmap,
            vmin=1,
            vmax=last,
            edgecolors="white",
            linewidth=2,
        )
        for row, model in enumerate(order):
            for col, name in enumerate(ranks):
                rank = ranks[name][model]
                text, color = "n/a", ink
                if rank is not None:
                    text = f"{rank:g}  ({scores[name][model]:.3f})"
                    color = "white" if (rank - 1) / (last - 1) < 0.3 else ink
                ax.text(col + 0.5, row + 0.5, text, ha="center", va="center", c=color)
        ax.set_xticks(np.arange(len(ranks)) + 0.5, list(ranks))
        ax.set_yticks(np.arange(len(order)) + 0.5, order)
        ax.xaxis.tick_top()
        ax.invert_yaxis()
        ax.set_title(f"{task}: rank (score)", loc="left", color=ink)

    rows = [entry["baseline"] for entry in report.values()]
    ends = {
        kind: [math.nan if (v := r[f"{kind}_score"]) is None else v for r in rows]
        for kind in ("best_baseline", "best_model")
    }
    bottom.hlines(range(len(rows)), *ends.values(), color="#c2c2c2", lw=2, zorder=1)
    for (kind, values), color in zip(ends.items(), ("#f47230", dark)):
        label = "best trivial baseline" if kind == "best_baseline" else "best model"
        bottom.scatter(values, range(len(rows)), s=64, color=color, label=label)
        for y, (row, value) in enumerate(zip(rows, values)):
            if math.isfinite(value):
                bottom.annotate(
                    f"{row[kind]} {value:.3f}",
                    (value, y),
                    (0, 8),
                    textcoords="offset points",
                    ha="center",
                    color=ink,
                )
    metric = next(iter(report.values()))["metric"]
    bottom.set_yticks(range(len(rows)), list(report))
    bottom.set_ylim(len(rows) - 0.5, -0.8)
    bottom.margins(x=0.3)
    bottom.set_title(f"Best trivial baseline and best model: {metric}", loc="left")
    bottom.legend(frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    for ax in (*grids, bottom):
        ax.tick_params(length=0, labelcolor=muted)
        ax.spines[:].set_visible(False)
    figure.savefig(path, dpi=200)
