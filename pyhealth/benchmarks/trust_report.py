# Author: SpiliosDimakopoulos
# Description: RQ4 main analysis over saved benchmark results (BTY-98).

"""Builds the RQ4 tables from saved ``result.json`` files.

RQ4 (:doc:`/research/rq4_trustworthy_benchmarks`) asks whether model rankings
hold up under criteria other than AUROC, and how much of each task a trivial
baseline already solves. :func:`trust_report` answers both from the aggregate
results of :class:`~pyhealth.benchmarks.ModelBenchmark`; it reads no patient
data and trains nothing.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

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


def task_trust_report(
    results: Mapping[str, Mapping[str, Any]],
    baselines: Sequence[str] = (),
    metric: str = "roc_auc",
    criteria: Sequence[str] = TRUST_CRITERIA,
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

    Returns:
        ``scores`` and ``ranks`` (1 is best) per criterion and model;
        ``kendall_tau_b`` per criterion against ``metric``, with ``n_models``,
        the models that have both scores; and ``baseline``: the best model,
        the best baseline, the model's ``gain`` (positive when better) and
        ``headroom_share``, the part of the best model's AUROC above 0.5 that
        the baseline reaches (None for other metrics, whose chance level
        depends on the task). Both are picked on the test metric.

    Raises:
        ValueError: If the results do not all cover the same seeds.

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
) -> dict[str, dict[str, Any]]:
    """Runs :func:`task_trust_report` on every task of :func:`load_results`.

    Args:
        results: Task to model id to parsed ``result.json``.
        baselines: Ids of the trivial baselines.
        metric: The primary metric.
        criteria: Metrics whose rankings are compared with the primary one's.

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
        task: task_trust_report(by_model, baselines, metric, criteria)
        for task, by_model in results.items()
    }


def _cell(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def format_trust_report(report: Mapping[str, Mapping[str, Any]]) -> str:
    """Formats :func:`trust_report` as two Markdown tables.

    Args:
        report: Task to its report.

    Returns:
        The rank agreement table, then the baseline table.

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
