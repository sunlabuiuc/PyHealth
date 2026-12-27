"""Aggregate CPBench results across seeds, one row per cell.

A cell is a dataset, task, model, method and alpha; its runs differ only in seed.
Nothing is dropped silently: failed and missing runs are counted and listed, a cell
with any of them is marked incomplete, and NaN metric values are counted per metric
(a metric that is undefined on a run, for example an empty-set rate, stays visible).
"""

from __future__ import annotations

import csv
import json
import math
import os
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import t as student_t

from .grid import Run
from .validity import coverage_reference


def _summary(values: Sequence[Any]) -> dict[str, Any]:
    """Mean, 95% t-interval half-width, sample standard deviation and range, with counts.

    Scalars give scalars; equally shaped arrays are summarised elementwise as lists.
    """
    try:
        arrays = [np.asarray(v, dtype=float) for v in values]
    except (TypeError, ValueError):
        return {"n": len(values), "n_nan": None, "error": "metric values are not numeric"}
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        return {"n": len(arrays), "n_nan": None, "error": f"shapes differ: {sorted(map(str, shapes))}"}
    stacked = np.stack(arrays)
    finite = np.isfinite(stacked)
    n_finite = finite.sum(axis=0)
    masked = np.where(finite, stacked, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        count = n_finite.astype(float)
        mean = np.nansum(masked, axis=0) / np.where(count > 0, count, np.nan)
        centred = np.where(finite, stacked - mean, 0.0)
        variance = (centred**2).sum(axis=0) / np.where(count > 1, count - 1, np.nan)
        low = np.where(count > 0, np.nanmin(np.where(finite, stacked, np.inf), axis=0), np.nan)
        high = np.where(count > 0, np.nanmax(np.where(finite, stacked, -np.inf), axis=0), np.nan)
    scalar = stacked.ndim == 1

    def out(x):
        return float(x) if scalar else np.asarray(x).tolist()

    with np.errstate(invalid="ignore", divide="ignore"):
        # 95% t interval half-width over the repetitions; NaN with fewer than two.
        half = student_t.ppf(0.975, np.where(count > 1, count - 1, np.nan)) * np.sqrt(
            variance / np.where(count > 1, count, np.nan)
        )

    return {
        "n": len(arrays),
        "n_nan": int((~finite).sum()) if scalar else (~finite).sum(axis=0).tolist(),
        "mean": out(mean),
        "ci95": out(half),
        "std": out(np.sqrt(variance)),
        "min": out(low),
        "max": out(high),
    }


def _coverage_check(alpha, seeds, results) -> dict[str, Any]:
    """Compare observed coverage with the split conformal reference.

    Applies when the cell has a target ``alpha``, reports ``miscoverage_overall_ps``
    (or the metric its metadata names as ``coverage_metric``) and its runs recorded
    their split sizes. ``coverage`` averages each seed first.
    ``reference_sd`` is the spread one run's coverage should have under
    exchangeability. Seeds are the independent repetitions: ``coverage_tolerance`` is ``2 * reference_sd / sqrt(seeds)`` and
    ``meets_target`` says whether ``coverage >= 1 - alpha - coverage_tolerance``.
    """
    by_seed: OrderedDict[int, list] = OrderedDict()
    spreads, expected = [], []
    for seed, result in zip(seeds, results):
        metadata = dict(result.metadata or {})
        value = result.metrics.get(metadata.get("coverage_metric", "miscoverage_overall_ps"))
        if alpha is None or value is None or not {"n_calibration", "n_test"} <= set(metadata):
            return {}
        mean, sd = coverage_reference(metadata["n_calibration"], metadata["n_test"], alpha)
        expected.append(mean)
        spreads.append(sd)
        by_seed.setdefault(seed, []).append(1.0 - float(value))
    if not by_seed:
        return {}
    coverage = float(np.mean([np.mean(v) for v in by_seed.values()]))
    reference_sd = float(np.mean(spreads))
    tolerance = 2.0 * reference_sd / math.sqrt(len(by_seed))
    return {
        "coverage": coverage,
        "reference_coverage": float(np.mean(expected)),
        "reference_sd": reference_sd,
        "coverage_tolerance": tolerance,
        "meets_target": bool(coverage >= 1.0 - alpha - tolerance),
    }


def aggregate(runs: Sequence[Run], results: Mapping[Any, Any]) -> list[dict[str, Any]]:
    """One summary row per cell.

    Args:
        runs: The runs the suite expanded to (cells are taken from these, so a run
            with no result still counts as expected).
        results: Mapping from Evaluation to Result, as ``CPBench.evaluate`` returns.

    Returns:
        Rows with the cell's fields and ``n_expected``, ``n_success``, ``n_failed``,
        ``n_missing``, ``complete``, ``failures`` (seed and error type of each
        failed run; the error message may hold patient data and is never copied), ``missing_seeds``, and ``metrics``: for every metric the
        mean, the half-width of its 95% t-interval (``ci95``), the sample standard
        deviation (``ddof=1``; NaN for one run), min, max over
        finite values, ``n`` runs and ``n_nan`` undefined values.

    Examples:
        >>> rows = aggregate(runs, results)  # doctest: +SKIP
    """
    cells: OrderedDict[tuple, list[Run]] = OrderedDict()
    for run in runs:
        cells.setdefault(run.cell_key, []).append(run)

    rows = []
    for members in cells.values():
        successes, failures, missing, success_seeds = [], [], [], []
        for run in members:
            result = results.get(run.evaluation)
            if result is None:
                missing.append(run.seed)
            elif result.status == "success":
                successes.append(result)
                success_seeds.append(run.seed)
            else:
                # Only the error type: Result.metadata["error"] may contain patient
                # data and must never be published. Read the raw result to debug.
                metadata = dict(result.metadata or {})
                failures.append(
                    {"seed": run.seed, "error_type": str(metadata.get("error_type", "unknown"))}
                )
        names: list[str] = []
        for result in successes:
            names.extend(n for n in result.metrics if n not in names)
        metrics = {}
        for name in names:
            present = [r.metrics[name] for r in successes if name in r.metrics]
            metrics[name] = _summary(present)
            if len(present) != len(successes):
                metrics[name]["n_absent"] = len(successes) - len(present)
        row = dict(members[0].cell)
        row.update(_coverage_check(row.get("alpha"), success_seeds, successes))
        row.update(
            n_expected=len(members),
            n_success=len(successes),
            n_failed=len(failures),
            n_missing=len(missing),
            complete=len(successes) == len(members),
            failures=failures,
            missing_seeds=sorted(set(missing)),
            metrics=metrics,
        )
        rows.append(row)
    return rows


def flatten(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Table form: scalar metrics become ``<name>_mean``, ``<name>_std`` and ``<name>_n_nan``.

    Array-valued metrics are left out of the table (they stay in the JSON rows).

    Examples:
        >>> flatten([])
        []
    """
    table = []
    for row in rows:
        flat = {k: v for k, v in row.items() if k not in {"metrics", "failures", "missing_seeds"}}
        flat["failed_seeds"] = ";".join(str(f["seed"]) for f in row["failures"])
        flat["missing_seeds"] = ";".join(str(s) for s in row["missing_seeds"])
        for name, summary in row["metrics"].items():
            if isinstance(summary.get("mean"), float) or summary.get("mean") is None:
                flat[f"{name}_mean"] = summary.get("mean")
                flat[f"{name}_ci95"] = summary.get("ci95")
                flat[f"{name}_std"] = summary.get("std")
                flat[f"{name}_n_nan"] = summary.get("n_nan")
        table.append(flat)
    return table


def write_csv(rows: Sequence[Mapping[str, Any]], path: os.PathLike) -> Path:
    """Write the flattened table; every column that any row has is included.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ... write_csv([], os.path.join(d, "summary.csv"))  # doctest: +SKIP
    """
    table = flatten(rows)
    columns: list[str] = []
    for line in table:
        columns.extend(c for c in line if c not in columns)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for line in table:
            writer.writerow({k: ("" if v is None else v) for k, v in line.items()})
    os.replace(temporary, path)
    return path


def write_json(rows: Sequence[Mapping[str, Any]], path: os.PathLike) -> Path:
    """Write the full rows; NaN becomes null so the file is strict JSON.

    Examples:
        >>> write_json(rows, "runs/demo/summary.json")  # doctest: +SKIP
    """

    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [clean(v) for v in value]
        return value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(clean(list(rows)), handle, indent=2, sort_keys=True, allow_nan=False)
    os.replace(temporary, path)
    return path
