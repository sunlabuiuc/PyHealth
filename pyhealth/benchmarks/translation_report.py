"""RQ7 translation analysis: do model rankings carry over to new clinical tasks?

Reads the ``result.json`` files that
:class:`~pyhealth.benchmarks.ModelBenchmark` writes, laid out as
``<results>/<dataset>/<task>/<model>/result.json``, and compares the ranking
of the model families on the existing benchmark tasks with their ranking on
each new clinical task (Kendall's tau-b). See the RQ7 research card,
``docs/research/rq7_clinical_tasks.rst``.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple

from scipy.stats import kendalltau


class SavedResult(NamedTuple):
    """One saved ``result.json``: a model on a task, over the split seeds.

    Examples:
        >>> SavedResult("mimic4", "dka", "rnn", "v1", {}, {}).model
        'rnn'
    """

    dataset: str
    task: str
    model: str
    version: str
    metrics: dict[str, dict[str, float]]
    seeds: dict[str, dict[str, Any]]


def load_results(root: str | Path) -> list[SavedResult]:
    """Loads every ``<dataset>/<task>/<model>/result.json`` under ``root``.

    Args:
        root: The results folder, such as ``leaderboard/research/rq7``.

    Returns:
        The saved results, sorted by dataset, task and model.

    Raises:
        ValueError: If a file has no ``metrics`` or no ``metadata.seeds``.

    Examples:
        >>> import tempfile
        >>> load_results(tempfile.mkdtemp())
        []
    """
    results = []
    for path in sorted(Path(root).glob("*/*/*/result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        seeds = (data.get("metadata") or {}).get("seeds")
        if seeds is None or data.get("metrics") is None:
            raise ValueError(f"{path} has no metrics or no metadata.seeds")
        dataset, task, model = path.parts[-4:-1]
        version = str(data.get("version", ""))
        results.append(
            SavedResult(dataset, task, model, version, data["metrics"], seeds)
        )
    return results


def ranking_tau(
    existing: Mapping[str, float], new: Mapping[str, float]
) -> tuple[float, int]:
    """Kendall's tau-b between two rankings of the same model families.

    Families without a finite score on both sides are left out.

    Args:
        existing: Score per model family on the existing tasks.
        new: Score per model family on one new task.

    Returns:
        Tau-b and the number of families compared. Tau is NaN with fewer than
        two families, or when one side ties every family.

    Examples:
        >>> tau, n = ranking_tau(
        ...     {"lr": 0.70, "rnn": 0.75, "transformer": 0.80},
        ...     {"lr": 0.65, "rnn": 0.60, "transformer": 0.90},
        ... )
        >>> round(tau, 3), n
        (0.333, 3)
    """
    families = [
        family
        for family in existing
        if family in new
        and math.isfinite(existing[family])
        and math.isfinite(new[family])
    ]
    if len(families) < 2:
        return math.nan, len(families)
    tau = kendalltau([existing[f] for f in families], [new[f] for f in families])
    return float(tau.statistic), len(families)
