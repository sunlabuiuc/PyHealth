# Author: SpiliosDimakopoulos
# Description: RQ4 trust criteria for the model leaderboards (BTY-103).

"""Adds trust criteria to the model leaderboards from saved ``result.json`` files.

RQ4 (:doc:`/research/rq4_trustworthy_benchmarks`) asks whether model rankings
hold up beyond the headline metrics. :func:`add_criteria` extends boards that
are already built with confidence intervals, calibration, fairness, robustness
and trivial-baseline columns. Which columns exist, and where each one is read
from, is declared in the leaderboard YAML::

    sources:                      # folder of each benchmark, under output_dir
      model: "."
      missing_history: "missing_history"

    criteria:
      - id: "roc_auc_half_history"
        label: "AUROC, 50% of history removed"
        kind: "robustness"
        source: "missing_history"
        path: ["metrics", "roc_auc__mask_50pct"]
        higher_is_better: true
      - id: "roc_auc_over_baseline"
        label: "AUROC gain over the best trivial baseline"
        kind: "baseline"
        source: "model"
        path: ["metrics", "roc_auc"]
        higher_is_better: true
        baselines: ["sequence_length"]

    leaderboards:
      - id: "mortality"
        criteria: ["roc_auc_half_history", "roc_auc_over_baseline"]

Nothing is computed from patient data and nothing is imputed: a value that no
current result holds is ``None``. Only numbers are copied, never a subtree, so
error messages and configs in a result's metadata can't reach the leaderboard.
"""

import copy
import json
import logging
import math
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

CRITERION_KINDS = ("ci", "calibration", "fairness", "robustness", "baseline")
"""The kinds of criteria a leaderboard can declare."""

_REQUIRED = ("id", "label", "kind", "source", "path", "higher_is_better")


def check_criteria(config: Mapping[str, Any]) -> None:
    """Checks the ``criteria`` of a leaderboard config, before any training.

    Args:
        config: The parsed leaderboard YAML.

    Raises:
        ValueError: If a criterion is malformed or duplicated, or a board
            names one that is not declared.
        TypeError: If ``higher_is_better`` is not a bool.

    Examples:
        >>> check_criteria({"leaderboards": [{"id": "aki"}]})
        >>> check_criteria({"leaderboards": [{"id": "aki", "criteria": ["ece"]}]})
        Traceback (most recent call last):
            ...
        ValueError: Leaderboard 'aki' names undeclared criteria: ['ece'].
    """
    sources = config.get("sources") or {}
    for source, folder in sources.items():
        if not (isinstance(folder, str) and folder):
            raise ValueError(f"Source {source!r} needs a folder, got {folder!r}.")
    declared: set[str] = set()
    for criterion in config.get("criteria") or []:
        name = criterion.get("id")
        missing = [key for key in _REQUIRED if key not in criterion]
        if missing:
            raise ValueError(f"Criterion {name!r} lacks {missing}.")
        if name in declared:
            raise ValueError(f"Criterion {name!r} is declared twice.")
        if criterion["kind"] not in CRITERION_KINDS:
            raise ValueError(
                f"Criterion {name!r} has kind {criterion['kind']!r}, "
                f"expected one of {CRITERION_KINDS}."
            )
        if criterion["source"] not in sources:
            raise ValueError(
                f"Criterion {name!r} has undeclared source {criterion['source']!r}."
            )
        path = criterion["path"]
        if not (
            isinstance(path, list) and path and all(isinstance(p, str) for p in path)
        ):
            raise ValueError(f"Criterion {name!r} needs a path: a list of keys.")
        if not isinstance(criterion["higher_is_better"], bool):
            raise TypeError(f"Criterion {name!r}: higher_is_better must be a bool.")
        if (criterion["kind"] == "ci") != ("*" in path):
            raise ValueError(
                f"Criterion {name!r}: a 'ci' path, and only that, needs a '*' "
                "for the seed."
            )
        if path.count("*") > 1:
            raise ValueError(f"Criterion {name!r}: path has more than one '*'.")
        baselines = criterion.get("baselines")
        if (criterion["kind"] == "baseline") != bool(baselines):
            raise ValueError(
                f"Criterion {name!r}: a 'baseline' criterion, and only that, "
                "lists its baselines."
            )
        if baselines and not (
            isinstance(baselines, list)
            and all(isinstance(b, str) and b for b in baselines)
        ):
            raise ValueError(f"Criterion {name!r}: baselines must list model ids.")
        declared.add(name)
    for board in config["leaderboards"]:
        unknown = [c for c in board.get("criteria") or [] if c not in declared]
        if unknown:
            raise ValueError(
                f"Leaderboard {board['id']!r} names undeclared criteria: {unknown}."
            )


def _number(value: Any) -> float | None:
    if isinstance(value, Real) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else None
    return None


def _numbers(node: Any, keys: Sequence[str]) -> dict[str, float] | None:
    """The finite numbers under ``keys``, or None unless all are there."""
    if not isinstance(node, Mapping):
        return None
    found = {key: _number(node.get(key)) for key in keys}
    return None if None in found.values() else found


def _follow(node: Any, path: Sequence[str]) -> Any:
    for key in path:
        node = node.get(key) if isinstance(node, Mapping) else None
    return node


def read_criterion(
    result: Mapping[str, Any] | None, criterion: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Reads one criterion's value from a ``result.json`` mapping.

    Args:
        result: The parsed ``result.json``, or None.
        criterion: A criterion of the leaderboard YAML.

    Returns:
        ``{"mean", "std"}`` over the seeds. For kind ``"ci"``, ``{"seeds":
        {seed: {"lower", "upper", "alpha"}}}``, without ``"alpha"`` if the
        result did not save it: each seed has its own test split, so its
        interval is reported as is and never averaged. None if the result
        does not hold the value.

    Examples:
        >>> criterion = {"kind": "calibration", "path": ["metrics", "ECE"]}
        >>> read_criterion({"metrics": {"ECE": {"mean": 0.1, "std": 0.0}}}, criterion)
        {'mean': 0.1, 'std': 0.0}
        >>> read_criterion({"metrics": {}}, criterion) is None
        True
    """
    path = criterion["path"]
    if criterion["kind"] != "ci":
        return _numbers(_follow(result, path), ("mean", "std"))
    star = path.index("*")
    seeds = _follow(result, path[:star])
    if not isinstance(seeds, Mapping):
        return None
    intervals = {}
    for seed, entry in seeds.items():
        if not str(seed).isdecimal():  # the keys are published too: seeds only
            continue
        saved = _follow(entry, path[star + 1 :])
        interval = _numbers(saved, ("lower", "upper"))
        # bootstrap_ci does not return its alpha.
        if interval and (alpha := _numbers(saved, ("alpha",))):
            interval |= alpha
        intervals[str(seed)] = interval
    # A seed without an interval stays visible as None.
    return {"seeds": intervals} if any(intervals.values()) else None


def _load(folder: Path, task: str, model: str, version: str) -> dict | None:
    """One model's result.json, or None if missing, unreadable or of another version."""
    path = folder / task / model / "result.json"
    if not path.is_file():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:  # must not cost a finished run its boards
        logger.warning(f"[unreadable] {path}: {type(exc).__name__}")
        return None
    if not isinstance(data, dict):
        logger.warning(f"[unreadable] {path}: not a JSON object")
        return None
    return data if data.get("version") == version else None


def _gains(
    values: Mapping[str, Mapping[str, float] | None], criterion: Mapping[str, Any]
) -> dict[str, dict[str, Any] | None]:
    """Each model's mean minus the best baseline's, positive when better."""
    sign = 1 if criterion["higher_is_better"] else -1
    scored = {b: v["mean"] for b in criterion["baselines"] if (v := values.get(b))}
    if not scored:
        return dict.fromkeys(values)
    best = max(scored, key=lambda b: sign * scored[b])
    return {
        model: value
        and {
            "gain": round(sign * (value["mean"] - scored[best]), 10),
            "baseline": best,
            "compared": list(scored),
        }
        for model, value in values.items()
    }


def add_criteria(
    built: Sequence[Mapping[str, Any]],
    config: Mapping[str, Any],
    output_dir: Path | None,
) -> list[dict[str, Any]]:
    """Adds the declared criteria to leaderboards that are already built.

    A board that declares criteria gets a ``criteria`` list (id, label, kind
    and direction of each column), and each of its models' results a
    ``criteria`` mapping of id to value. Every existing key keeps its value,
    and a board without criteria is returned unchanged.

    A value is used only if its ``result.json`` has the ``version`` shown on
    the board, so one row never mixes two versions of a model. For kind
    ``"baseline"`` the value is ``{"gain", "baseline", "compared"}``: the
    model's mean minus the best trivial baseline's on the same task, positive
    when the model is better, whatever the metric's direction, so the column
    itself is published with ``higher_is_better`` true. Baselines are ordinary
    models of the task, so only those with a result on the board count;
    ``"compared"`` lists the ones that have this metric.

    Args:
        built: The leaderboards, as written to ``leaderboard.json``.
        config: The parsed leaderboard YAML.
        output_dir: The benchmarks' output directory. Without it, every
            criterion is None.

    Returns:
        New leaderboards; ``built`` is not modified.

    Raises:
        ValueError: If the config's criteria are invalid.
        TypeError: If a criterion's ``higher_is_better`` is not a bool.

    Examples:
        >>> board = {"id": "aki", "columns": [], "models": []}
        >>> config = {
        ...     "sources": {"model": "."},
        ...     "criteria": [
        ...         {
        ...             "id": "ece",
        ...             "label": "ECE",
        ...             "kind": "calibration",
        ...             "source": "model",
        ...             "path": ["metrics", "ECE"],
        ...             "higher_is_better": False,
        ...         }
        ...     ],
        ...     "leaderboards": [{"id": "aki", "criteria": ["ece"]}],
        ... }
        >>> add_criteria([board], config, None)[0]["criteria"][0]["label"]
        'ECE'
    """
    check_criteria(config)
    declared = {c["id"]: c for c in config.get("criteria") or []}
    wanted = {b["id"]: b.get("criteria") or [] for b in config["leaderboards"]}
    boards = copy.deepcopy(list(built))
    for board in boards:
        criteria = [declared[name] for name in wanted.get(board["id"], [])]
        if not criteria:
            continue
        board["criteria"] = [
            {
                "id": c["id"],
                "label": c["label"],
                "kind": c["kind"],
                # A gain is positive when better, for errors too.
                "higher_is_better": c["kind"] == "baseline" or c["higher_is_better"],
            }
            for c in criteria
        ]
        for column in board["columns"]:
            task = column["task"]
            cells = {
                model["id"]: cell
                for model in board["models"]
                if (cell := model["results"].get(task)) is not None
            }
            for cell in cells.values():
                cell["criteria"] = {}
            for criterion in criteria:
                values: dict[str, Any] = dict.fromkeys(cells)
                if output_dir is not None:
                    folder = Path(output_dir) / config["sources"][criterion["source"]]
                    for model, cell in cells.items():
                        result = _load(folder, task, model, cell["version"])
                        values[model] = read_criterion(result, criterion)
                if criterion["kind"] == "baseline":
                    absent = [b for b in criterion["baselines"] if not values.get(b)]
                    if absent and output_dir is not None:
                        logger.warning(
                            f"[{task}] {criterion['id']}: no result for baselines {absent}"
                        )
                    values = _gains(values, criterion)
                for model, cell in cells.items():
                    cell["criteria"][criterion["id"]] = values[model]
    return boards
