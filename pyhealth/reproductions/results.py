"""Validate paired RQ5 results before computing any aggregate comparison."""

import json
import math
from pathlib import Path
from statistics import fmean

from pyhealth.benchmarks import Evaluation, Result

from .metrics import DIRECTIONS

ROLES = ("reproduction", "baseline")


def _partition(path: Path) -> dict:
    """Read private split evidence without including patient IDs in errors."""
    groups = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(groups, dict) or set(groups) != {"train", "val", "test"}:
        raise ValueError(f"Invalid patient split in {path}")
    seen = set()
    for ids in groups.values():
        if (
            not isinstance(ids, list)
            or not ids
            or any(type(pid) not in (str, int) for pid in ids)
            or len(set(ids)) != len(ids)
            or seen.intersection(ids)
        ):
            raise ValueError(
                f"Invalid, empty or overlapping patient partitions in {path}"
            )
        seen.update(ids)
    return groups


def collect_scores(results: dict[Evaluation, Result], task: dict, root: Path) -> dict:
    """Require complete per-seed metrics and matching patient partitions.

    Examples:
        >>> scores = collect_scores(results, task, root)  # doctest: +SKIP
    """
    task_id = task["task"]["id"]
    seeds = [str(seed) for seed in task["split"]["params"]["seeds"]]
    scores = {}
    for role in ROLES:
        label = f"{task_id}/{role}"
        matches = [
            result
            for ev, result in results.items()
            if ev.params["task_id"] == task_id and ev.params["model_id"] == role
        ]
        if len(matches) != 1:
            raise ValueError(f"{label}: expected exactly one result")
        result = matches[0]
        if result.status != "success":
            raise ValueError(
                f"{label}: {result.metadata.get('error_type')}: {result.metadata.get('error')}"
            )
        runs = result.metadata.get("seeds")
        if not isinstance(runs, dict) or set(runs) != set(seeds):
            actual = list(runs) if isinstance(runs, dict) else []
            raise ValueError(f"{label}: expected seeds {seeds}, received {actual}")
        scores[role] = {}
        for seed in seeds:
            run = runs[seed]
            metrics = run.get("metrics") if isinstance(run, dict) else None
            scores[role][seed] = {}
            for key in task["training"]["metrics"]:
                value = metrics.get(key) if isinstance(metrics, dict) else None
                if type(value) not in (float, int) or not math.isfinite(value):
                    raise ValueError(f"{label} seed {seed}: missing or invalid {key}")
                scores[role][seed][key] = value
    for seed in seeds:
        left, right = [
            _partition(root / task_id / role / f"seed{seed}" / "split.json")
            for role in ROLES
        ]
        if left != right:
            raise ValueError(
                f"{task_id} seed {seed}: patient partitions differ across roles"
            )
    return scores


def compare(scores: dict, reported: dict[str, float], excluded: set[str]) -> dict:
    """Compare role means with each other and the cited values by metric key.

    Examples:
        >>> scores = {"reproduction": {"42": {"mae": 1.0}}, "baseline": {"42": {"mae": 2.0}}}
        >>> compare(scores, {"mae": 1.5}, set())["mae"]["winner"]
        'reproduction'
    """
    rows = {}
    for key, paper in reported.items():
        port, baseline = (
            fmean(run[key] for run in scores[role].values()) for role in ROLES
        )
        direction = DIRECTIONS.get(key, "unspecified")
        winner = None
        if direction != "unspecified":
            if direction == "higher":
                advantage = port - baseline
            elif direction == "lower":
                advantage = baseline - port
            else:
                target = 1 if direction == "closest to 1" else 0
                advantage = abs(baseline - target) - abs(port - target)
            if math.isclose(advantage, 0, abs_tol=1e-12):
                winner = "tie"
            else:
                winner = "reproduction" if advantage > 0 else "baseline"
        rows[key] = {
            "reported": paper,
            "reproduction": port,
            "baseline": baseline,
            "port_minus_paper": None if key in excluded else port - paper,
            "port_minus_baseline": port - baseline,
            "direction": direction,
            "winner": winner,
        }
    return rows
