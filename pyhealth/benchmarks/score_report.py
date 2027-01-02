# Author: Aditya Kumar
# Description: Main table and figure of research question RQ6, clinical scores
#     against learned models (BTY-111).
"""Compares clinical scores with learned models from saved ``result.json`` files.

Two halves share one format:

- :func:`score_comparison_details` turns one model's test predictions into the
  aggregates the comparison needs. A benchmark stores them per seed, under
  ``metadata["seeds"][seed]["details"]`` of ``result.json``.
- :func:`build_score_report` reads those files and returns the rows of the main
  table, the subgroup table and the decision curves.

The per-cutoff operating points and the paired score-against-model comparison
come from the appendicitis benchmark's
:func:`~pyhealth.benchmarks.cutoff_operating_metrics` and
:func:`~pyhealth.benchmarks.compare_appendicitis_models`. What this module adds
is the learned model read at the score's own alert rate, which a probability
cutoff cannot express: the two are only comparable when they flag the same
number of patients.

No patient-level value is written or read.
"""

import json
import math
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..metrics.bootstrap import bootstrap_ci
from ..metrics.clinical import (
    MIN_CELL,
    confusion_cells_too_small,
    net_benefit,
    subgroup_metrics,
)
from .pediatric_appendicitis import (
    compare_appendicitis_models,
    cutoff_operating_metrics,
)

_RANKING = ("roc_auc", "pr_auc")


def _operating_point(
    y_true: np.ndarray, flagged: np.ndarray, min_count: int, ids: np.ndarray | None
) -> dict[str, Any]:
    """Sensitivity and specificity of a yes/no rule, withheld if a cell is small.

    For a rule that flags a fixed *number* of samples, which a probability
    cutoff cannot express; everything stated as a cutoff goes through
    :func:`~pyhealth.benchmarks.cutoff_operating_metrics` instead. Both withhold
    on the same shared check.
    """
    if confusion_cells_too_small(y_true, flagged, min_count=min_count, groups=ids):
        return {"suppressed": True}
    sick = y_true == 1
    return {
        "sensitivity": float(flagged[sick].mean()),
        "specificity": float((~flagged[~sick]).mean()),
        "flag_rate": float(flagged.mean()),
    }


def score_comparison_details(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    scores: Mapping[str, tuple[Sequence[float], Sequence[float]]] | None = None,
    cutoffs: Sequence[float] = (),
    thresholds: Sequence[float] = (0.05, 0.10, 0.20, 0.30),
    subgroups: Mapping[str, Sequence[Any]] | None = None,
    groups: Sequence[Any] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    min_count: int = MIN_CELL,
) -> dict[str, Any]:
    """Aggregates of one model on one test set, for :func:`build_score_report`.

    Args:
        y_true: Binary labels.
        y_prob: The model's predicted risks, or a score divided by its maximum.
        scores: Clinical scores to compare the model with, on the same samples:
            name to ``(y_prob of the score, its cutoffs)``.
        cutoffs: Cutoffs on ``y_prob`` at which to report the model itself.
            Use these for a score and leave them out for a learned model.
        thresholds: Risk thresholds of the decision curve. Net benefit needs
            calibrated risks, so it means nothing for a raw score.
        subgroups: Attribute name to one label per sample.
        groups: Patient id per sample. Whole patients are resampled and counted.
        n_boot: Bootstrap resamples.
        seed: Bootstrap seed.
        min_count: Operating points with a cell of the confusion matrix below
            this are withheld, as are small subgroups and curve points.

    Returns:
        ``bootstrap_ci``, ``cutoffs``, ``net_benefit`` and ``subgroups`` of the
        model. With ``scores``, also ``paired_vs_scores``, the bootstrap
        interval of model minus score, and ``matched_to_scores``, the model's
        sensitivity and specificity when it flags exactly as many samples as
        the score does at each of its cutoffs.

    Raises:
        ValueError: If the inputs differ in length, hold a missing value, or
            ``y_true`` has one class.

    Examples:
        >>> from pyhealth.benchmarks import score_comparison_details
        >>> y = [0, 0, 0, 1, 1, 1]
        >>> score = [0.2, 0.7, 0.3, 0.7, 0.4, 0.8]
        >>> model = [0.1, 0.2, 0.6, 0.7, 0.8, 0.9]
        >>> details = score_comparison_details(
        ...     y, model, {"alvarado": (score, [0.7])}, n_boot=50, min_count=0
        ... )
        >>> details["matched_to_scores"]["alvarado"]["0.7"]["sensitivity"]
        1.0
    """
    truth, prob = np.asarray(y_true, float).ravel(), np.asarray(y_prob, float).ravel()
    ids = None if groups is None else np.asarray(groups)
    others = {
        name: (np.asarray(values, float).ravel(), tuple(cuts))
        for name, (values, cuts) in (scores or {}).items()
    }
    for name, values in {
        "y_prob": prob,
        **{n: v for n, (v, _) in others.items()},
    }.items():
        if len(values) != len(truth):
            raise ValueError(f"{name}: {len(values)} values for {len(truth)} labels.")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} has missing values; compare on complete samples.")
    if set(np.unique(truth)) != {0.0, 1.0}:
        raise ValueError("y_true must hold both classes, as 0 and 1.")

    details: dict[str, Any] = {
        "bootstrap_ci": {
            m: bootstrap_ci(truth, prob, m, groups=ids, n_boot=n_boot, seed=seed)
            for m in _RANKING
        },
        "cutoffs": cutoff_operating_metrics(
            truth, prob, cutoffs=cutoffs, min_count=min_count, groups=ids
        ),
        "net_benefit": net_benefit(truth, prob, thresholds, min_count, groups=ids),
        "subgroups": subgroup_metrics(
            truth, prob, subgroups or {}, min_count=min_count, groups=ids
        ),
    }
    if others:
        # Highest risk first. Equal risks keep the order of the samples.
        order = np.argsort(-prob, kind="stable")
        paired, matched = {}, {}
        for name, (values, cuts) in others.items():
            paired[name] = compare_appendicitis_models(
                truth, prob, values, groups=ids, n_boot=n_boot, seed=seed
            )
            matched[name] = {}
            for c in cuts:
                flagged = np.zeros(len(truth), dtype=bool)
                flagged[order[: int((values >= c).sum())]] = True
                point = _operating_point(truth, flagged, min_count, ids)
                matched[name][f"{c:g}"] = {"cutoff": c, **point}
        details["paired_vs_scores"] = paired
        details["matched_to_scores"] = matched
    return details


@dataclass(frozen=True)
class ScoreReport:
    """The tables of the comparison, as lists of plain rows.

    Attributes:
        main: One row per task and score.
        subgroups: One row per task, model and subgroup.
        curves: One row per task, strategy and risk threshold.
        notes: What a reader must know about a task, in task order.

    Examples:
        >>> from pyhealth.benchmarks import ScoreReport
        >>> ScoreReport(notes=["Diagnosis: labels use the score."]).to_markdown()
        '- Diagnosis: labels use the score.\\n'
    """

    main: list[dict[str, Any]] = field(default_factory=list)
    subgroups: list[dict[str, Any]] = field(default_factory=list)
    curves: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def to_markdown(self) -> str:
        """The main table and the notes."""
        lines = []
        if self.main:
            header = [
                "Task", "Score", "Best learned model",
                "AUROC, score", "AUROC, learned", "AUROC gain",
                "AUPRC, score", "AUPRC, learned",
                "Sens / spec, score", "Sens / spec, learned at the same alert rate",
                "Net benefit, score / learned / treat all",
            ]  # fmt: skip
            lines += ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
        for row in self.main:
            learned_point = [row["learned_sensitivity"], row["learned_specificity"]]
            benefit = [
                row[f"{k}_net_benefit"] for k in ("score", "learned", "treat_all")
            ]
            cells = [
                row["task"],
                f"{row['score']} ({row['cutoff_label']})",
                f"{row['learned']} ({row['selection']})",
                _interval(row, "score_roc_auc"),
                _interval(row, "learned_roc_auc"),
                _interval(row, "gain_roc_auc"),
                _interval(row, "score_pr_auc"),
                _interval(row, "learned_pr_auc"),
                _nums(row["score_sensitivity"], row["score_specificity"]),
                _nums(*learned_point),
                f"{_nums(*benefit)} at {row['threshold']:g}",
            ]
            lines.append("| " + " | ".join(cells) + " |")
        if self.notes:
            lines += [""] * bool(lines) + [f"- {note}" for note in self.notes]
        return "\n".join(lines) + "\n"


def _num(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def _nums(*values: float | None) -> str:
    return " / ".join(map(_num, values))


def _interval(row: Mapping[str, Any], key: str) -> str:
    low, high = row[f"{key}_lower"], row[f"{key}_upper"]
    text = _num(row[key])
    return text if low is None or high is None else f"{text} [{low:.3f}, {high:.3f}]"


def _mean(values: Sequence[float | None]) -> float | None:
    """The mean over seeds, or None unless every seed has a finite value."""
    if not values or any(v is None or not math.isfinite(v) for v in values):
        return None
    return float(np.mean(values))


class _Saved:
    """One model's ``result.json``, reduced to means over its seeds."""

    def __init__(self, path: Path) -> None:
        self.id = path.parent.name
        self.path = path
        with open(path, encoding="utf-8") as f:
            self.seeds: dict[str, Any] = json.load(f)["metadata"]["seeds"]

    def mean(self, *keys: str) -> float | None:
        """The mean of the value at ``keys``, looked up in each seed's details."""
        found = []
        for seed in self.seeds.values():
            # Intervals may also sit next to the metrics instead of in details.
            value: Any = {**seed, **(seed.get("details") or {})}
            for key in keys:
                value = value.get(key) if isinstance(value, Mapping) else None
            found.append(value)
        return _mean(found)

    def metric(self, name: str) -> float | None:
        return self.mean("metrics", name)

    def at(self, cutoff: float, name: str, *keys: str) -> float | None:
        """The mean of ``name`` at ``cutoff`` in the operating points at ``keys``."""
        return self.mean(*keys, f"{cutoff:g}", name)

    def curve(self) -> dict[float, tuple[float | None, float | None]]:
        """Threshold to mean net benefit of the model and of treating everyone."""
        points: dict[float, list[Mapping[str, float]]] = {}
        for seed in self.seeds.values():
            for point in (seed.get("details") or {}).get("net_benefit") or []:
                points.setdefault(point["threshold"], []).append(point)
        return {
            pt: (
                _mean([r.get("model") for r in rows]),
                _mean([r["treat_all"] for r in rows]),
            )
            for pt, rows in sorted(points.items())
            if len(rows) == len(self.seeds)
        }


def _check_same_patients(task: str, models: Sequence[_Saved]) -> None:
    """Fails unless the models share seeds and each seed's outcome rate.

    The outcome rate is read from the net benefit of treating everyone, so it
    can only be compared where both results saved net benefit details at a
    common threshold. Where it cannot, a warning names the model and seeds.
    """

    def treat_all(seed: Mapping[str, Any]) -> dict[float, float]:
        points = (seed.get("details") or {}).get("net_benefit") or []
        return {point["threshold"]: point["treat_all"] for point in points}

    first = models[0]
    for other in models[1:]:
        if set(other.seeds) != set(first.seeds):
            raise ValueError(
                f"{task}: {other.id} has seeds {sorted(other.seeds)} but "
                f"{first.id} has {sorted(first.seeds)}."
            )
        unchecked = []
        for seed, result in first.seeds.items():
            # Net benefit of treating everyone depends only on the outcome rate.
            ours, theirs = treat_all(result), treat_all(other.seeds[seed])
            shared = ours.keys() & theirs.keys()
            if not shared:
                unchecked.append(seed)
            elif any(
                not math.isclose(ours[pt], theirs[pt], abs_tol=1e-9) for pt in shared
            ):
                raise ValueError(
                    f"{task}: {other.id} and {first.id} have different outcome "
                    f"rates in seed {seed}, so they were not tested on the same "
                    "patients."
                )
        if unchecked:
            warnings.warn(
                f"{task}: could not check that {other.id} and {first.id} have the "
                f"same outcome rate in seeds {sorted(unchecked)}, because their "
                "results lack net benefit details at a common threshold.",
                stacklevel=3,
            )


def build_score_report(
    root: str | Path, tasks: Sequence[Mapping[str, Any]]
) -> ScoreReport:
    """Builds the score-against-learned comparison from saved results.

    Each task is a folder below ``root`` with one ``<model id>/result.json`` per
    model. Every number is a mean over the split seeds. An interval is the mean
    of the seeds' bootstrap bounds: it describes the uncertainty of one test
    split and does not shrink with more seeds, whose test sets overlap. A value
    that any seed lacks or withholds is None.

    Args:
        root: The results folder, e.g. ``leaderboard/research/rq6``.
        tasks: One mapping per task:

            - ``name`` and ``dir``, the folder below ``root``.
            - ``scores``: for each score its model ``id``, ``name``, ``cutoff``
              (on ``y_prob``, as stored in the results) and ``cutoff_label``. ``calibrated`` names the
              model holding the same score mapped to a risk on the training
              split; without it the score has no net benefit, because a raw
              total is not a risk.
            - ``learned`` (optional): the learned model to compare, fixed in
              advance, which is what a headline comparison needs. Otherwise it
              is the one with the highest mean test AUROC, which favours the
              learned side; the table says so and, where there was more than
              one candidate, the run warns.
            - ``ignore`` (optional): model ids to leave out.
            - ``threshold`` (optional): risk threshold of the table's net
              benefit, 0.2 by default.
            - ``note`` (optional): a caveat printed under the table.

    Returns:
        The report.

    Raises:
        FileNotFoundError: If a task or a named model has no ``result.json``.
        ValueError: If a task has no learned model, or its models differ in
            seeds or in a seed's outcome rate.

    Examples:
        >>> import json, tempfile
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import build_score_report
        >>> root = Path(tempfile.mkdtemp())
        >>> for model, auroc in {"alvarado": 0.74, "xgboost": 0.82}.items():
        ...     (root / "diagnosis" / model).mkdir(parents=True)
        ...     seeds = {"42": {"metrics": {"roc_auc": auroc}}}
        ...     _ = (root / "diagnosis" / model / "result.json").write_text(
        ...         json.dumps({"metadata": {"seeds": seeds}})
        ...     )
        >>> score = {"id": "alvarado", "name": "Alvarado", "cutoff": 0.7}
        >>> task = {"name": "Diagnosis", "dir": "diagnosis", "scores": [score]}
        >>> row = build_score_report(root, [task]).main[0]
        >>> row["learned"], round(row["gain_roc_auc"], 2)
        ('xgboost', 0.08)
    """
    report = ScoreReport()
    for task in tasks:
        folder = Path(root) / task["dir"]
        saved = {p.parent.name: _Saved(p) for p in sorted(folder.glob("*/result.json"))}
        named = [
            s[key] for s in task["scores"] for key in ("id", "calibrated") if s.get(key)
        ]
        for model_id in [*named, *filter(None, [task.get("learned")])]:
            if model_id not in saved:
                raise FileNotFoundError(f"No {folder / model_id / 'result.json'}")
        skip = {*named, *task.get("ignore", ())}
        candidates = [m for model_id, m in saved.items() if model_id not in skip]
        if task.get("learned"):
            best, selection = saved[task["learned"]], "fixed in advance"
        else:
            ranked = [m for m in candidates if m.metric("roc_auc") is not None]
            if not ranked:
                raise ValueError(f"{task['name']}: no learned model in {folder}.")
            best = max(ranked, key=lambda m: m.metric("roc_auc"))
            selection = f"best of {len(ranked)} on test"
            if len(ranked) > 1:
                warnings.warn(
                    f"{task['name']}: no learned model was fixed in advance, so "
                    f"{best.id} was chosen as the best of {len(ranked)} on test "
                    "AUROC. Choosing on the test split favours the learned side. "
                    "For a headline comparison, name the model under 'learned'.",
                    stacklevel=2,
                )
        _check_same_patients(
            task["name"], [best, *(saved[i] for i in dict.fromkeys(named))]
        )
        _add_task(report, task, saved, best, selection)
        if task.get("note"):
            report.notes.append(f"{task['name']}: {task['note']}")
    return report


def _add_task(
    report: ScoreReport,
    task: Mapping[str, Any],
    saved: Mapping[str, _Saved],
    best: _Saved,
    selection: str,
) -> None:
    """Appends one task's rows to ``report``."""
    threshold = task.get("threshold", 0.2)
    learned_curve = best.curve()
    strategies: dict[str, dict[float, float | None]] = {
        best.id: {pt: model for pt, (model, _) in learned_curve.items()},
        "treat all": {pt: everyone for pt, (_, everyone) in learned_curve.items()},
        "treat none": dict.fromkeys(learned_curve, 0.0),
    }
    by_name = {best.id: best}
    for config in task["scores"]:
        score, name, cutoff = saved[config["id"]], config["name"], config["cutoff"]
        by_name[name] = score
        curve = {}
        if config.get("calibrated"):
            curve = {
                pt: m for pt, (m, _) in saved[config["calibrated"]].curve().items()
            }
            strategies[f"{name} (calibrated)"] = curve
        row: dict[str, Any] = {
            "task": task["name"],
            "score": name,
            "cutoff_label": config.get("cutoff_label", f">= {cutoff:g}"),
            "learned": best.id,
            "selection": selection,
            "n_seeds": len(best.seeds),
            "threshold": threshold,
            "score_net_benefit": curve.get(threshold),
            "learned_net_benefit": strategies[best.id].get(threshold),
            "treat_all_net_benefit": strategies["treat all"].get(threshold),
        }
        for metric in _RANKING:
            for side, model in (("score", score), ("learned", best)):
                row[f"{side}_{metric}"] = model.metric(metric)
                for bound in ("lower", "upper"):
                    value = model.mean("bootstrap_ci", metric, bound)
                    row[f"{side}_{metric}_{bound}"] = value
            pair = (row[f"learned_{metric}"], row[f"score_{metric}"])
            row[f"gain_{metric}"] = None if None in pair else pair[0] - pair[1]
            for bound in ("lower", "upper"):
                row[f"gain_{metric}_{bound}"] = best.mean(
                    "paired_vs_scores", score.id, metric, bound
                )
        for name_ in ("sensitivity", "specificity"):
            row[f"score_{name_}"] = score.at(cutoff, name_, "cutoffs")
            row[f"learned_{name_}"] = best.at(
                cutoff, name_, "matched_to_scores", score.id
            )
        report.main.append(row)
    for strategy, points in strategies.items():
        report.curves.extend(
            {
                "task": task["name"],
                "strategy": strategy,
                "threshold": pt,
                "net_benefit": v,
            }
            for pt, v in points.items()
        )
    for name, model in by_name.items():
        found: dict[tuple[str, str], None] = {}
        for seed in model.seeds.values():
            for attribute, result in (
                (seed.get("details") or {}).get("subgroups") or {}
            ).items():
                found.update(dict.fromkeys((attribute, g) for g in result["groups"]))
        for attribute, group in found:
            at = ("subgroups", attribute, "groups", group)
            report.subgroups.append(
                {
                    "task": task["name"],
                    "model": name,
                    "attribute": attribute,
                    "group": group,
                    **{metric: model.mean(*at, metric) for metric in _RANKING},
                }
            )
