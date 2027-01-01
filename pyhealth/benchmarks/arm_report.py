# Author: Derek Jiu
# Description: Builds the RQ1 main table and figure from saved benchmark results.
"""Builds the main table and figure of RQ1 from saved benchmark results."""

import csv
import hashlib
import io
import json
import logging
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, starmap
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from pyhealth.metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff
from pyhealth.metrics.clinical import MIN_CELL

from .label_efficiency import format_fraction_tag
from .model import _write_json

logger = logging.getLogger(__name__)

ARMS = {
    "foundation": "Foundation",
    "specialized": "Specialized",
    "feature_engineered": "Feature-engineered",
}
METRICS = {"roc_auc": "AUROC", "pr_auc": "AUPRC"}
FIGURE_ARMS = ["foundation", "specialized"]
TABLE_COLUMNS = [
    *("dataset", "task", "arm", "model", "chosen_by", "n_seeds"),
    *(f"{m}{end}" for m in METRICS for end in ("", "_lower", "_upper", "_winner")),
    "ece",
]
COMPARISON_COLUMNS = [
    *("dataset", "task", "training_fraction", "training_samples", "metric"),
    *("arm_a", "model_a", "chosen_by_a", "arm_b", "model_b", "chosen_by_b"),
    *("seed", "difference", "lower", "upper", "result"),
]

MIN_RESAMPLES = 40  # 2.5% of fewer is less than one
MIN_SEEDS = 3
MIN_PATIENTS = 20  # with and without the outcome, in every test part
RULE = 1  # raise it if the comparison changes, so that saved ones are made again
TOLERANCE = 1e-4  # between a saved score and the score of the saved predictions

COMPARISONS = "comparisons.json"
NO_PREDICTIONS = "no saved predictions"
DAMAGED = "damaged predictions"

# patient ids, labels, ranks of the predicted probabilities; one row per label
_Part = tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True)
class _Run:
    """One usable ``result.json``."""

    model: str
    arm: str
    folder: Path
    version: str
    scores: dict[str, dict[str, float | None]]  # by seed; None is undefined
    fraction: float | None
    n_train: float | None  # mean number of training samples, if fraction is given

    def mean(self, metric: str) -> float | None:
        """The mean over the seeds, or None if any seed has no value."""
        values = [scores.get(metric) for scores in self.scores.values()]
        return None if None in values else sum(values) / len(values)


@dataclass(frozen=True)
class _Best:
    """An arm's best model with its test predictions."""

    run: _Run
    chosen_by: str
    test: dict[str, _Part] | str  # or why they can't be used
    doubt: str | None  # why another model of the arm may be better, if it may be


def load_arms(path: str | Path) -> dict[str, str]:
    """Reads which arm each model belongs to.

    Args:
        path: YAML file with a list of model ids under ``foundation``,
            ``specialized`` and ``feature_engineered``.

    Returns:
        Model id to arm.

    Raises:
        ValueError: For invalid YAML, another arm, a value that isn't a list of
            names, a name with a slash, a model listed twice, or no models.

    Examples:
        >>> load_arms("examples/rq1_arms.yaml")["rnn"]  # doctest: +SKIP
        'specialized'
    """
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (UnicodeDecodeError, yaml.YAMLError) as error:
        raise ValueError(f"{path} isn't valid YAML: {error}") from error
    if not isinstance(data, dict) or not any(data.values()):
        raise ValueError(f"{path} must list model ids under {', '.join(ARMS)}")
    arms: dict[str, str] = {}
    for arm, models in data.items():
        if arm not in ARMS:
            raise ValueError(f"{path}: unknown arm {arm!r}; use {', '.join(ARMS)}")
        if not isinstance(models, list) or not all(isinstance(m, str) for m in models):
            raise ValueError(f"{path}: {arm} must be a list of model ids")
        for model in models:
            if model in arms:
                raise ValueError(f"{path}: {model!r} is listed twice")
            if "/" in model:
                raise ValueError(f"{path}: {model!r} must be a folder name, without /")
            arms[model] = arm
    return arms


# Reading results
def _number(value: Any) -> float | None:
    """A finite number, or None (benchmarks save an undefined score as null)."""
    is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if is_number and math.isfinite(value) else None


def _read_run(path: Path, fraction_folder: bool, arms: Mapping[str, str]) -> _Run | str:
    """Reads one ``result.json``, or says why it can't be used."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "unreadable JSON"
    try:
        version, metadata = str(data["version"]), data["metadata"]
        seeds = sorted(metadata["seeds"], key=lambda seed: (len(seed), seed))
        entries = {seed: metadata["seeds"][seed] for seed in seeds}
        scores = {
            seed: {
                name: _number(entry["metrics"][name])
                for name in (*METRICS, "ECE")
                if name in entry["metrics"]
            }
            for seed, entry in entries.items()
        }
        fraction, n_train = _number(metadata.get("fraction")), None
        if fraction_folder:
            counts = [_number(e.get("n_train_samples")) for e in entries.values()]
            n_train = sum(counts) / len(counts) if counts and all(counts) else None
    except (AttributeError, KeyError, OverflowError, TypeError):
        return "not a benchmark result"
    if not scores or not (fraction is None or 0 < fraction <= 1):
        return "not a benchmark result"
    if not all("roc_auc" in entry for entry in scores.values()):
        return "no AUROC, which an arm's best model is chosen by"
    for entry in scores.values():
        for name, value in entry.items():
            if value is not None and not 0 <= value <= 1 + 1e-9:
                return "a score isn't between 0 and 1"
            if value is not None and value > 1:
                entry[name] = 1.0  # a perfect AUPRC can be 1.0000000000000002
        # Without both classes there is no AUROC, and PyHealth may save an AUPRC of 0.
        if "pr_auc" in entry and entry["roc_auc"] is None:
            entry["pr_auc"] = None
    if fraction_folder and not (fraction and n_train):
        return "no training fraction or number of training samples"
    folder = path.parent.parent.name if fraction_folder else "fraction_100pct"
    if fraction and folder != f"fraction_{format_fraction_tag(fraction)}":
        return f"its training fraction {fraction} isn't the folder's"
    model = path.parent.name
    if model not in arms:
        raise ValueError(f"{path}: model {model!r} has no arm; add it to the arms file")
    fraction = fraction if fraction_folder else None
    return _Run(model, arms[model], path.parent, version, scores, fraction, n_train)


def _read_results(
    results_dir: str | Path, arms: Mapping[str, str]
) -> tuple[dict[Path, list[_Run]], dict[Path, set[str]], list[str]]:
    """The usable results by the folder that holds the models, and what is left out.

    Between them, the models of each folder that should have a result but have no
    usable one.
    """
    root = Path(results_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"no results folder {root}")
    groups: dict[Path, list[_Run]] = {}
    unusable: dict[Path, set[str]] = {}
    left_out = []

    def leave_out(path: Path, reason: str) -> None:
        left_out.append(f"{path.relative_to(root).as_posix()}: {reason}")

    paths = set(root.rglob("result.json"))  # doesn't follow links, but the others do
    paths.update(root.glob("*/*/*/result.json"), root.glob("*/*/*/*/result.json"))
    for path in sorted(paths):
        parts = path.relative_to(root).parts
        fractions = [i for i, part in enumerate(parts) if part.startswith("fraction_")]
        if (len(parts), fractions) in ((4, []), (5, [2])):
            run = _read_run(path, bool(fractions), arms)
        else:
            run = "unexpected path"
        if isinstance(run, str):
            leave_out(path, run)
            unusable.setdefault(path.parent.parent, set()).add(path.parent.name)
        else:
            groups.setdefault(path.parent.parent, []).append(run)
    fraction_folders = set(root.glob("*/*/fraction_*"))
    for path in sorted({*root.glob("*"), *root.glob("*/*"), *fraction_folders}):
        # A link to a missing folder is neither a file nor a folder.
        if not path.is_file() and not os.access(path, os.R_OK | os.X_OK):
            leave_out(path, "can't be read")
    models = {*root.glob("*/*/*"), *root.glob("*/*/fraction_*/*")} - fraction_folders
    for path in sorted(models - {path.parent for path in paths}):
        if path.parent.name == "dev":
            continue  # test runs, named above
        if path.name in arms or not path.is_file():
            reason = "a failed or unfinished run, or no access"
            leave_out(path, f"no readable result.json ({reason})")
            unusable.setdefault(path.parent, set()).add(path.name)
    if not groups:
        raise ValueError(
            f"no usable <dataset>/<task>/<model>/result.json in {root}"
            + "".join(f"\n- {line}" for line in left_out)
        )
    return groups, unusable, left_out


def _load_predictions(run: _Run, part: str) -> tuple[dict[str, _Part], str | None]:
    """The saved ``part`` of every seed that has it, and what is wrong with the others."""
    loaded, problem = {}, None
    for seed in run.scores:
        path = run.folder / f"seed{seed}" / "predictions.npz"
        try:
            with np.load(path, allow_pickle=False) as arrays:
                if part == "val" and "val_y_prob" not in arrays:
                    raise FileNotFoundError  # an AutoImprover arm saves none
                patient_ids = arrays[f"{part}_patient_ids"]
                y_true, y_prob = (
                    arrays[f"{part}_{name}"].astype(float, casting="safe")
                    for name in ("y_true", "y_prob")
                )
            shapes = {patient_ids.shape, y_true.shape, y_prob.shape}
            if shapes != {(y_true.size,)} or not y_true.size:
                raise ValueError(
                    "it needs one patient, label and probability per sample"
                )
            if not np.isin(y_true, (0, 1)).all() or not np.isfinite(y_prob).all():
                raise ValueError("a label isn't 0 or 1, or a probability is undefined")
        except FileNotFoundError:
            problem = problem or NO_PREDICTIONS
        except Exception as error:  # noqa: BLE001 (NumPy raises many types)
            logger.warning(f"{path} can't be used: {error!r}")
            problem = DAMAGED
        else:
            # Equal scores share a rank.
            _, rank = np.unique(y_prob, return_inverse=True)
            loaded[seed] = patient_ids, y_true, rank
    if loaded and problem == NO_PREDICTIONS:
        problem = "predictions missing in some seeds"
    return loaded, problem


# Comparisons
def _score(metric: str, y_true: np.ndarray, rank: np.ndarray) -> float:
    """AUROC or average precision, or NaN if it is undefined.

    The same values as ``binary_metrics_fn``, but a bootstrap scores thousands of
    draws, so this doesn't sort the scores or check the inputs again each time.
    """
    pos, neg = np.bincount(rank, y_true), np.bincount(rank, 1 - y_true)
    n_pos, n_neg = pos.sum(), neg.sum()
    if not n_pos or not n_neg:
        return math.nan
    if metric == "roc_auc":
        return float(pos @ (np.cumsum(neg) - neg / 2) / (n_pos * n_neg))
    pos, neg = pos[::-1], neg[::-1]  # from the highest score down
    # Some of the first ranks may not be drawn at all, so there is nothing to divide.
    n_above = np.maximum(np.cumsum(pos + neg), 1)
    return float(pos @ (np.cumsum(pos) / n_above) / n_pos)


def _interval(result: Mapping[str, float]) -> dict[str, float | None]:
    return {  # adding 0 turns -0.0 into 0.0
        key: round(result[key], 10) + 0.0 if math.isfinite(result[key]) else None
        for key in ("estimate", "lower", "upper")
    }


def _pooled(
    metric: str, a: dict[str, _Part], b: dict[str, _Part] | None, n_boot: int
) -> dict[str, float | None]:
    """The interval of the mean over the seeds of ``a``, or of a minus b.

    Patients are drawn across all seeds, so a patient who is in several test
    parts is drawn for all of them at once.
    """
    seeds = np.concatenate([np.full(len(a[s][1]), i) for i, s in enumerate(a)])

    def stacked(parts: dict[str, _Part], column: int) -> np.ndarray:
        return np.concatenate([parts[seed][column] for seed in a])

    def mean_over_seeds(y_true: np.ndarray, scored: np.ndarray) -> float:
        rank, seed = scored.T
        parts = [seed == i for i in range(len(a))]
        return float(np.mean([_score(metric, y_true[p], rank[p]) for p in parts]))

    y_true, options = stacked(a, 1), {"groups": stacked(a, 0), "n_boot": n_boot}
    # The bootstrap only picks rows, so each row can hold a rank and its seed.
    scored = [np.column_stack([stacked(p, 2), seeds]) for p in (a, b) if p is not None]
    if b is None:
        return _interval(bootstrap_ci(y_true, scored[0], mean_over_seeds, **options))
    return _interval(paired_bootstrap_diff(y_true, *scored, mean_over_seeds, **options))


def _candidates(runs: Iterable[_Run], arm: str) -> list[_Run]:
    """The models that can stand for an arm.

    One with too few seeds can't be tested, so it only counts if none has enough.
    """
    runs = [run for run in runs if run.arm == arm]
    return [run for run in runs if len(run.scores) >= MIN_SEEDS] or runs


def _choose(
    candidates: Sequence[_Run], validation: Mapping[str, dict[str, _Part]]
) -> tuple[_Run, str]:
    """An arm's best model, and how it was chosen. The first one wins a tie."""
    if len(candidates) == 1:
        return candidates[0], "only usable model"

    def best(aurocs: Sequence[Sequence[float]]) -> _Run:
        means = [sum(a) / len(a) if a else -math.inf for a in aurocs]
        # A tie isn't decided by the last digit of a sum.
        tied = [mean >= max(means) - 1e-9 for mean in means]
        return candidates[tied.index(True)]

    shared = [s for s in candidates[0].scores if all(s in c.scores for c in candidates)]
    parts = [validation[run.model] for run in candidates]
    complete = all(seed in part for part in parts for seed in shared)
    same = all(_same_patients(parts[0], part) for part in parts)
    if shared and complete and same:
        aurocs = [[_score("roc_auc", *part[s][1:]) for s in shared] for part in parts]
        if np.isfinite(aurocs).all():
            return best(aurocs), "validation"
    # In a seed where nobody has the outcome, no model has a score.
    defined = [
        {s: v["roc_auc"] for s, v in run.scores.items() if v["roc_auc"] is not None}
        for run in candidates
    ]
    shared = [s for s in defined[0] if all(s in scores for scores in defined)]
    return best([[scores[s] for s in shared or scores] for scores in defined]), "test"


def _test_predictions(run: _Run) -> dict[str, _Part] | str:
    """The test predictions, if they give the scores in ``result.json``."""
    test, problem = _load_predictions(run, "test")
    if problem:
        return problem
    for seed, scores in run.scores.items():
        for metric in METRICS.keys() & scores.keys():
            found = _score(metric, *test[seed][1:])
            saved = math.nan if scores[metric] is None else scores[metric]
            if not np.isclose(found, saved, rtol=0, atol=TOLERANCE, equal_nan=True):
                return "saved predictions don't match result.json"
    return test


def _patients(part: _Part) -> tuple[int, int, int]:
    """The number of patients: all, with and without the outcome."""
    patient_ids, y_true, _ = part
    return tuple(
        len(np.unique(ids))
        for ids in (patient_ids, patient_ids[y_true == 1], patient_ids[y_true == 0])
    )


def _shown_counts(part: _Part) -> dict[str, int | None]:
    """The numbers of patients; None where one is or reveals a small group."""
    n, with_outcome, _ = _patients(part)
    small = any(0 < size < MIN_CELL for size in (with_outcome, n - with_outcome))
    return {
        "patients": None if n < MIN_CELL else n,
        "with_outcome": None if small else with_outcome,
    }


def _same_patients(a: Mapping[str, _Part], b: Mapping[str, _Part]) -> bool:
    """Whether two models' shared seeds have the same patients and labels, in order."""
    return all(
        np.array_equal(a[seed][column], b[seed][column])
        for seed in a.keys() & b.keys()
        for column in (0, 1)  # patients, labels
    )


def _cannot_compare(metric: str, a: _Best, b: _Best) -> str | None:
    """Why there is no paired difference, if there is none."""
    for best in (a, b):
        if isinstance(best.test, str):
            return f"{best.run.model}: {best.test}"
    if any(metric not in s for best in (a, b) for s in best.run.scores.values()):
        return f"result.json has no {metric}"
    if a.test.keys() != b.test.keys():
        return "different seeds"
    return None if _same_patients(a.test, b.test) else "different test samples"


def _too_small(test: Mapping[str, _Part]) -> str | None:
    """Why the test parts are too small to name a winner, if they are."""
    if len(test) < MIN_SEEDS:
        return f"fewer than {MIN_SEEDS} seeds"
    if any(min(_patients(part)[1:]) < MIN_PATIENTS for part in test.values()):
        few = f"fewer than {MIN_PATIENTS} patients with or without the outcome"
        return f"a test part has {few}"
    return None


def _side(interval: Mapping[str, float]) -> int:
    """1 if the interval is above 0, -1 if it is below 0, else 0."""
    return int(interval["lower"] > 0) - int(interval["upper"] < 0)


def _verdict(
    a: _Best, b: _Best, difference: Mapping[str, Any], seeds: Mapping[str, Any]
) -> tuple[str | None, str]:
    """The winning arm, if any, and the result in words."""
    sides = {_side(interval) for interval in seeds.values()}
    if sides not in ({1}, {-1}):
        if not _side(difference):
            return None, "no clear difference"
        every = "but not every seed's does on the same side"
        return None, f"not marked: the interval excludes 0, {every}"
    best = a if sides == {1} else b
    if best.chosen_by == "test":
        return None, f"not marked: the {best.run.arm} model was chosen on test results"
    return best.run.arm, f"{best.run.arm} wins in every seed"


def _compare_pair(metric: str, a: _Best, b: _Best, n_boot: int) -> dict[str, Any]:
    """The paired comparison of two arms' best models on one metric."""
    difference, seeds, winner = None, {}, None
    reason = _cannot_compare(metric, a, b)
    if reason is None:
        difference = _pooled(metric, a.test, b.test, n_boot)
        for seed, part in a.test.items():
            one_seed = {seed: part}, {seed: b.test[seed]}
            seeds[seed] = _pooled(metric, *one_seed, n_boot)
        reason = a.doubt or b.doubt or _too_small(a.test)
    if reason is None:
        winner, result = _verdict(a, b, difference, seeds)
    else:
        result = f"not tested: {reason}"
    return {
        "arms": [a.run.arm, b.run.arm],
        "metric": metric,
        "difference": difference,
        "seeds": seeds,
        "winner": winner,
        "result": result,
    }


def _compare_group(best: Mapping[str, _Best], n_boot: int) -> dict[str, Any]:
    """Compares the arms' best models; holds aggregates only."""
    entries = {}
    for arm, model in best.items():
        entries[arm] = {"model": model.run.model, "chosen_by": model.chosen_by}
        for metric in METRICS:
            usable = isinstance(model.test, dict) and model.run.mean(metric) is not None
            interval = _pooled(metric, model.test, None, n_boot) if usable else None
            entries[arm][metric] = interval
    used = [model.test for model in best.values() if not isinstance(model.test, str)]
    same = all(
        used[0].keys() == test.keys() and _same_patients(used[0], test) for test in used
    )
    counted = used[0].items() if used and same else ()
    return {
        "n_boot": int(n_boot),
        "best": entries,
        "test_parts": {seed: _shown_counts(part) for seed, part in counted},
        "pairs": [
            _compare_pair(metric, a, b, n_boot)
            for metric in METRICS
            for a, b in combinations(best.values(), 2)
        ],
    }


def _digest(comparison: Mapping[str, Any], runs: Sequence[_Run]) -> str:
    """A checksum of a comparison and all it was made from.

    It shows that the results or the rule changed since, that somebody edited the
    file, or that Git merged it from two.
    """
    content = {key: comparison[key] for key in comparison if key != "digest"}
    inputs = sorted([run.model, run.arm, run.version, run.scores] for run in runs)
    text = json.dumps([RULE, content, inputs], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def _saved_comparison(
    path: Path, runs: Sequence[_Run], unusable: dict[str, str]
) -> tuple[dict[str, Any] | None, set[str]]:
    """The saved comparison, if it fits the results, and what it was made from."""
    if not path.exists():
        return None, set()
    made_from = {f"{run.model}/test" for run in runs}  # if the file doesn't tell
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        made_from = set(saved["predictions"])
        # Copies of the results may lack the empty folder of a failed model.
        old = saved["unusable"]
        gone = {m: old[m] for m in old if not os.path.lexists(path.parent / m)}
        made_from |= gone.keys()
        known = unusable.items() <= saved["unusable"].items()
        if known and saved["digest"] == _digest(saved, runs):
            return saved, made_from
        unusable |= gone  # they still count
    except (AttributeError, LookupError, OSError, TypeError, ValueError):
        pass  # unreadable or damaged
    return None, made_from


def _comparison(
    folder: Path, runs: Sequence[_Run], unusable: dict[str, str], n_boot: int
) -> tuple[dict[str, Any], list[str]]:
    """Compares the arms and saves the result, or reads what was saved before.

    A saved comparison may come from predictions that someone else has, so it is only
    replaced where all that it was made from is. There, it is made again
    if anything changed or for a larger ``n_boot``.

    Also returns what couldn't be used.
    """
    tests, validation, left_out, available = {}, {}, [], set()
    for run in runs:
        tests[run.model] = problem = _test_predictions(run)
        if isinstance(problem, str):  # then all may be from another run
            validation[run.model] = {}
        else:
            available.add(f"{run.model}/test")
            validation[run.model], problem = _load_predictions(run, "val")
            if problem is None:
                available.add(f"{run.model}/val")
            elif problem != NO_PREDICTIONS:
                problem += " for validation"
        if problem not in (None, NO_PREDICTIONS):
            left_out.append(f"{run.model}: {problem}")

    path = folder / COMPARISONS
    saved, made_from = _saved_comparison(path, runs, unusable)
    missing = ", ".join(sorted(map(str, made_from - available)))
    needed = f"a new one needs these predictions and folders: {missing}"
    if saved:
        same = available == made_from and unusable == saved["unusable"]
        if missing or (same and n_boot <= saved["n_boot"]):
            if available - made_from or unusable != saved["unusable"]:
                left_out.append(f"{COMPARISONS} was kept; {needed}")
            return saved, left_out

    best = {}
    for arm in ARMS:
        if candidates := _candidates(runs, arm):
            run, chosen_by = _choose(candidates, validation)
            failed = [m for m in unusable if unusable[m] == arm]
            doubts = [f"{model} has no usable result.json" for model in failed]
            few = [r.model for r in runs if r.arm == arm and r not in candidates]
            doubts += [f"{model} has fewer than {MIN_SEEDS} seeds" for model in few]
            found = {c.model: tests[c.model] for c in candidates}
            doubts += [
                f"{m}: {test}" for m, test in found.items() if isinstance(test, str)
            ]
            if not doubts and len(found) > 1:
                if len(set.intersection(*map(set, found.values()))) < MIN_SEEDS:
                    doubts = [f"the {arm} models share fewer than {MIN_SEEDS} seeds"]
                elif not all(starmap(_same_patients, combinations(found.values(), 2))):
                    doubts = [f"the {arm} models have different test samples"]
            doubt = doubts[0] if doubts else None
            best[arm] = _Best(run, chosen_by, tests[run.model], doubt)
    if available:
        logger.info(f"comparing the arms in {folder}")
    comparison = _compare_group(best, n_boot)
    comparison["predictions"] = sorted(available)
    comparison["unusable"] = unusable
    comparison["digest"] = _digest(comparison, runs)
    if missing:
        needed += " (or delete the file)" if available else ""
        left_out.append(f"{COMPARISONS} is out of date or damaged; {needed}")
    elif available:
        try:
            _write_json(path, comparison)
        except OSError as error:
            left_out.append(f"{COMPARISONS} couldn't be saved: {error.strerror}")
    return comparison, left_out


# Report
@dataclass(frozen=True)
class _Group:
    """The results and comparisons of one task, or of one of its training fractions."""

    dataset: str
    task: str
    fraction: float | None
    runs: dict[str, _Run]
    comparison: dict[str, Any]

    @property
    def name(self) -> str:
        name = f"{self.dataset}/{self.task}"
        if self.fraction is not None:
            name += f" with {self.fraction * 100:g}% of the training patients"
        return name

    def best(self, arm: str) -> _Run | None:
        entry = self.comparison["best"].get(arm)
        return self.runs[entry["model"]] if entry else None

    def chosen_by(self, arm: str) -> str:
        return self.comparison["best"][arm]["chosen_by"]

    @property
    def has_intervals(self) -> bool:
        best = self.comparison["best"].values()
        return any(entry[metric] for entry in best for metric in METRICS)

    def wins(self, arm: str, metric: str) -> bool:
        """Whether the arm beats both other arms."""
        pairs = self.comparison["pairs"]
        winners = [pair["winner"] for pair in pairs if pair["metric"] == metric]
        return winners.count(arm) == len(ARMS) - 1

    def differences(self, pair: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
        """The pair's difference and interval by seed, and over all seeds.

        Without intervals, they are the differences of the saved scores. There is
        none over all seeds if the models have different ones.
        """
        if pair["difference"]:
            return {**pair["seeds"], "all": pair["difference"]}
        a, b = (self.best(arm) for arm in pair["arms"])
        metric = pair["metric"]
        scores = {
            seed: (a.scores[seed].get(metric), b.scores[seed].get(metric))
            for seed in a.scores
            if seed in b.scores
        }
        same = a.scores.keys() == b.scores.keys()
        scores["all"] = (a.mean(metric), b.mean(metric)) if same else (None, None)
        empty = {"lower": None, "upper": None}
        return {
            seed: {"estimate": None if None in (x, y) else x - y, **empty}
            for seed, (x, y) in scores.items()
        }


def _gaps(group: _Group) -> list[str]:
    """What is missing or doesn't fit in one group."""
    needed = list(ARMS) if group.fraction is None else FIGURE_ARMS
    lines = [f"{group.name}: no {arm} model" for arm in needed if not group.best(arm)]
    sizes = {run.model: run.n_train for arm in needed if (run := group.best(arm))}
    if len(set(sizes.values())) > 1:
        numbers = ", ".join(f"{model}: {size:.10g}" for model, size in sizes.items())
        lines.append(f"{group.name}: not the same data, {numbers} training samples")
    for model, run in group.runs.items():
        if len(run.scores) < MIN_SEEDS:
            lines.append(f"{group.name}: {model} has fewer than {MIN_SEEDS} seeds")
        for metric in (*METRICS, "ECE"):
            missing = [s for s, scores in run.scores.items() if metric not in scores]
            undefined = [s for s, v in run.scores.items() if v.get(metric, 0) is None]
            for problem, seeds in (("no", missing), ("undefined", undefined)):
                if seeds:
                    where = f"{model} has {problem} {metric} in seed {', '.join(seeds)}"
                    lines.append(f"{group.name}: {where}")
    return lines


def _table_rows(groups: Sequence[_Group]) -> list[dict[str, Any]]:
    """The rows of ``main_table.csv``."""
    rows = []
    for group in groups:
        for arm in ARMS:
            row = {"dataset": group.dataset, "task": group.task, "arm": arm}
            if run := group.best(arm):
                row["model"], row["chosen_by"] = run.model, group.chosen_by(arm)
                row["n_seeds"], row["ece"] = len(run.scores), run.mean("ECE")
                for metric in METRICS:
                    interval = group.comparison["best"][arm][metric] or {}
                    row[metric] = run.mean(metric)
                    row[f"{metric}_lower"] = interval.get("lower")
                    row[f"{metric}_upper"] = interval.get("upper")
                    row[f"{metric}_winner"] = "yes" if group.wins(arm, metric) else None
            rows.append({column: row.get(column) for column in TABLE_COLUMNS})
    return rows


def _comparison_rows(groups: Sequence[_Group]) -> list[dict[str, Any]]:
    """The rows of ``comparisons.csv``."""
    rows = []
    for group in groups:
        for pair in group.comparison["pairs"]:
            a, b = (group.best(arm) for arm in pair["arms"])
            labels = None if group.fraction is None else (a.n_train + b.n_train) / 2
            row = [group.dataset, group.task, group.fraction, labels, pair["metric"]]
            for run in (a, b):
                row += [run.arm, run.model, group.chosen_by(run.arm)]
            for seed, interval in group.differences(pair).items():
                numbers = (interval[key] for key in ("estimate", "lower", "upper"))
                result = pair["result"] if seed == "all" else None
                values = [*row, seed, *numbers, result]
                rows.append(dict(zip(COMPARISON_COLUMNS, values, strict=True)))
    return rows


def _csv_text(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    def cell(value: Any) -> Any:
        return f"{value:.6f}" if isinstance(value, float) else value

    text = io.StringIO()
    writer = csv.DictWriter(text, columns, lineterminator="\n")
    writer.writeheader()
    writer.writerows({key: cell(value) for key, value in row.items()} for row in rows)
    return text.getvalue()


def _with_interval(
    value: float | None, lower: float | None, upper: float | None
) -> str:
    if value is None:
        return "n/a"
    if lower is None or upper is None:
        return f"{_short(value)} (no interval)"
    return f"{_short(value)} ({_short(lower)} to {_short(upper)})"


def _short(value: float) -> str:
    """Three decimals, or one digit where they would hide which side of 0 it is on."""
    return f"{value:.1g}" if 0 < abs(value) < 0.0005 else f"{value:.3f}"


def _markdown_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["", *(f"| {' | '.join(line)} |" for line in lines), ""]


def _main_table(group: _Group) -> list[list[str]]:
    """One group's rows of the main table, to read."""
    rows = []
    for row in _table_rows([group]):
        arm, model, chosen_by = row["arm"], row["model"] or "none", row["chosen_by"]
        if chosen_by in ("validation", "test"):
            candidates = _candidates(group.runs.values(), arm)
            chosen_by += f", from {', '.join(run.model for run in candidates)}"
        cells = [group.dataset, group.task, ARMS[arm], model, chosen_by or ""]
        for metric in METRICS:
            bounds = row[f"{metric}_lower"], row[f"{metric}_upper"]
            text = _with_interval(row[metric], *bounds)
            cells.append(f"**{text}** (winner)" if row[f"{metric}_winner"] else text)
        rows.append([*cells, "n/a" if row["ece"] is None else f"{row['ece']:.3f}"])
    return rows


def _comparison_table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """The paired comparisons over all seeds, to read."""
    header = ["Dataset", "Task", "Metric", "Models", "Difference (95% CI)", "Result"]
    by_size = bool(rows) and rows[0]["training_fraction"] is not None
    if by_size:
        header.insert(2, "Training samples")
    lines = []
    for row in rows:
        models = [
            row[f"model_{side}"]
            + (" (chosen on test)" if row[f"chosen_by_{side}"] == "test" else "")
            for side in "ab"
        ]
        cells = [
            row["dataset"],
            row["task"],
            METRICS[row["metric"]],
            " minus ".join(models),
            _with_interval(row["difference"], row["lower"], row["upper"]),
            row["result"],
        ]
        if by_size:
            share = f"{row['training_fraction'] * 100:g}%"
            cells.insert(2, f"{row['training_samples']:.0f} ({share})")
        lines.append(cells)
    return _markdown_table(header, lines)


def _markdown(
    groups: Sequence[_Group],
    comparisons: Sequence[Mapping[str, Any]],
    left_out: Sequence[str],
) -> str:
    """The main table to read, with everything needed to interpret it."""
    main = [group for group in groups if group.fraction is None]
    pooled = [row for row in comparisons if row["seed"] == "all"]
    header = ["Dataset", "Task", "Arm", "Best model", "Chosen by"]
    header += ["AUROC (95% CI)", "AUPRC (95% CI)", "ECE"]
    lines = ["# RQ1 main table"]
    lines += _markdown_table(
        header, [row for group in main for row in _main_table(group)]
    )

    lines += ["## Paired comparisons"]
    lines += _comparison_table([r for r in pooled if r["training_fraction"] is None])
    smaller = [r for r in pooled if r["training_fraction"] is not None]
    if smaller:
        lines += ["## Paired comparisons by number of training samples"]
        lines += _comparison_table(smaller)

    hidden = f"a number below {MIN_CELL} or one that would reveal it"
    sizes = []
    for group in main:
        if group.has_intervals and not group.comparison["test_parts"]:
            sizes.append(f"- {group.name}: not the same samples for every arm")
        for seed, counts in group.comparison["test_parts"].items():
            n, outcome = (
                hidden if counts[key] is None else counts[key]
                for key in ("patients", "with_outcome")
            )
            sizes.append(
                f"- {group.name}, seed {seed}: {n}, with the outcome: {outcome}"
            )
    if sizes:
        lines += ["## Test patients", "", *sizes, ""]

    tested = sum(not row["result"].startswith("not tested") for row in pooled)
    used = [group.comparison["n_boot"] for group in groups if group.has_intervals]
    resamples = " or ".join(map(str, sorted(set(used))))
    lines += [
        "## How to read this",
        "",
        "- Scores are means over the seeds. Every label counts once, so patients with",
        "  several stays or labeled hours count more. The chance level of AUPRC is the",
        "  share of positive labels, not of patients.",
    ]
    if used:
        lines += [
            "- Intervals are 95% bootstrap intervals of that mean, from",
            f"  {resamples} resamples of whole patients. Resamples with only one class in a",
            "  seed are left out. The intervals are for these trained models: training",
            "  variation is not included.",
            "- The winner on a metric beats both other arms, each time with a paired",
            "  interval that excludes 0 in every seed. No mark doesn't mean the arms are",
            "  equal, and a mark doesn't say that the difference is large.",
            "- With few patients with the outcome, intervals tend to be too narrow. Those of",
            "  AUPRC then also tend to sit too high.",
            f"- {tested} paired comparisons were tested, not corrected for multiple testing.",
        ]
    else:
        lines += [
            "- There are no intervals over all seeds and no tests: they need usable",
            "  predictions, with both classes in every seed.",
        ]
    lines += [
        "- An arm's best model is the one with the highest validation AUROC over the",
        "  seeds its models share, also for AUPRC. So another model of the arm can have a",
        "  higher AUPRC, even than the winner. A model with fewer than 3 seeds is only",
        "  chosen if no model of its arm has 3.",
        "- ECE: lower is better. It has no interval and is not tested.",
    ]
    if any(
        e["chosen_by"] == "test" for g in groups for e in g.comparison["best"].values()
    ):
        lines += [
            "- A model chosen by test is its arm's best on the test results, because the",
            "  arm has no usable validation predictions for the same seeds and samples. So",
            "  its score is optimistic, and it can't be marked as winner.",
        ]
    lines += ["", "## Not used or missing", ""]
    lines += [f"- {line}" for line in left_out] or ["Nothing."]
    return "\n".join(lines) + "\n"


def _draw_panel(ax: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """Draws one task's difference in one metric against the training samples."""

    def column(name: str, all_seeds: bool) -> list[float]:
        chosen = [row for row in rows if (row["seed"] == "all") == all_seeds]
        return [math.nan if row[name] is None else row[name] for row in chosen]

    x, muted = column("training_samples", True), "#666666"
    ax.axhline(0, color=muted, linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
    ax.vlines(x, column("lower", True), column("upper", True), "#257de0", zorder=2)
    ax.scatter(
        column("training_samples", False),
        column("difference", False),
        s=22,
        facecolors="white",
        edgecolors=muted,
        zorder=5,  # also visible in front of the mean
    )
    ax.plot(
        x,
        column("difference", True),
        "-o",
        color="#257de0",
        linewidth=2,
        markersize=8,
        markeredgecolor="white",
        zorder=4,
    )
    ax.set_xscale("log")
    ax.set_xticks(x, [f"{value:.0f}" for value in x])
    ax.minorticks_off()
    title = f"{rows[0]['dataset']}\n{rows[0]['task']}"
    ax.set_title(title, loc="left", fontsize=9)
    ax.set_xlabel("Number of labeled training samples", color=muted)
    ax.set_ylabel(f"{METRICS[rows[0]['metric']]} difference", color=muted)
    ax.tick_params(colors=muted, labelsize=8)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)


def _figure(rows: Sequence[Mapping[str, Any]], path: Path) -> None:
    """Draws foundation minus specialized against the training samples."""
    from matplotlib.figure import Figure

    panels: dict[tuple[str, ...], list[Mapping[str, Any]]] = {}
    for row in rows:
        key = (row["dataset"], row["task"], row["metric"])
        panels.setdefault(key, []).append(row)
    n_columns = min(4, len(panels))  # two tasks side by side
    n_rows = math.ceil(len(panels) / n_columns)
    size = (max(4 * n_columns, 9), 1 + 3 * n_rows)
    figure = Figure(figsize=size, layout="constrained")
    axes = figure.subplots(n_rows, n_columns, squeeze=False).ravel()
    for ax, panel in zip(axes, panels.values()):
        _draw_panel(ax, panel)
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    caption = (
        "Best foundation model minus best specialized model "
        "(above 0: foundation is better)\n"
        "Dots: mean over seeds. Vertical lines: 95% interval, training variation not "
        "included. Circles: single seeds.\n"
        "Validation samples are not counted. The best models are chosen again at every "
        "size.\nmain_table.md says which arm won and what wasn't tested."
    )
    if any(row["seed"] == "all" and row["lower"] is None for row in rows):
        caption += "\nDots without a line have no interval."
    if any("test" in (row["chosen_by_a"], row["chosen_by_b"]) for row in rows):
        caption += "\nSome of these models were chosen on test results."
    figure.suptitle(caption, fontsize=10)
    figure.savefig(path, dpi=150, metadata={"Software": None})


def build_arm_report(
    results_dir: str | Path,
    output_dir: str | Path,
    arms: Mapping[str, str],
    n_boot: int = 1000,
) -> dict[str, Path]:
    """Builds the RQ1 main table and figure from saved benchmark results.

    Where a benchmark saved predictions, the arms are compared on them first and
    ``comparisons.json`` is written next to the model folders.

    Writes to ``output_dir``:

    - ``main_table.csv`` and ``main_table.md``: AUROC and AUPRC with 95%
      intervals and ECE for each arm's best model, with the winning arm marked.
      The Markdown file also lists results that are missing or weren't used.
    - ``comparisons.csv``: every paired difference, by seed and over all seeds.
    - ``main_figure.png``: best foundation minus best specialized model against
      the number of labeled training samples, if both have label-efficiency
      results.

    Args:
        results_dir: Folder with ``<dataset>/<task>/<model>/result.json`` and
            ``<dataset>/<task>/fraction_<tag>/<model>/result.json``.
        output_dir: Folder for the report.
        arms: Model id to arm, see :func:`load_arms`.
        n_boot: Bootstrap resamples per interval, at least 40.

    Returns:
        File name to path.

    Raises:
        FileNotFoundError: If ``results_dir`` doesn't exist.
        ValueError: If it has no usable result, a model has no arm or an unknown
            one, or ``n_boot`` is below 40.

    Examples:
        >>> arms = load_arms("examples/rq1_arms.yaml")  # doctest: +SKIP
        >>> build_arm_report("output/rq1", "output/report", arms)  # doctest: +SKIP
    """
    if n_boot < MIN_RESAMPLES:
        raise ValueError(f"n_boot must be at least {MIN_RESAMPLES}, got {n_boot}")
    if unknown := set(arms.values()) - set(ARMS):
        raise ValueError(f"unknown arms {sorted(unknown)}; use {', '.join(ARMS)}")
    by_folder, unusable, left_out = _read_results(results_dir, arms)
    groups = []
    for folder, runs in by_folder.items():
        failed = {m: arms[m] for m in sorted(unusable.get(folder, ())) if m in arms}
        comparison, not_used = _comparison(folder, runs, failed, n_boot)
        parts = folder.relative_to(results_dir).parts
        left_out += [f"{'/'.join(parts)}: {problem}" for problem in not_used]
        by_model = {run.model: run for run in runs}
        groups.append(_Group(*parts[:2], runs[0].fraction, by_model, comparison))
    groups.sort(key=lambda group: (group.dataset, group.task, group.fraction or 0))
    for group in groups:
        left_out += _gaps(group)
    main = [group for group in groups if group.fraction is None]
    with_main = {(group.dataset, group.task) for group in main}
    for dataset, task in sorted({(g.dataset, g.task) for g in groups} - with_main):
        left_out.append(f"{dataset}/{task}: no main results, only label efficiency")
    comparisons = _comparison_rows(groups)
    for_figure = [
        row
        for row in comparisons
        if row["training_fraction"] is not None
        and [row["arm_a"], row["arm_b"]] == FIGURE_ARMS
    ]
    if not for_figure:
        left_out.append(
            "no figure: it needs label-efficiency results of a foundation and a "
            "specialized model at the same size"
        )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    texts = {
        "main_table.csv": _csv_text(_table_rows(main), TABLE_COLUMNS),
        "main_table.md": _markdown(groups, comparisons, left_out),
        "comparisons.csv": _csv_text(comparisons, COMPARISON_COLUMNS),
    }
    paths = {name: output / name for name in texts}
    for name, text in texts.items():
        paths[name].write_text(text, encoding="utf-8")
    figure_path = output / "main_figure.png"
    figure_path.unlink(missing_ok=True)  # an earlier report's
    if for_figure:
        _figure(for_figure, figure_path)
        paths[figure_path.name] = figure_path
    return paths
