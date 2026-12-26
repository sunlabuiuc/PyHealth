"""Subgroup results: the same per-group numbers for every method.

Marginal coverage can hold while a subgroup (a sex, an age band, a site) is badly
under-covered. A dataset entry that lists ``subgroups`` gets, for every method, the
error and set or interval size of each group, the worst group and the gap.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench.shared.classification import BATCH_PREFIX
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import prepare_evaluation
from pyhealth.benchmarks.cpbench.shared.reuse import patient_ids

# smaller groups are listed but do not decide the worst group or the gap
MIN_GROUP_SIZE = 30


def group_report(errors, sizes, groups, *, error_name="miscoverage", size_name="set_size",
                 min_group_size=MIN_GROUP_SIZE) -> dict:
    """Mean error and size of every group, the worst group's error and the gap.

    Args:
        errors: Error of each test row, shape (N,).
        sizes: Set size or interval width of each test row, shape (N,).
        groups: Group of each row, shape (N,).
        error_name, size_name: What the two are called in the result.
        min_group_size: Rows a group needs to count for the worst group and the gap.

    Returns:
        ``<group>/<error_name>``, ``<group>/<size_name>`` and ``<group>/n`` for every
        group, then ``worst_<error_name>`` and ``<error_name>_gap`` (largest minus
        smallest), both NaN when no group is large enough.

    Examples:
        >>> out = group_report([1, 0, 0], [2, 2, 1], ["a", "a", "b"], min_group_size=1)
        >>> out["a/miscoverage"], out["worst_miscoverage"], out["b/set_size"]
        (0.5, 0.5, 1.0)
    """
    errors, sizes = np.asarray(errors, dtype=float), np.asarray(sizes, dtype=float)
    groups = np.asarray(groups).astype(str)
    if errors.ndim != 1 or len(errors) == 0 or not errors.shape == sizes.shape == groups.shape:
        raise ValueError("errors, sizes and groups need one value per test row")
    report, large = {}, []
    for group in np.unique(groups):
        rows = groups == group
        error = float(errors[rows].mean())
        report[f"{group}/{error_name}"] = error
        report[f"{group}/{size_name}"] = float(sizes[rows].mean())
        report[f"{group}/n"] = float(rows.sum())
        if rows.sum() >= min_group_size:
            large.append(error)
    report[f"worst_{error_name}"] = max(large) if large else float("nan")
    report[f"{error_name}_gap"] = max(large) - min(large) if large else float("nan")
    return report


# generation's subgroup fields, by (cache, dataset and task, fields), then patient
_FIELDS: dict = {}


def _per_row(saved):
    """Each row's error and size, from what an adapter saved."""
    truth = saved["y_true"]
    if "y_predset" in saved:
        sets = saved["y_predset"] > 0.5
        if truth.ndim == 1 and sets.ndim == 2:
            covered = sets[np.arange(len(truth)), truth.astype(int)]
            return 1.0 - covered, sets.sum(axis=1), {}
        if truth.ndim == 2 and sets.shape == truth.shape:
            positive = truth > 0.5
            missed = (positive & ~sets).sum(axis=1) / np.maximum(positive.sum(axis=1), 1)
            return missed, sets.sum(axis=1), {"error_name": "false_negative_rate"}
    if "y_interval" in saved:
        low, high = saved["y_interval"][:, 0], saved["y_interval"][:, 1]
        outside = (truth.reshape(-1) < low) | (truth.reshape(-1) > high)
        return outside, np.maximum(high - low, 0), {"size_name": "interval_width"}
    raise ValueError("subgroups apply to prediction sets and prediction intervals")


def _match_rows(ids, reference):
    """The permutation that takes rows listed in ``ids`` order to ``reference`` order, a patient's k-th row matching its k-th row; None if they hold different rows.

    Examples:
        >>> _match_rows(["b", "a", "a"], ["a", "a", "b"]).tolist()
        [1, 2, 0]
        >>> _match_rows(["a", "b"], ["a", "c"]) is None
        True
    """
    ids, reference = [str(i) for i in ids], [str(i) for i in reference]
    if len(ids) != len(reference):
        return None

    def keyed(sequence):
        seen, out = {}, []
        for item in sequence:
            out.append((item, seen.get(item, 0)))
            seen[item] = seen.get(item, 0) + 1
        return out

    where = {key: place for place, key in enumerate(keyed(ids))}
    try:
        return np.array([where[key] for key in keyed(reference)], dtype=int)
    except KeyError:
        return None


def _same_rows(truth, base, model):
    """Whether the saved rows and the model's test rows carry the same labels."""
    if len(truth) != len(base):
        return False
    truth = np.asarray(truth, dtype=float).reshape(len(truth), -1)
    base = np.asarray(base, dtype=float).reshape(len(base), -1)
    if model.mode == "regression":  # saved in original units, the model's are scaled
        processor = model.dataset.output_processors[model.label_keys[0]]
        center, scale = getattr(processor, "center", None), getattr(processor, "scale", None)
        if center is not None and scale is not None:
            base = base * np.asarray(scale) + np.asarray(center)
    return truth.shape == base.shape and bool(np.allclose(truth, base, rtol=1e-5, atol=1e-5))


def run_with_subgroups(evaluation, cache_dir, run) -> Result:
    """Call ``run(evaluation, cache_dir)``, then report ``protocol.subgroups``.

    Each name is a sample field (it need not be a model input). The adapter runs
    without knowing about subgroups; its saved predictions are grouped afterwards, so
    no method is treated differently. Metrics are named
    ``subgroup/<field>/<group>/miscoverage`` and so on, see :func:`group_report`.
    Multilabel sets report ``false_negative_rate`` in place of miscoverage and
    intervals ``interval_width`` in place of set size; a generative method's error is
    a test patient whose set holds no admissible sample. It needs ``cache_dir``.

    Examples:
        >>> result = run_with_subgroups(evaluation, "cache", adapter.run)  # doctest: +SKIP
    """
    protocol = dict(evaluation.params["protocol"])
    fields = list(protocol.pop("subgroups", ()))
    if not fields:
        return run(evaluation, cache_dir)
    if cache_dir is None:
        raise ValueError("subgroups need a cache_dir: they read the run's saved predictions")

    inner = Evaluation({**dict(evaluation.params), "protocol": protocol})
    result = run(inner, cache_dir)
    if result.status != "success":
        return result

    with np.load(result.artifact, allow_pickle=False) as file:
        saved = {name: file[name] for name in file.files}

    if "missed" in saved:  # generation: one row per test sample, and no labels
        errors, sizes, names = saved["missed"], saved["set_size"], {}
        _, splits, _ = prepare_evaluation(inner, required=("test",), cache_dir=cache_dir)
        test = splits["test"]
        if len(test) != len(errors):
            raise ValueError("subgroups: samples and predictions are for different rows")
        # one sample per patient; each is read once per process, not once per run
        place = Evaluation({key: inner.params[key] for key in ("dataset", "task")}).id
        known = _FIELDS.setdefault((str(cache_dir), place, tuple(fields)), {})
        patients = patient_ids(test)
        for row, patient in enumerate(patients):
            if patient not in known:
                sample = test[row]
                known[patient] = {field: sample[field] for field in fields}
        groups = {field: [known[patient][field] for patient in patients] for field in fields}
        return _with_groups(result, errors, sizes, groups, names)

    _, _, model = prepare_evaluation(
        inner,
        required=("test",),
        outputs={"test": tuple(BATCH_PREFIX + field for field in fields)},
        cache_dir=cache_dir,
    )
    base = model.predictions["test"]
    order = saved.get("stream_position_row", slice(None))  # an ordered stream
    if (
        "patient_id" in saved
        and BATCH_PREFIX + "patient_id" in base
        and not _same_rows(saved["y_true"], base["y_true"][order], model)
    ):
        # an adapter that read the test split itself may visit its rows in another order than the saved base outputs: match them patient by patient
        permutation = _match_rows(saved["patient_id"], base[BATCH_PREFIX + "patient_id"][order])
        if permutation is not None:
            rows = len(permutation)
            saved = {
                name: values[permutation] if isinstance(values, np.ndarray) and len(values) == rows else values
                for name, values in saved.items()
            }
    errors, sizes, names = _per_row(saved)
    if not _same_rows(saved["y_true"], base["y_true"][order], model):
        raise ValueError("subgroups: labels and predictions are for different samples")

    groups = {field: base[BATCH_PREFIX + field][order] for field in fields}
    return _with_groups(result, errors, sizes, groups, names)


def _with_groups(result, errors, sizes, groups, names):
    metrics = {}
    for field, values in groups.items():
        report = group_report(errors, sizes, values, **names)
        metrics.update({f"subgroup/{field}/{name}": value for name, value in report.items()})

    return replace(result, metrics={**result.metrics, **metrics})
