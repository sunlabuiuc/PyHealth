"""Aggregate test-set details for the RQ7 translation analysis.

A ``result.json`` of :class:`~pyhealth.benchmarks.ModelBenchmark` holds each
seed's metric values and their mean and std. That is not enough for the RQ7
main table (``docs/research/rq7_clinical_tasks.rst``), which needs confidence
intervals, sensitivity at fixed alert rates, and an interval for the rank
correlation between tasks. All of these need the test predictions, which must
not be shared.

:class:`TranslationBenchmark` computes them where the predictions are and
saves aggregates only, under ``metadata.seeds.<seed>.translation``. Everything
else in ``result.json`` is unchanged. :func:`translation_details` does the
computation and can be called on predictions from any other runner.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, override

import numpy as np

from pyhealth.metrics.binary import binary_metrics_fn
from pyhealth.metrics.bootstrap import _resample_indices
from pyhealth.metrics.clinical import MIN_CELL, alert_rate_metrics

from .base import Evaluation, Result
from .model import ModelBenchmark, _resolve_or_callable, deep_merge

logger = logging.getLogger(__name__)

ALERT_RATES = (0.05, 0.10, 0.20)
RANK_METRICS = ("roc_auc", "pr_auc")
CALIBRATION_METRICS = ("ECE", "calibration_slope")
_MODES = ("binary", "timeseries_binary")


def _rounded(value: float) -> float | None:
    """Four decimals, or None when undefined (JSON has no NaN)."""
    return round(float(value), 4) if math.isfinite(value) else None


def _interval(estimate: float, draws: Sequence[float], alpha: float) -> dict[str, Any]:
    finite = np.asarray(draws, dtype=float)
    finite = finite[np.isfinite(finite)]
    lower, upper = math.nan, math.nan
    if finite.size:
        lower, upper = np.quantile(finite, [alpha / 2, 1 - alpha / 2])
    return {
        "estimate": _rounded(estimate),
        "lower": _rounded(lower),
        "upper": _rounded(upper),
    }


def _cohort_digest(y_true: np.ndarray, patients: np.ndarray) -> str:
    """Short unkeyed hash of the test set's patients and labels, in any order."""
    rows = sorted(f"{p}\t{int(y)}" for p, y in zip(patients.tolist(), y_true.tolist()))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()[:16]


def translation_details(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    patient_ids: Sequence[Any],
    *,
    seed: int = 0,
    n_boot: int = 500,
    alert_rates: Sequence[float] = ALERT_RATES,
    min_count: int = MIN_CELL,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Metrics with patient-level bootstrap intervals, as aggregates only.

    Whole patients are resampled. The draws depend only on ``seed`` and the
    set of patients, so models tested on the same patients with the same
    ``seed`` share their draws, whatever the order of their samples. This is
    what lets :mod:`~pyhealth.benchmarks.translation_report` bootstrap a
    ranking of models from their separate ``result.json`` files.

    What is saved about small groups: with fewer than ``min_count`` patients
    with, or without, the outcome, nothing is. An alert rate that
    :func:`~pyhealth.metrics.clinical.alert_rate_metrics` withholds has no
    sensitivity, no interval and no draws. Sample and patient counts, risk
    thresholds and predictions are never saved. The saved draws are of AUROC
    and AUPRC over the whole test set only, rounded to four decimals. (The
    plain metrics that :class:`~pyhealth.benchmarks.ModelBenchmark` always
    saves are a separate entry, and stay in ``result.json`` either way.)

    Args:
        y_true: Binary labels, one per sample (or per time step).
        y_prob: Predicted risks.
        patient_ids: Patient of each sample.
        seed: Seed of the bootstrap; use the split seed.
        n_boot: Number of draws.
        alert_rates: Shares of samples to flag.
        min_count: Smallest number of patients that may be reported on.
        alpha: 1 - confidence level.

    Returns:
        The aggregates below, or ``{"suppressed": True}`` when the test set is
        too small.

        - ``cohort``: a digest of the test patients and their labels, to check
          that two models were tested on the same ones. It is an unkeyed hash,
          so whoever has a list of patient ids and labels can check whether it
          is this test set.
        - ``n_boot`` and ``prevalence``.
        - ``metrics``: ``roc_auc``, ``pr_auc``, ``ECE`` and
          ``calibration_slope``, each ``{"estimate", "lower", "upper"}``.
        - ``alerts``: the same for the sensitivity per alert rate
          (``"top 10%"``), with its ``"rate"``. A withheld one is only
          ``{"rate", "suppressed": True}``.
        - ``replicates``: the draws of ``roc_auc`` and ``pr_auc``, in draw
          order, as one space-separated string each (``nan`` for a draw
          with one class).

    Raises:
        ValueError: If the inputs differ in length, the labels are not 0 or 1,
            or a risk is not finite.

    Examples:
        >>> y = [0, 1] * 20
        >>> risk = [0.2, 0.7, 0.4, 0.3] * 10
        >>> out = translation_details(y, risk, range(40), n_boot=20)
        >>> out["metrics"]["roc_auc"]["estimate"]
        0.75
        >>> translation_details(y[:10], risk[:10], range(10))
        {'suppressed': True}
    """
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    patients = np.asarray([str(p) for p in patient_ids])
    if not len(y_true) == len(y_prob) == len(patients):
        raise ValueError(
            "y_true, y_prob and patient_ids must have the same length, got "
            f"{len(y_true)}, {len(y_prob)} and {len(patients)}"
        )
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("y_true must hold 0 or 1")
    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob must be finite")
    if n_boot < 1:
        raise ValueError(f"n_boot must be at least 1, got {n_boot}")

    with_outcome = len(np.unique(patients[y_true == 1]))
    without_outcome = len(np.unique(patients[y_true == 0]))
    if min(with_outcome, without_outcome) < max(min_count, 1):
        return {"suppressed": True}

    names = [*RANK_METRICS, *CALIBRATION_METRICS]
    estimates = binary_metrics_fn(y_true, y_prob, metrics=names)
    alerts = alert_rate_metrics(
        y_true, y_prob, alert_rates, min_count=min_count, groups=patients
    )
    shown = {k: a["rate"] for k, a in alerts.items() if not a.get("suppressed")}

    # Not bootstrap_ci: it returns the bounds but not the draws, which are saved
    # here to bootstrap the ranking of separately run models, and it drops draws
    # with one class instead of keeping their place. It also takes one metric per
    # call, so it would resample for each of them. The resampling is the same, so
    # the intervals are too.
    draws: dict[str, list[float]] = {name: [] for name in [*names, *shown]}
    for idx in _resample_indices(len(y_true), patients, n_boot, seed):
        y, p = y_true[idx], y_prob[idx]
        if np.unique(y).size < 2:  # kept as NaN, so draws stay aligned
            for values in draws.values():
                values.append(math.nan)
            continue
        for name, value in binary_metrics_fn(y, p, metrics=names).items():
            draws[name].append(float(value))
        for key, row in alert_rate_metrics(y, p, list(shown.values()), 0).items():
            draws[key].append(row["sensitivity"])

    return {
        "cohort": _cohort_digest(y_true, patients),
        "n_boot": n_boot,
        "prevalence": _rounded(y_true.mean()),
        "metrics": {
            name: _interval(estimates[name], draws[name], alpha) for name in names
        },
        "alerts": {
            key: {
                "rate": row["rate"],
                **_interval(row["sensitivity"], draws[key], alpha),
            }
            if key in shown
            else {"rate": row["rate"], "suppressed": True}
            for key, row in alerts.items()
        },
        "replicates": {
            name: " ".join(f"{value:.4f}" for value in draws[name])
            for name in RANK_METRICS
        },
    }


def _pooled(
    y_true: Any, y_prob: Any, patient_ids: Sequence[Any]
) -> tuple[np.ndarray, np.ndarray, list[Any]]:
    """One row per label: the steps of a time-series sample keep its patient."""
    if len(y_true) != len(patient_ids):
        raise ValueError(
            f"{len(patient_ids)} patient ids for {len(y_true)} samples"
        )
    steps = [np.asarray(y).reshape(-1) for y in y_true]
    risks = [np.asarray(p).reshape(-1) for p in y_prob]
    patients = [p for p, y in zip(patient_ids, steps) for _ in range(len(y))]
    return np.concatenate(steps), np.concatenate(risks), patients


def _has_binary_label(task_cfg: Mapping[str, Any]) -> bool:
    """Whether an output of the configured task is a binary label."""
    task = _resolve_or_callable(task_cfg["target"])(**task_cfg.get("params", {}))
    specs = [s[0] if isinstance(s, tuple) else s for s in task.output_schema.values()]
    return any(
        (spec if isinstance(spec, str) else getattr(spec, "mode", None)) in _MODES
        for spec in specs
    )


class TranslationBenchmark(ModelBenchmark):
    """A :class:`ModelBenchmark` whose results also hold :func:`translation_details`.

    For binary tasks (one label per sample, or per time step) each seed's
    entry in ``result.json`` gets a ``translation`` key. Other tasks, and all
    other keys, are as in :class:`ModelBenchmark`.

    :class:`ModelBenchmark` does not hand out the test predictions, so each
    trained model is rebuilt from its saved checkpoint and run on the test set
    once more. Its test loss must match the one the benchmark measured,
    otherwise the run fails instead of describing another model.
    :class:`~pyhealth.autoimprove.AutoImprover` arms return their test
    predictions, which are used directly.

    A saved result of the same ``version`` is reused as in
    :class:`ModelBenchmark`, unless its task has a binary label and a seed has
    no ``translation`` key, as after a plain :class:`ModelBenchmark` run in the
    same folder. That model is trained again, and its run folder is replaced
    once that succeeds; if it fails, the folder stays as it was. The key is
    null if the model itself does not report a binary mode, or if the samples
    have no ``patient_id``: without it, whole patients cannot be resampled. The
    report then shows the plain metrics without intervals.

    Args:
        env: As in :class:`ModelBenchmark`. For the report's folder layout, set
            ``paths.output_dir`` to ``<results>/<dataset>``.
        tasks: As in :class:`ModelBenchmark`.
        n_boot: Bootstrap draws per seed.
        alert_rates: Shares of samples to flag.
        min_count: See :func:`translation_details`.

    Examples:
        >>> task = {
        ...     "task": {"id": "mortality"},
        ...     "models": [{"id": "rnn", "version": "abc123"}],
        ... }
        >>> bench = TranslationBenchmark({}, [task], n_boot=200)
        >>> [ev.params["model_id"] for ev in bench.run_configs]
        ['rnn']
    """

    def __init__(
        self,
        env: Mapping[str, Any],
        tasks: Sequence[Mapping[str, Any]],
        n_boot: int = 500,
        alert_rates: Sequence[float] = ALERT_RATES,
        min_count: int = MIN_CELL,
    ) -> None:
        super().__init__(env, tasks)
        self.n_boot = n_boot
        self.alert_rates = tuple(alert_rates)
        self.min_count = min_count
        self._details: list[dict[str, Any] | None] = []

    @override
    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """The saved result, or None (must run) if it lacks binary-task details."""
        hit = super().saved(ev, output_dir)
        if hit is None or all("translation" in s for s in hit.metadata["seeds"].values()):
            return hit
        try:
            binary = _has_binary_label(self.run_configs[ev][0]["task"])
        except Exception:  # it could not run again either, so keep what is saved
            logger.exception(f"[no translation details] {ev.params}")
            return hit
        if binary:
            logger.info(f"[no translation details, runs again] {ev.params}")
            return None
        return hit

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        """As usual, but a result that lacks details is kept until it is replaced."""
        results: dict[Evaluation, Result] = {}
        for ev in evaluations:
            lacks_details = (
                self.saved(ev, output_dir) is None
                and super().saved(ev, output_dir) is not None
            )
            if not lacks_details:
                results |= super()._evaluate([ev], cache_dir, output_dir)
                continue
            # The base class empties the run folder first, so run elsewhere.
            with tempfile.TemporaryDirectory(dir=output_dir, prefix=".rerun-") as tmp:
                results |= super()._evaluate([ev], cache_dir, Path(tmp))
                if results[ev].status == "success":
                    run_dir = self.run_output_dir(ev, output_dir)
                    os.replace(run_dir, Path(tmp) / "replaced")
                    os.replace(self.run_output_dir(ev, Path(tmp)), run_dir)
        return results

    def _describe(
        self, mode: Any, y_true: Any, y_prob: Any, patient_ids: Any, seed: int
    ) -> dict[str, Any] | None:
        if mode not in _MODES:
            return None
        if not len(patient_ids):
            logger.warning("No translation details: the samples have no patient_id.")
            return None
        return translation_details(
            *_pooled(y_true, y_prob, patient_ids),
            seed=seed,
            n_boot=self.n_boot,
            alert_rates=self.alert_rates,
            min_count=self.min_count,
        )

    @override
    def _evaluate_one(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        dataset: Any,
        output_dir: Path | None,
    ) -> Result:
        """Adds each seed's details to the result."""
        from .autoimprove import is_autoimprove_target

        seeds = task["split"]["params"]["seeds"]
        self._details = []
        if is_autoimprove_target(model["target"]):
            model = {**model, "target": self._recording_improver(model, seeds)}
        if output_dir is None:  # the checkpoints are needed for a moment
            with tempfile.TemporaryDirectory() as folder:
                result = super()._evaluate_one(task, model, dataset, Path(folder))
        else:
            result = super()._evaluate_one(task, model, dataset, output_dir)
        # A null entry tells saved() that this model has no details to add.
        keep_null = None in self._details and _has_binary_label(task["task"])
        for seed, details in zip(seeds, self._details, strict=True):
            if details is not None or keep_null:
                result.metadata["seeds"][str(seed)]["translation"] = details
        return result

    def _recording_improver(
        self, model: Mapping[str, Any], seeds: Sequence[int]
    ) -> type:
        """The arm's AutoImprover class, passing its test predictions on."""
        bench = self

        class _Recording(_resolve_or_callable(model["target"])):
            def evaluate_on_test(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
                out = super().evaluate_on_test(*args, **kwargs)
                held_out = out["predictions"]
                bench._details.append(
                    bench._describe(
                        self.state.mode,
                        held_out["y_true"],
                        held_out["best"],
                        held_out["patient_ids"],
                        seeds[len(bench._details)],
                    )
                )
                return out

        return _Recording

    @override
    def _train_and_test(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        output_dir: Path | None,
    ) -> dict[str, float]:
        """Trains and tests as usual, then describes the test predictions."""
        from pyhealth.datasets import get_dataloader
        from pyhealth.trainer import Trainer

        scores = super()._train_and_test(task, model, seed, parts, output_dir)
        train, _, test = parts
        built = _resolve_or_callable(model["target"])(
            dataset=train, **model.get("params", {})
        )
        mode = getattr(built, "mode", None)
        if mode not in _MODES:
            self._details.append(None)
            return scores
        if "patient_id" not in test[0]:
            self._details.append(self._describe(mode, [], [], [], seed))
            return scores

        training = deep_merge(task["training"], model.get("training", {}))
        seed_dir = Path(output_dir) / f"seed{seed}"
        checkpoint = seed_dir / "best.ckpt"
        load_best = training.get("trainer", {}).get("load_best_model_at_last", True)
        if not load_best or not checkpoint.is_file():
            checkpoint = seed_dir / "last.ckpt"
        trainer = Trainer(model=built, device=self.device, enable_logging=False)
        trainer.load_ckpt(str(checkpoint))
        y_true, y_prob, loss, patient_ids = trainer.inference(
            get_dataloader(test, training["batch_size"]), return_patient_ids=True
        )
        if not np.isclose(loss, scores["loss"], rtol=1e-3, atol=1e-6, equal_nan=True):
            raise RuntimeError(
                f"The model restored from {checkpoint} has test loss {loss}, but "
                f"the trained model had {scores['loss']}, so its predictions "
                "cannot be described."
            )
        self._details.append(self._describe(mode, y_true, y_prob, patient_ids, seed))
        return scores
