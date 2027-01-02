"""Target-site recalibration benchmark protocol (RQ3, BTY-94).

Evaluates how post-hoc recalibration recovers calibration loss under hospital
or site shift as a function of the number of labeled target-site patients.

Builds directly on :class:`~pyhealth.calib.calibration.LogisticRecalibration`
(Steyerberg et al., 2004; Vergouwe et al., 2017) and
:class:`~pyhealth.calib.calibration.TemperatureScaling` (Guo et al., 2017),
extending ``examples/logistic_recalibration_new_site.py`` into a reproducible
multi-seed, zero-leakage RQ3 protocol:

- Source-site models and feature processors are fitted strictly on source data.
- Target-site patients are partitioned per seed into a held-out target test set
  and a patient-disjoint target calibration pool.
- Calibration budgets (e.g. 25, 50, 100, 250, 500 labeled target patients) are
  drawn as deterministic nested prefixes per seed so curves compare methods on
  the exact same patients without leakage into the target test set.
- Reports ECE, Brier score, NLL, calibration-in-the-large, AUROC, AUPRC,
  patient-clustered bootstrap 95% CIs and fraction of ECE recovered.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from torch.utils.data import Subset

from pyhealth.calib.calibration import LogisticRecalibration, TemperatureScaling
from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.metrics.bootstrap import bootstrap_ci
from pyhealth.metrics.calibration import ece_confidence_binary
from pyhealth.models import BaseModel
from pyhealth.trainer import Trainer

logger = logging.getLogger(__name__)


def _write_json_atomic(path: Path, data: Any) -> None:
    """Write JSON atomically without relying on internal helpers from other modules."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise

RecalibrationMethod = Literal[
    "uncalibrated",
    "logistic_intercept",
    "logistic_intercept_slope",
    "temperature_scaling",
]

#: Standard RQ3 target-site label budgets (number of labeled target patients).
RECALIBRATION_BUDGETS: tuple[int, ...] = (25, 50, 100, 250, 500)

#: Standard RQ3 post-hoc recalibration methods compared against uncalibrated.
RECALIBRATION_METHODS: tuple[RecalibrationMethod, ...] = (
    "uncalibrated",
    "logistic_intercept",
    "logistic_intercept_slope",
    "temperature_scaling",
)

#: Standard evaluation seeds matching PyHealth RQ benchmarks.
RECALIBRATION_SEEDS: tuple[int, ...] = (42, 1337, 2024)


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be an integer >= 1, got {value!r}.")
    return int(value)


def split_target_patients(
    target_dataset: SampleDataset,
    *,
    test_ratio: float = 0.5,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Deterministically split target-site patients into calibration pool and test set.

    Guarantees strict patient-level disjointness between the calibration pool
    and held-out target test set.

    Args:
        target_dataset: Target-site :class:`~pyhealth.datasets.SampleDataset`.
        test_ratio: Fraction of target patients reserved for held-out testing
            in ``(0, 1)``.
        seed: Deterministic RNG seed for shuffling patient IDs.

    Returns:
        ``(cal_pool_patient_ids, test_patient_ids)`` with zero overlap.

    Examples:
        >>> cal_pool, test_ids = split_target_patients(target_dataset, test_ratio=0.5, seed=42)  # doctest: +SKIP
        >>> set(cal_pool).isdisjoint(test_ids)  # doctest: +SKIP
        True
    """
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must lie in (0, 1), got {test_ratio!r}.")
    patient_ids = sorted(target_dataset.patient_to_index.keys())
    if len(patient_ids) < 2:
        raise ValueError(
            f"Need at least 2 target patients to split, got {len(patient_ids)}."
        )
    rng = np.random.default_rng(int(seed))
    perm = [patient_ids[i] for i in rng.permutation(len(patient_ids))]
    n_test = max(1, min(len(perm) - 1, round(len(perm) * test_ratio)))
    test_ids = sorted(perm[:n_test])
    cal_pool_ids = perm[n_test:]  # preserve deterministic permutation order for nesting
    return cal_pool_ids, test_ids


def subsample_target_calibration_patients(
    cal_pool_ordered: Sequence[str],
    n_patients: int,
) -> list[str]:
    """Return the nested prefix of ``min(n_patients, len(cal_pool_ordered))`` patients.

    Examples:
        >>> subsample_target_calibration_patients(["p1", "p2", "p3"], 2)
        ['p1', 'p2']
    """
    k = min(_validate_positive_int(n_patients, "n_patients"), len(cal_pool_ordered))
    return list(cal_pool_ordered[:k])


def _subset_by_patients(
    dataset: SampleDataset,
    patient_ids: Sequence[str],
) -> tuple[Subset, list[str]]:
    """Build a :class:`torch.utils.data.Subset` and aligned per-sample patient IDs."""
    indices: list[int] = []
    sample_pids: list[str] = []
    for pid in patient_ids:
        idxs = dataset.patient_to_index[pid]
        indices.extend(idxs)
        sample_pids.extend([str(pid)] * len(idxs))
    return Subset(dataset, indices), sample_pids


def _predict_binary_probs(
    model: BaseModel | torch.nn.Module,
    subset: Subset,
    *,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect ``(y_true, y_prob)`` 1-D arrays for a binary model on ``subset``."""
    loader = get_dataloader(subset, batch_size=batch_size, shuffle=False)
    trainer = Trainer(model=model, enable_logging=False)
    y_true, y_prob, _ = trainer.inference(loader)
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim > 1:
        y_prob = y_prob[:, 0 if y_prob.shape[1] == 1 else 1]
    else:
        y_prob = y_prob.reshape(-1)
    return y_true, np.clip(y_prob, 1e-7, 1.0 - 1e-7)


def _compute_binary_calibration_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    groups: np.ndarray | None = None,
    n_bootstrap: int = 0,
    seed: int = 42,
    ece_bins: int = 15,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    """Compute binary calibration and discrimination metrics (and optional CIs)."""
    ece = float(ece_confidence_binary(y_prob, y_true, bins=ece_bins))
    brier = float(np.mean(np.square(y_prob - y_true)))
    nll = float(log_loss(y_true, y_prob, labels=[0, 1]))
    citl = float(np.mean(y_prob) - np.mean(y_true))
    both_classes = len(np.unique(y_true)) >= 2
    auroc = float(roc_auc_score(y_true, y_prob)) if both_classes else float("nan")
    auprc = float(average_precision_score(y_true, y_prob)) if both_classes else float("nan")

    metrics = {
        "ECE": round(ece, 8),
        "brier": round(brier, 8),
        "nll": round(nll, 8),
        "calibration_in_the_large": round(citl, 8),
        "roc_auc": round(auroc, 8) if math.isfinite(auroc) else float("nan"),
        "pr_auc": round(auprc, 8) if math.isfinite(auprc) else float("nan"),
    }

    cis: dict[str, dict[str, float]] = {}
    if n_bootstrap > 0:
        metric_fns: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
            "ECE": lambda yt, yp: float(ece_confidence_binary(yp, yt, bins=ece_bins)),
            "brier": lambda yt, yp: float(np.mean(np.square(yp - yt))),
            "roc_auc": lambda yt, yp: (
                float(roc_auc_score(yt, yp)) if len(np.unique(yt)) >= 2 else float("nan")
            ),
            "pr_auc": lambda yt, yp: (
                float(average_precision_score(yt, yp))
                if len(np.unique(yt)) >= 2
                else float("nan")
            ),
        }
        for mname, fn in metric_fns.items():
            ci = bootstrap_ci(
                y_true,
                y_prob,
                metric=fn,
                groups=groups,
                n_boot=n_bootstrap,
                seed=seed,
            )
            cis[mname] = {
                "lower": round(float(ci["lower"]), 8) if math.isfinite(ci["lower"]) else float("nan"),
                "upper": round(float(ci["upper"]), 8) if math.isfinite(ci["upper"]) else float("nan"),
            }
    return metrics, cis


def _fit_recalibrator(
    model: BaseModel,
    cal_subset: Subset,
    method: RecalibrationMethod,
) -> torch.nn.Module:
    """Wrap and fit one post-hoc recalibrator on ``cal_subset`` without mutating ``model``."""
    if method == "uncalibrated":
        return model
    if method == "logistic_intercept":
        cal = LogisticRecalibration(model, method="intercept")
        cal.calibrate(cal_dataset=cal_subset)
        return cal
    if method == "logistic_intercept_slope":
        cal = LogisticRecalibration(model, method="intercept_slope")
        cal.calibrate(cal_dataset=cal_subset)
        return cal
    if method == "temperature_scaling":
        cal = TemperatureScaling(model)
        cal.calibrate(cal_dataset=cal_subset)
        return cal
    raise ValueError(f"Unknown recalibration method: {method!r}.")


def _aggregate_seed_metrics(
    per_seed: Sequence[Mapping[str, float]],
) -> dict[str, dict[str, float]]:
    out: dict[str, dict[str, float]] = {}
    keys = sorted({k for row in per_seed for k in row})
    for k in keys:
        vals = [row[k] for row in per_seed if k in row and math.isfinite(row[k])]
        if vals:
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=0))
            out[k] = {"mean": round(mean, 8), "std": round(std, 8)}
    return out


def _area_under_ece_curve(budgets: Sequence[int], eces: Sequence[float]) -> float | None:
    pts = [(b, e) for b, e in zip(budgets, eces) if e is not None and math.isfinite(e)]
    if len(pts) < 2:
        return None
    xs = np.asarray([p[0] for p in pts], dtype=float)
    ys = np.asarray([p[1] for p in pts], dtype=float)
    span = float(xs[-1] - xs[0])
    if span <= 0:
        return None
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return round(float(trapz(ys, xs) / span), 8)


@dataclass
class RecalibrationCurveReport:
    """Aggregate RQ3 new-site recalibration curve report.

    Examples:
        >>> rep = RecalibrationCurveReport("ds", "task", "lr", [25, 50], ["uncalibrated"], [42])
        >>> rep.to_dict()["bounty"]
        'BTY-94'
    """

    dataset_name: str
    task_name: str
    model_name: str
    budgets: list[int]
    methods: list[str]
    seeds: list[int]
    source_id_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    curves: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to aggregate-only JSON-compatible dict."""
        return {
            "protocol": "rq3_new_site_recalibration",
            "bounty": "BTY-94",
            "dataset": self.dataset_name,
            "task": self.task_name,
            "model": self.model_name,
            "budgets": list(self.budgets),
            "methods": list(self.methods),
            "seeds": list(self.seeds),
            "source_in_distribution": self.source_id_metrics,
            "curves": self.curves,
            "summary": self.summary,
            "metadata": self.metadata,
        }


def evaluate_recalibration_curve(
    model: BaseModel,
    target_dataset: SampleDataset,
    *,
    budgets: Sequence[int] = RECALIBRATION_BUDGETS,
    methods: Sequence[RecalibrationMethod] = RECALIBRATION_METHODS,
    test_ratio: float = 0.5,
    seeds: Sequence[int] = RECALIBRATION_SEEDS,
    n_bootstrap: int = 200,
    batch_size: int = 256,
    ece_bins: int = 15,
    dataset_name: str = "target_site",
    task_name: str = "binary_task",
    model_name: str | None = None,
) -> RecalibrationCurveReport:
    """Evaluate target-site recalibration curves for a pre-trained binary model.

    For each seed, splits ``target_dataset`` at the patient level into a held-out
    test set and a nested target-calibration pool, fits each recalibration method
    at every budget ``n`` in ``budgets`` strictly on the calibration subset, and
    scores ECE, Brier, NLL, calibration-in-the-large, AUROC and AUPRC on the
    patient-disjoint target test set.

    Note:
        The caller's ``model`` training mode and parameter ``requires_grad``
        flags are restored before returning, so post-hoc calibration wrappers do
        not leave the base model mutated. In ``report.summary``, ``best_ece``
        records the minimum mean ECE across evaluated budgets on the target test
        set (optimistic across budget selection); prefer ``final_budget_ece`` or
        per-budget curve entries for single-budget deployment comparisons.

    Examples:
        >>> report = evaluate_recalibration_curve(model, target_dataset, budgets=(25, 100))  # doctest: +SKIP
        >>> report.summary["logistic_intercept"]["best_ece"] >= 0.0  # doctest: +SKIP
        True
    """
    if getattr(model, "mode", None) != "binary":
        raise ValueError(
            "evaluate_recalibration_curve supports binary models, "
            f"got mode={getattr(model, 'mode', None)!r}."
        )
    clean_budgets = sorted({_validate_positive_int(b, "budget") for b in budgets})
    clean_seeds = [int(s) for s in seeds]
    method_list = list(methods)
    unknown_methods = [m for m in method_list if m not in RECALIBRATION_METHODS]
    if unknown_methods:
        raise ValueError(
            f"Unknown recalibration method(s): {unknown_methods}. "
            f"Expected a subset of {RECALIBRATION_METHODS}."
        )
    mname = model_name or type(model).__name__

    # Store per (method, budget) seed metrics
    records: dict[tuple[str, int], list[dict[str, float]]] = {
        (m, b): [] for m in method_list for b in clean_budgets
    }
    ci_records: dict[tuple[str, int], list[dict[str, dict[str, float]]]] = {
        (m, b): [] for m in method_list for b in clean_budgets
    }
    skipped_counts: dict[tuple[str, int], int] = {
        (m, b): 0 for m in method_list for b in clean_budgets
    }
    negative_slope_counts: dict[tuple[str, int], int] = {
        (m, b): 0 for m in method_list for b in clean_budgets
    }
    effective_budgets: dict[int, list[int]] = {b: [] for b in clean_budgets}
    target_test_sizes: list[int] = []
    target_prevalences: list[float] = []

    was_training = model.training
    orig_requires_grad = [p.requires_grad for p in model.parameters()]
    try:
        for seed in clean_seeds:
            cal_pool, test_pids = split_target_patients(
                target_dataset, test_ratio=test_ratio, seed=seed
            )
            # Strict disjointness guard
            overlap = set(cal_pool) & set(test_pids)
            if overlap:
                raise ValueError(
                    f"Calibration and test patients overlap ({len(overlap)} patient(s))."
                )
            test_subset, test_sample_pids = _subset_by_patients(target_dataset, test_pids)
            test_groups = np.asarray(test_sample_pids)
            target_test_sizes.append(len(test_subset))

            # Evaluate uncalibrated once per seed (independent of budget)
            y_true_raw, y_prob_raw = _predict_binary_probs(model, test_subset, batch_size=batch_size)
            target_prevalences.append(float(np.mean(y_true_raw)))
            uncal_metrics, uncal_cis = _compute_binary_calibration_metrics(
                y_true_raw,
                y_prob_raw,
                groups=test_groups,
                n_bootstrap=n_bootstrap,
                seed=seed,
                ece_bins=ece_bins,
            )

            for budget in clean_budgets:
                cal_pids = subsample_target_calibration_patients(cal_pool, budget)
                cal_subset, _ = _subset_by_patients(target_dataset, cal_pids)
                effective_budgets[budget].append(len(cal_pids))
                cal_y_true, _ = _predict_binary_probs(model, cal_subset, batch_size=batch_size)
                cal_has_two_classes = len(np.unique(cal_y_true)) >= 2

                for method in method_list:
                    if method == "uncalibrated":
                        records[(method, budget)].append(uncal_metrics)
                        if uncal_cis:
                            ci_records[(method, budget)].append(uncal_cis)
                        continue
                    if not cal_has_two_classes:
                        logger.debug(
                            "Skipped %s at n=%d seed=%d: single-class calibration draw",
                            method,
                            budget,
                            seed,
                        )
                        skipped_counts[(method, budget)] += 1
                        continue
                    cal_model = _fit_recalibrator(model, cal_subset, method)
                    slope_param = getattr(cal_model, "slope", None)
                    if slope_param is not None and float(slope_param.detach().min().item()) < 0.0:
                        negative_slope_counts[(method, budget)] += 1
                    yt, yp = _predict_binary_probs(cal_model, test_subset, batch_size=batch_size)
                    m_dict, c_dict = _compute_binary_calibration_metrics(
                        yt,
                        yp,
                        groups=test_groups,
                        n_bootstrap=n_bootstrap,
                        seed=seed,
                        ece_bins=ece_bins,
                    )
                    records[(method, budget)].append(m_dict)
                    if c_dict:
                        ci_records[(method, budget)].append(c_dict)
    finally:
        model.train(was_training)
        for p, req_grad in zip(model.parameters(), orig_requires_grad):
            p.requires_grad_(req_grad)

    # Assemble structured curves and summary
    uncal_ece_by_budget: dict[int, float] = {}
    if "uncalibrated" in method_list:
        for b in clean_budgets:
            agg = _aggregate_seed_metrics(records[("uncalibrated", b)])
            if "ECE" in agg:
                uncal_ece_by_budget[b] = agg["ECE"]["mean"]

    curves: dict[str, dict[str, Any]] = {}
    summary: dict[str, Any] = {}
    for method in method_list:
        method_curve: dict[str, Any] = {}
        ece_series: list[float] = []
        for b in clean_budgets:
            agg = _aggregate_seed_metrics(records[(method, b)])
            entry: dict[str, Any] = {
                "n_target_patients_requested": b,
                "n_target_patients_effective_mean": round(
                    float(np.mean(effective_budgets[b])), 2
                ),
                "n_seeds_evaluated": len(records[(method, b)]),
                "n_seeds_skipped": skipped_counts[(method, b)],
                "n_negative_slope_fits": negative_slope_counts[(method, b)],
                "metrics": agg,
            }
            if ci_records[(method, b)]:
                mean_ci: dict[str, dict[str, float]] = {}
                for mk in ci_records[(method, b)][0]:
                    lows = [c[mk]["lower"] for c in ci_records[(method, b)] if math.isfinite(c[mk]["lower"])]
                    highs = [c[mk]["upper"] for c in ci_records[(method, b)] if math.isfinite(c[mk]["upper"])]
                    if lows and highs:
                        mean_ci[mk] = {
                            "lower_mean": round(float(np.mean(lows)), 8),
                            "upper_mean": round(float(np.mean(highs)), 8),
                        }
                entry["bootstrap_ci_95"] = mean_ci

            ece_val = agg.get("ECE", {}).get("mean", float("nan"))
            ece_series.append(ece_val)
            if b in uncal_ece_by_budget and math.isfinite(ece_val) and uncal_ece_by_budget[b] > 1e-12:
                rec_frac = (uncal_ece_by_budget[b] - ece_val) / uncal_ece_by_budget[b]
                entry["ece_recovery_fraction"] = round(float(rec_frac), 6)
            method_curve[str(b)] = entry

        curves[method] = method_curve
        finite_eces = [e for e in ece_series if math.isfinite(e)]
        summary[method] = {
            "au_ece_curve": _area_under_ece_curve(clean_budgets, ece_series),
            "best_ece": round(float(min(finite_eces)), 8) if finite_eces else None,
            "final_budget_ece": round(float(ece_series[-1]), 8) if math.isfinite(ece_series[-1]) else None,
        }

    return RecalibrationCurveReport(
        dataset_name=dataset_name,
        task_name=task_name,
        model_name=mname,
        budgets=clean_budgets,
        methods=method_list,
        seeds=clean_seeds,
        curves=curves,
        summary=summary,
        metadata={
            "test_ratio": test_ratio,
            "ece_bins": ece_bins,
            "n_bootstrap": n_bootstrap,
            "target_test_samples_mean": round(float(np.mean(target_test_sizes)), 2),
            "target_prevalence_mean": round(float(np.mean(target_prevalences)), 6),
        },
    )


class NewSiteRecalibrationBenchmark:
    """End-to-end RQ3 benchmark: train on source site, recalibrate on target site.

    Trains each model once on source-site training data (with all processors
    fitted on source data only and a fixed ``train_seed``), evaluates
    in-distribution source test metrics (reported with ``std = 0.0``), and runs
    :func:`evaluate_recalibration_curve` across ``seeds`` that vary the
    target-site calibration/test patient splits. Writes aggregate-only
    ``result.json`` files under
    ``<output_dir>/<dataset_name>/<task_name>/<model_id>/result.json``.

    Examples:
        >>> bench = NewSiteRecalibrationBenchmark(budgets=(25, 50), seeds=(42,))
        >>> bench.budgets
        (25, 50)
    """

    def __init__(
        self,
        *,
        budgets: Sequence[int] = RECALIBRATION_BUDGETS,
        methods: Sequence[RecalibrationMethod] = RECALIBRATION_METHODS,
        seeds: Sequence[int] = RECALIBRATION_SEEDS,
        test_ratio: float = 0.5,
        n_bootstrap: int = 200,
        batch_size: int = 128,
        epochs: int = 10,
        ece_bins: int = 15,
        device: str = "cpu",
    ) -> None:
        self.budgets = tuple(sorted({_validate_positive_int(b, "budget") for b in budgets}))
        self.methods = tuple(methods)
        self.seeds = tuple(int(s) for s in seeds)
        self.test_ratio = test_ratio
        self.n_bootstrap = n_bootstrap
        self.batch_size = batch_size
        self.epochs = epochs
        self.ece_bins = ece_bins
        self.device = device

    def run_model(
        self,
        *,
        model_id: str,
        model_factory: Callable[[SampleDataset], BaseModel],
        source_train: SampleDataset,
        source_test: SampleDataset,
        target_dataset: SampleDataset,
        dataset_name: str,
        task_name: str,
        output_dir: Path | None = None,
        train_seed: int = 42,
    ) -> RecalibrationCurveReport:
        """Train one source model and evaluate its target-site recalibration curve."""
        torch.manual_seed(int(train_seed))
        np.random.seed(int(train_seed))

        model = model_factory(source_train)
        train_loader = get_dataloader(source_train, batch_size=self.batch_size, shuffle=True)
        Trainer(model=model, device=self.device, enable_logging=False).train(
            train_dataloader=train_loader,
            epochs=self.epochs,
        )

        # In-distribution source test evaluation
        src_subset = Subset(source_test, list(range(len(source_test))))
        src_yt, src_yp = _predict_binary_probs(model, src_subset, batch_size=self.batch_size)
        src_metrics, _ = _compute_binary_calibration_metrics(
            src_yt, src_yp, n_bootstrap=0, ece_bins=self.ece_bins
        )

        report = evaluate_recalibration_curve(
            model,
            target_dataset,
            budgets=self.budgets,
            methods=self.methods,
            test_ratio=self.test_ratio,
            seeds=self.seeds,
            n_bootstrap=self.n_bootstrap,
            batch_size=self.batch_size,
            ece_bins=self.ece_bins,
            dataset_name=dataset_name,
            task_name=task_name,
            model_name=model_id,
        )
        report.source_id_metrics = {
            k: {"mean": v, "std": 0.0} for k, v in src_metrics.items() if math.isfinite(v)
        }
        report.metadata["train_seed"] = int(train_seed)
        report.metadata["source_train_samples"] = len(source_train)
        report.metadata["source_test_samples"] = len(source_test)
        report.metadata["source_prevalence"] = round(float(np.mean(src_yt)), 6)

        if output_dir is not None:
            out_path = Path(output_dir) / dataset_name / task_name / model_id / "result.json"
            _write_json_atomic(out_path, report.to_dict())
        return report
