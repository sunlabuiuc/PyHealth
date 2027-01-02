# Author: Haixiang Tang (@hansontang)
# Description: Paired APN vs. GRU irregular forecasting benchmark on PhysioNet
#     2012 for RQ5 (BTY-108).
"""Paired APN and GRU forecasting reproduction on PhysioNet 2012 for RQ5.

Reproduces the PhysioNet 2012 irregular multivariate time-series forecasting
benchmark of APN (Liu et al., AAAI 2026, https://arxiv.org/abs/2505.11250,
Table 2: MSE 0.3093 +/- 0.0011, MAE 0.3650 +/- 0.0026 over 5 runs) against
simple forecasting baselines (:class:`~pyhealth.models.GRUForecaster`,
:class:`~pyhealth.models.LinearForecaster`, and
:class:`~pyhealth.models.LastValueForecaster`) under matched splits and seeds.

Per-patient targets and predictions are validated and aligned locally by
patient ID for paired patient-level bootstrap intervals; only aggregate
metrics, intervals, and provenance are written to ``result.json`` in the
paired layout read by :func:`~pyhealth.benchmarks.port_report.load_port_results`.
"""

from __future__ import annotations

import contextlib
import copy
import json
import logging
import math
import os
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

logger = logging.getLogger(__name__)

#: Paper-reported 5-run mean test metrics for APN on PhysioNet 2012
#: (Liu et al., AAAI 2026, Table 2, arXiv:2505.11250).
APN_PHYSIONET2012_REPORTED: dict[str, float] = {
    "mse": 0.3093,
    "mae": 0.3650,
}

#: Paper-reported 5-run standard deviations for APN on PhysioNet 2012
#: (Liu et al., AAAI 2026, Table 2, arXiv:2505.11250).
APN_PHYSIONET2012_REPORTED_STD: dict[str, float] = {
    "mse": 0.0011,
    "mae": 0.0026,
}

#: Default 5 seeds matching the paper's 5-run PhysioNet 2012 protocol.
APN_PHYSIONET2012_SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

_PAPER_META: dict[str, Any] = {
    "title": (
        "Rethinking Irregular Time Series Forecasting: "
        "A Simple yet Effective Baseline"
    ),
    "citation": (
        "Liu X, Qiu X, Wu X, Li Z, Guo C, Hu J, Yang B. AAAI 2026. "
        "https://arxiv.org/abs/2505.11250"
    ),
    "locator": "Table 2, PhysioNet, APN (Ours), mean over 5 runs",
    "dataset": "PhysioNet 2012",
    "task": (
        "Irregular multivariate forecasting (36h context -> next 3 observed "
        "hours, 36 ICU variables)"
    ),
    "metrics": [
        {"name": "mse", "reported_value": APN_PHYSIONET2012_REPORTED["mse"]},
        {"name": "mae", "reported_value": APN_PHYSIONET2012_REPORTED["mae"]},
    ],
}

_METRICS = ("mse", "mae")


class ForecastPredictions(NamedTuple):
    """One forecasting arm on one fixed test split, keyed by patient ID.

    ``truth`` and ``predictions`` have shape ``(n_patients, horizon, n_vars)``.
    Unobserved entries in ``truth`` are ``NaN``; ``predictions`` must be
    finite everywhere. Keep identifiers and per-patient arrays local.

    Examples:
        >>> truth = np.array([[[1.0, np.nan]], [[0.0, 2.0]]])
        >>> pred = np.array([[[1.0, 0.0]], [[0.0, 2.0]]])
        >>> run = ForecastPredictions(0, ("p0", "p1"), truth, pred)
        >>> run.seed, run.patients
        (0, ('p0', 'p1'))
    """

    seed: int
    patients: tuple[str, ...]
    truth: np.ndarray
    predictions: np.ndarray


def _ordered_arrays(
    run: ForecastPredictions,
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
    """Validates one forecast run and sorts patients by Python string key."""
    if type(run.seed) is not int:
        raise ValueError("Seed must be an integer")
    if (
        not isinstance(run.patients, tuple)
        or any(not isinstance(p, str) or not p.strip() for p in run.patients)
        or len(set(run.patients)) != len(run.patients)
    ):
        raise ValueError("Expected unique, nonempty string patient keys")
    if len(run.patients) < 2:
        raise ValueError("Need at least two patients for bootstrap evaluation")
    y = np.asarray(run.truth, dtype=np.float64)
    p = np.asarray(run.predictions, dtype=np.float64)
    if y.ndim != 3 or p.shape != y.shape or y.shape[0] != len(run.patients):
        raise ValueError(
            "truth and predictions must have identical 3-D shape "
            "(n_patients, horizon, n_vars)"
        )
    if not np.isfinite(p).all():
        raise ValueError("Expected finite predictions everywhere")
    if np.isinf(y).any():
        raise ValueError("truth may contain NaN for missing targets, not inf")
    obs_per_patient = np.isfinite(y).sum(axis=(1, 2))
    if not (obs_per_patient > 0).all():
        raise ValueError("Each patient must have at least one observed target")
    order = sorted(range(len(run.patients)), key=run.patients.__getitem__)
    ordered_ids = tuple(run.patients[i] for i in order)
    return ordered_ids, y[order], p[order]


def _patient_error_stats(
    truth: np.ndarray, predictions: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-patient (squared_error_sum, abs_error_sum, observed_count)."""
    mask = np.isfinite(truth)
    diff = np.where(mask, predictions - np.where(mask, truth, 0.0), 0.0)
    se = (diff**2).sum(axis=(1, 2))
    ae = np.abs(diff).sum(axis=(1, 2))
    count = mask.sum(axis=(1, 2)).astype(np.float64)
    return se, ae, count


def _validate_pair(
    apn: ForecastPredictions, baseline: ForecastPredictions
) -> tuple[tuple[str, ...], np.ndarray, np.ndarray, np.ndarray]:
    """Checks that two runs share seed, patient roster, and observed truth."""
    ids_a, y_a, p_a = _ordered_arrays(apn)
    ids_b, y_b, p_b = _ordered_arrays(baseline)
    if apn.seed != baseline.seed:
        raise ValueError("Use the same integer seed for both arms")
    if ids_a != ids_b:
        raise ValueError("Patient rosters must match between arms")
    if y_a.shape != y_b.shape or not np.array_equal(y_a, y_b, equal_nan=True):
        raise ValueError("Mismatched observed targets for paired patients")
    return ids_a, y_a, p_a, p_b


def compare_apn_forecasts(
    apn: ForecastPredictions,
    baseline: ForecastPredictions,
    *,
    draws: int = 2000,
    bootstrap_seed: int = 0,
    reported: Mapping[str, float] | None = None,
) -> dict[str, dict[str, float]]:
    """Compares one paired seed of APN and baseline forecasts on PhysioNet 2012.

    Computes pooled MSE and MAE over all observed test targets (matching the
    APN benchmark's evaluation) and paired patient-level 95% percentile
    bootstrap intervals conditional on the two fitted models. Resampling
    patients jointly preserves each patient's target multiplicity and weight.

    Args:
        apn: APN test-split predictions for one seed.
        baseline: Baseline test-split predictions for the same seed and
            patients.
        draws: Number of patient-level bootstrap replicates (at least 2).
        bootstrap_seed: Seed for the bootstrap random generator.
        reported: Paper-reported metric values keyed by ``"mse"`` and
            ``"mae"``. Defaults to :data:`APN_PHYSIONET2012_REPORTED`.

    Returns:
        Dict keyed by ``"mse"`` and ``"mae"``, each containing ``reported``,
        ``reproduction``, ``baseline``, ``gap_to_reported``,
        ``gap_to_baseline``, and ``*_lower`` / ``*_upper`` 95% bounds.

    Raises:
        ValueError: If ``draws < 2`` or the paired runs fail validation.

    Examples:
        >>> truth = np.array([[[1.0, 2.0]], [[3.0, np.nan]]])
        >>> perfect = ForecastPredictions(0, ("p0", "p1"), truth,
        ...     np.nan_to_num(truth))
        >>> shifted = ForecastPredictions(0, ("p1", "p0"), truth[::-1],
        ...     np.nan_to_num(truth[::-1]) + 1.0)
        >>> res = compare_apn_forecasts(perfect, shifted, draws=50)
        >>> res["mse"]["reproduction"], res["mse"]["baseline"]
        (0.0, 1.0)
        >>> res["mse"]["gap_to_baseline"]
        -1.0
    """
    if type(draws) is not int or draws < 2:
        raise ValueError("Need at least two bootstrap draws")
    ref = dict(APN_PHYSIONET2012_REPORTED if reported is None else reported)
    for m in _METRICS:
        if m not in ref or not math.isfinite(float(ref[m])):
            raise ValueError(f"Expected finite reported value for {m!r}")
    _, truth, pred_a, pred_b = _validate_pair(apn, baseline)
    se_a, ae_a, count = _patient_error_stats(truth, pred_a)
    se_b, ae_b, _ = _patient_error_stats(truth, pred_b)

    total_n = float(count.sum())
    point = {
        "mse": (float(se_a.sum() / total_n), float(se_b.sum() / total_n)),
        "mae": (float(ae_a.sum() / total_n), float(ae_b.sum() / total_n)),
    }

    n_patients = len(count)
    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(n_patients, size=(draws, n_patients))
    boot_n = count[idx].sum(axis=1)
    boot_stats = {
        "mse": (se_a[idx].sum(axis=1) / boot_n, se_b[idx].sum(axis=1) / boot_n),
        "mae": (ae_a[idx].sum(axis=1) / boot_n, ae_b[idx].sum(axis=1) / boot_n),
    }

    out: dict[str, dict[str, float]] = {}
    for metric in _METRICS:
        rep_val = float(ref[metric])
        a_val, b_val = point[metric]
        a_boot, b_boot = boot_stats[metric]
        a_lo, a_hi = np.quantile(a_boot, [0.025, 0.975])
        b_lo, b_hi = np.quantile(b_boot, [0.025, 0.975])
        gr_lo, gr_hi = np.quantile(a_boot - rep_val, [0.025, 0.975])
        gb_lo, gb_hi = np.quantile(a_boot - b_boot, [0.025, 0.975])
        out[metric] = {
            "reported": rep_val,
            "reproduction": a_val,
            "baseline": b_val,
            "reproduction_lower": float(a_lo),
            "reproduction_upper": float(a_hi),
            "baseline_lower": float(b_lo),
            "baseline_upper": float(b_hi),
            "gap_to_reported": a_val - rep_val,
            "gap_to_reported_lower": float(gr_lo),
            "gap_to_reported_upper": float(gr_hi),
            "gap_to_baseline": a_val - b_val,
            "gap_to_baseline_lower": float(gb_lo),
            "gap_to_baseline_upper": float(gb_hi),
        }
    return out


def aggregate_multiseed_forecasts(
    seed_runs: Sequence[tuple[ForecastPredictions, ForecastPredictions]],
    *,
    draws: int = 2000,
    bootstrap_seed: int = 0,
    reported: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Aggregates paired APN vs. baseline forecasts across multiple seeds.

    Every seed pair must share the same held-out test patient roster and
    observed targets. Patient-level bootstrap intervals resample patients
    jointly across all seeds and average each arm's pooled metric across
    seeds within every bootstrap replicate.

    Args:
        seed_runs: Nonempty sequence of ``(apn_run, baseline_run)`` pairs,
            one per unique integer seed.
        draws: Number of patient-level bootstrap replicates (at least 2).
        bootstrap_seed: Seed for the bootstrap random generator.
        reported: Paper-reported ``"mse"`` and ``"mae"`` values. Defaults to
            :data:`APN_PHYSIONET2012_REPORTED`.

    Returns:
        Dict with ``seeds``, ``n_patients``, ``n_observed_targets``,
        ``per_seed``, ``summary`` (compatible with
        :func:`~pyhealth.benchmarks.port_report.load_port_results`), and
        ``bootstrap_95``.

    Raises:
        ValueError: If ``seed_runs`` is empty, seeds repeat, or rosters differ.

    Examples:
        >>> truth = np.array([[[1.0, 2.0]], [[3.0, np.nan]]])
        >>> a0 = ForecastPredictions(0, ("p0", "p1"), truth, np.nan_to_num(truth))
        >>> b0 = ForecastPredictions(0, ("p0", "p1"), truth, np.nan_to_num(truth) + 1.0)
        >>> agg = aggregate_multiseed_forecasts([(a0, b0)], draws=50)
        >>> agg["summary"]["mse"]["reproduction"], agg["summary"]["mse"]["winner"]
        (0.0, 'reproduction')
    """
    if not seed_runs:
        raise ValueError("Need at least one paired seed run")
    if type(draws) is not int or draws < 2:
        raise ValueError("Need at least two bootstrap draws")
    ref = dict(APN_PHYSIONET2012_REPORTED if reported is None else reported)
    for m in _METRICS:
        if m not in ref or not math.isfinite(float(ref[m])):
            raise ValueError(f"Expected finite reported value for {m!r}")

    seeds: list[int] = []
    ref_ids: tuple[str, ...] | None = None
    ref_truth: np.ndarray | None = None
    count: np.ndarray | None = None

    se_a_list, ae_a_list, se_b_list, ae_b_list = [], [], [], []
    per_seed_rep: dict[str, dict[str, float]] = {}
    per_seed_base: dict[str, dict[str, float]] = {}

    for apn_run, base_run in seed_runs:
        ids, truth, pred_a, pred_b = _validate_pair(apn_run, base_run)
        if apn_run.seed in seeds:
            raise ValueError(f"Duplicate seed {apn_run.seed}")
        if ref_ids is None:
            ref_ids, ref_truth = ids, truth
        elif ids != ref_ids or not np.array_equal(truth, ref_truth, equal_nan=True):
            raise ValueError("All seeds must share the exact same test cohort")
        seeds.append(apn_run.seed)
        se_a, ae_a, c = _patient_error_stats(truth, pred_a)
        se_b, ae_b, _ = _patient_error_stats(truth, pred_b)
        count = c
        tot = float(c.sum())
        se_a_list.append(se_a)
        ae_a_list.append(ae_a)
        se_b_list.append(se_b)
        ae_b_list.append(ae_b)
        per_seed_rep[str(apn_run.seed)] = {
            "mse": round(float(se_a.sum() / tot), 6),
            "mae": round(float(ae_a.sum() / tot), 6),
        }
        per_seed_base[str(base_run.seed)] = {
            "mse": round(float(se_b.sum() / tot), 6),
            "mae": round(float(ae_b.sum() / tot), 6),
        }

    assert count is not None and ref_ids is not None
    # Shapes: (n_seeds, n_patients)
    se_a_arr = np.stack(se_a_list)
    ae_a_arr = np.stack(ae_a_list)
    se_b_arr = np.stack(se_b_list)
    ae_b_arr = np.stack(ae_b_list)

    tot = float(count.sum())
    rep_seed_vals = {
        "mse": se_a_arr.sum(axis=1) / tot,
        "mae": ae_a_arr.sum(axis=1) / tot,
    }
    base_seed_vals = {
        "mse": se_b_arr.sum(axis=1) / tot,
        "mae": ae_b_arr.sum(axis=1) / tot,
    }

    n_patients = len(count)
    rng = np.random.default_rng(bootstrap_seed)
    idx = rng.integers(n_patients, size=(draws, n_patients))
    boot_n = count[idx].sum(axis=1)  # (draws,)

    def _boot_mean(err_arr: np.ndarray) -> np.ndarray:
        # err_arr: (S, N); idx: (D, N) -> sum over patients, mean over seeds
        return err_arr[:, idx].sum(axis=2).mean(axis=0) / boot_n

    boot_rep = {"mse": _boot_mean(se_a_arr), "mae": _boot_mean(ae_a_arr)}
    boot_base = {"mse": _boot_mean(se_b_arr), "mae": _boot_mean(ae_b_arr)}

    summary: dict[str, dict[str, Any]] = {}
    bootstrap_95: dict[str, dict[str, Any]] = {}
    for metric in _METRICS:
        rep_val = float(ref[metric])
        a_mean = float(rep_seed_vals[metric].mean())
        a_std = float(rep_seed_vals[metric].std(ddof=0))
        b_mean = float(base_seed_vals[metric].mean())
        b_std = float(base_seed_vals[metric].std(ddof=0))
        gap_paper = a_mean - rep_val
        gap_base = a_mean - b_mean
        if gap_base < 0:
            winner = "reproduction"
        elif gap_base > 0:
            winner = "baseline"
        else:
            winner = "tie"
        summary[metric] = {
            "reported": round(rep_val, 6),
            "reproduction": round(a_mean, 6),
            "reproduction_std": round(a_std, 6),
            "baseline": round(b_mean, 6),
            "baseline_std": round(b_std, 6),
            "port_minus_paper": round(gap_paper, 6),
            "port_minus_baseline": round(gap_base, 6),
            "direction": "lower",
            "winner": winner,
        }
        a_boot, b_boot = boot_rep[metric], boot_base[metric]
        bootstrap_95[metric] = {
            "draws": draws,
            "unit": "patient",
            "reproduction": [
                round(float(x), 6) for x in np.quantile(a_boot, [0.025, 0.975])
            ],
            "baseline": [
                round(float(x), 6) for x in np.quantile(b_boot, [0.025, 0.975])
            ],
            "reproduction_minus_reported": [
                round(float(x), 6)
                for x in np.quantile(a_boot - rep_val, [0.025, 0.975])
            ],
            "reproduction_minus_baseline": [
                round(float(x), 6)
                for x in np.quantile(a_boot - b_boot, [0.025, 0.975])
            ],
        }

    return {
        "seeds": seeds,
        "n_patients": n_patients,
        "n_observed_targets": round(tot),
        "per_seed": {"reproduction": per_seed_rep, "baseline": per_seed_base},
        "summary": summary,
        "bootstrap_95": bootstrap_95,
    }


def build_apn_rq5_report(
    aggregated: Mapping[str, Any],
    *,
    commit: str,
    samples: Mapping[str, int],
    training: Mapping[str, Any],
    baseline_info: Mapping[str, Any],
    deviations: Sequence[str],
    controls: Mapping[str, Any] | None = None,
    extra_baselines: Mapping[str, Any] | None = None,
    sensitivity_checks: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Builds an aggregate-only RQ5 ``result.json`` payload for APN.

    The returned dict uses the paired layout read by
    :func:`~pyhealth.benchmarks.port_report.load_port_results` (``paper``,
    ``deviations``, ``scores``, ``summary``) and also records patient-level
    bootstrap intervals, split sizes, training controls, and optional extra
    baselines or leakage sensitivity checks. No patient IDs or per-patient
    predictions are included.

    Args:
        aggregated: Output of :func:`aggregate_multiseed_forecasts`.
        commit: Git commit SHA used for the run.
        samples: Sample counts ``{"train": ..., "validation": ..., "test": ...}``.
        training: Training hyperparameters for APN.
        baseline_info: Baseline model metadata and validation LR selection.
        deviations: Documented deviations from the original paper.
        controls: Optional dataset/task/split control metadata.
        extra_baselines: Optional additional baseline summaries (e.g., linear,
            last-value persistence).
        sensitivity_checks: Optional sensitivity checks (e.g., train-only
            standardization).

    Returns:
        JSON-serializable aggregate report dictionary.

    Examples:
        >>> truth = np.array([[[1.0, 2.0]], [[3.0, np.nan]]])
        >>> a0 = ForecastPredictions(0, ("p0", "p1"), truth, np.nan_to_num(truth))
        >>> b0 = ForecastPredictions(0, ("p0", "p1"), truth, np.nan_to_num(truth) + 1.0)
        >>> agg = aggregate_multiseed_forecasts([(a0, b0)], draws=50)
        >>> rep = build_apn_rq5_report(
        ...     agg,
        ...     commit="abc1234",
        ...     samples={"train": 4, "validation": 2, "test": 2},
        ...     training={"epochs": 10},
        ...     baseline_info={"model": "pyhealth.models.GRUForecaster"},
        ...     deviations=["Synthetic example."],
        ... )
        >>> rep["summary"]["mse"]["direction"]
        'lower'
    """
    report: dict[str, Any] = {
        "paper": copy.deepcopy(_PAPER_META),
        "controls": dict(controls) if controls is not None else {},
        "training": dict(training),
        "baseline": dict(baseline_info),
        "commit": str(commit),
        "samples": {k: int(v) for k, v in samples.items()},
        "patients": {k: int(v) for k, v in samples.items()},
        "n_observed_test_targets": int(aggregated["n_observed_targets"]),
        "seeds": list(aggregated["seeds"]),
        "deviations": list(deviations),
        "scores": copy.deepcopy(aggregated["per_seed"]),
        "summary": copy.deepcopy(aggregated["summary"]),
        "bootstrap_95": copy.deepcopy(aggregated["bootstrap_95"]),
    }
    if extra_baselines:
        report["extra_baselines"] = copy.deepcopy(dict(extra_baselines))
    if sensitivity_checks:
        report["sensitivity_checks"] = copy.deepcopy(dict(sensitivity_checks))
    return report


def _write_json_atomic(path: Path, data: Mapping[str, Any]) -> None:
    """Writes JSON atomically without allowing NaN/Infinity."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, indent=2, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def _extract_forecast(output: Mapping[str, Any]) -> Any:
    return output["forecast"] if "forecast" in output else output["y_prob"]


def _stack_split(
    dataset: Any, device: str, batch_size: int = 256
) -> dict[str, Any]:
    """Reads a SampleDataset once via get_dataloader into contiguous tensors."""
    import torch

    from pyhealth.datasets import get_dataloader

    xs, xts, yts, ys, pids = [], [], [], [], []
    for batch in get_dataloader(dataset, batch_size=batch_size, shuffle=False):
        xs.append(batch["x"].float())
        xts.append(batch["x_time"].float())
        yts.append(batch["y_time"].float())
        ys.append(batch["y"].float())
        pids.extend(str(pid) for pid in batch["patient_id"])
    return {
        "x": torch.cat(xs, dim=0).to(device),
        "x_time": torch.cat(xts, dim=0).to(device),
        "y_time": torch.cat(yts, dim=0).to(device),
        "y": torch.cat(ys, dim=0).to(device),
        "patient_id": tuple(pids),
    }


def _predict_split(
    model: Any,
    split: Mapping[str, Any],
    seed: int,
    batch_size: int = 256,
) -> ForecastPredictions:
    """Runs deterministic inference on a stacked split."""
    import torch

    model.eval()
    n = split["x"].shape[0]
    preds: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = {
                "x": split["x"][start:end],
                "x_time": split["x_time"][start:end],
                "y_time": split["y_time"][start:end],
                "y": split["y"][start:end],
            }
            out = model(**batch)
            preds.append(_extract_forecast(out).detach().cpu().numpy())
    return ForecastPredictions(
        seed=seed,
        patients=split["patient_id"],
        truth=split["y"].cpu().numpy(),
        predictions=np.concatenate(preds, axis=0),
    )


def _pooled_mse_mae(truth: np.ndarray, pred: np.ndarray) -> tuple[float, float]:
    se, ae, count = _patient_error_stats(truth, pred)
    tot = float(count.sum())
    return float(se.sum() / tot), float(ae.sum() / tot)


def _train_model(
    model: Any,
    train_split: Mapping[str, Any],
    val_split: Mapping[str, Any],
    *,
    seed: int,
    lr: float,
    batch_size: int,
    max_epochs: int,
    patience: int,
    lr_decay: float | None = None,
    warmup_constant_epochs: int = 2,
    weight_decay: float = 0.0,
    eval_batch_size: int = 256,
) -> tuple[Any, float, int]:
    """Trains a forecasting model with early stopping on validation MSE."""
    import torch

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = None
    if lr_decay is not None:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda e: (
                1.0
                if e < warmup_constant_epochs
                else lr_decay ** (e - warmup_constant_epochs)
            ),
        )
    n_train = train_split["x"].shape[0]
    best_val = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    wait = 0
    gen = torch.Generator()
    gen.manual_seed(seed)

    device = train_split["x"].device
    for epoch in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=gen).to(device)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            batch = {
                "x": train_split["x"][idx],
                "x_time": train_split["x_time"][idx],
                "y_time": train_split["y_time"][idx],
                "y": train_split["y"][idx],
            }
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            optimizer.step()
        if scheduler is not None:
            scheduler.step()
        val_pred = _predict_split(
            model, val_split, seed=seed, batch_size=eval_batch_size
        )
        val_mse, _ = _pooled_mse_mae(val_pred.truth, val_pred.predictions)
        if val_mse < best_val:
            best_val = val_mse
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_val, best_epoch


def run_apn_physionet2012_benchmark(
    train: Any,
    val: Any,
    test: Any,
    *,
    seeds: Sequence[int] = APN_PHYSIONET2012_SEEDS,
    device: str | None = None,
    max_epochs: int = 200,
    patience: int = 10,
    batch_size: int = 32,
    eval_batch_size: int = 256,
    apn_params: Mapping[str, Any] | None = None,
    apn_lr: float = 0.03,
    apn_lr_decay: float = 0.8,
    gru_hidden_dim: int = 64,
    gru_num_layers: int = 1,
    gru_lrs: Sequence[float] = (3e-4, 1e-3, 3e-3),
    linear_lr: float = 1e-2,
    bootstrap_draws: int = 2000,
    bootstrap_seed: int = 0,
    commit: str = "unknown",
    deviations: Sequence[str] | None = None,
    controls: Mapping[str, Any] | None = None,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Runs the paired multi-seed APN vs. GRU reproduction on PhysioNet 2012.

    Trains :class:`~pyhealth.models.APN` with the paper's architecture and
    exponential decay schedule, tunes :class:`~pyhealth.models.GRUForecaster`
    over ``gru_lrs`` on ``seeds[0]`` validation MSE, trains both models on
    every seed in ``seeds`` using identical splits, and evaluates additional
    simple baselines (:class:`~pyhealth.models.LinearForecaster` and
    :class:`~pyhealth.models.LastValueForecaster`).

    Args:
        train: Training ``SampleDataset`` from ``PhysioNet2012Forecasting``.
        val: Validation ``SampleDataset``.
        test: Held-out test ``SampleDataset``.
        seeds: Integer seeds to run for both APN and GRU.
        device: Torch device string (defaults to ``"cuda"`` if available).
        max_epochs: Maximum training epochs per seed.
        patience: Early-stopping patience on validation MSE.
        batch_size: Training batch size (32 in the APN paper).
        eval_batch_size: Evaluation batch size.
        apn_params: Optional overrides for :class:`~pyhealth.models.APN`
            kwargs (defaults to paper sizes: ``hidden_dim=24``,
            ``num_patches=20``, ``time_dim=8``, ``dropout=0.1``).
        apn_lr: Initial Adam learning rate for APN (0.03 in the paper).
        apn_lr_decay: Per-epoch LR multiplier after epoch 2 (0.8 in the paper).
        gru_hidden_dim: Hidden dimension of ``GRUForecaster``.
        gru_num_layers: Recurrent layers in ``GRUForecaster``.
        gru_lrs: Candidate Adam learning rates tuned on ``seeds[0]`` val MSE.
        linear_lr: Adam learning rate for ``LinearForecaster``.
        bootstrap_draws: Patient-level bootstrap replicates.
        bootstrap_seed: Seed for bootstrap resampling.
        commit: Git commit SHA recorded in the report.
        deviations: Documented deviations from the original paper.
        controls: Optional dataset/task/split metadata.
        output_path: Optional path to write aggregate ``result.json``.

    Returns:
        Aggregate RQ5 report dictionary (compatible with
        :func:`~pyhealth.benchmarks.port_report.load_port_results`).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rng = np.random.default_rng(0)
        >>> def _mk(prefix, n):
        ...     rows = [
        ...         {
        ...             "patient_id": f"{prefix}{i}",
        ...             "x": rng.normal(size=(6, 2)).astype("float32"),
        ...             "x_time": np.arange(6, dtype="float32") / 8.0,
        ...             "y_time": np.array([6.0, 7.0], dtype="float32") / 8.0,
        ...             "y": rng.normal(size=(2, 2)).astype("float32"),
        ...         }
        ...         for i in range(n)
        ...     ]
        ...     return create_sample_dataset(
        ...         rows,
        ...         {"x": "tensor", "x_time": "tensor", "y_time": "tensor"},
        ...         {"y": "tensor"},
        ...     )
        >>> rep = run_apn_physionet2012_benchmark(
        ...     _mk("tr", 4), _mk("va", 2), _mk("te", 2),
        ...     seeds=(0,), device="cpu", max_epochs=1, patience=1,
        ...     apn_params={"hidden_dim": 8, "num_patches": 2, "time_dim": 4},
        ...     gru_hidden_dim=8, gru_lrs=(1e-3,), bootstrap_draws=20,
        ... )
        >>> sorted(rep["summary"].keys())
        ['mae', 'mse']
    """
    import torch

    from pyhealth.models import (
        APN,
        GRUForecaster,
        LastValueForecaster,
        LinearForecaster,
    )
    from pyhealth.utils import set_seed

    if not seeds:
        raise ValueError("seeds must be nonempty")
    if not gru_lrs:
        raise ValueError("gru_lrs must be nonempty")

    resolved_device = (
        device
        if device is not None
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    apn_cfg = {
        "hidden_dim": 24,
        "num_patches": 20,
        "time_dim": 8,
        "dropout": 0.1,
    }
    if apn_params:
        apn_cfg.update(apn_params)

    train_split = _stack_split(train, resolved_device, batch_size=eval_batch_size)
    val_split = _stack_split(val, resolved_device, batch_size=eval_batch_size)
    test_split = _stack_split(test, resolved_device, batch_size=eval_batch_size)

    # 1. Tune GRU learning rate on seeds[0] validation MSE.
    tune_seed = int(seeds[0])
    gru_lr_val: dict[str, float] = {}
    best_gru_lr = float(gru_lrs[0])
    best_gru_val = float("inf")
    first_gru_model = None
    first_gru_epoch = 0
    for cand_lr in gru_lrs:
        set_seed(tune_seed)
        cand_model = GRUForecaster(
            train, hidden_dim=gru_hidden_dim, num_layers=gru_num_layers
        ).to(resolved_device)
        cand_model, val_mse, best_ep = _train_model(
            cand_model,
            train_split,
            val_split,
            seed=tune_seed,
            lr=float(cand_lr),
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            eval_batch_size=eval_batch_size,
        )
        logger.info(
            "GRU tuning lr=%g seed=%d val_mse=%.6f (best_epoch=%d)",
            cand_lr,
            tune_seed,
            val_mse,
            best_ep,
        )
        gru_lr_val[str(cand_lr)] = round(float(val_mse), 6)
        if val_mse < best_gru_val:
            best_gru_val = val_mse
            best_gru_lr = float(cand_lr)
            first_gru_model = cand_model
            first_gru_epoch = best_ep

    # 2. Run APN and GRU on every seed, plus LinearForecaster for context.
    seed_pairs: list[tuple[ForecastPredictions, ForecastPredictions]] = []
    apn_val_mses: list[float] = []
    apn_best_epochs: list[int] = []
    gru_val_mses: list[float] = []
    gru_best_epochs: list[int] = []
    linear_scores: list[tuple[float, float]] = []

    for idx, raw_seed in enumerate(seeds):
        seed = int(raw_seed)
        # APN
        set_seed(seed)
        apn_model = APN(train, **apn_cfg).to(resolved_device)
        apn_model, apn_val, apn_ep = _train_model(
            apn_model,
            train_split,
            val_split,
            seed=seed,
            lr=apn_lr,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            lr_decay=apn_lr_decay,
            warmup_constant_epochs=2,
            eval_batch_size=eval_batch_size,
        )
        apn_pred = _predict_split(
            apn_model, test_split, seed=seed, batch_size=eval_batch_size
        )
        apn_test_mse, apn_test_mae = _pooled_mse_mae(
            apn_pred.truth, apn_pred.predictions
        )
        logger.info(
            "APN seed=%d val_mse=%.6f test_mse=%.6f test_mae=%.6f (ep=%d)",
            seed,
            apn_val,
            apn_test_mse,
            apn_test_mae,
            apn_ep,
        )
        apn_val_mses.append(round(float(apn_val), 6))
        apn_best_epochs.append(int(apn_ep))

        # GRU baseline
        if idx == 0 and first_gru_model is not None:
            gru_model = first_gru_model
            gru_val = best_gru_val
            gru_ep = first_gru_epoch
        else:
            set_seed(seed)
            gru_model = GRUForecaster(
                train, hidden_dim=gru_hidden_dim, num_layers=gru_num_layers
            ).to(resolved_device)
            gru_model, gru_val, gru_ep = _train_model(
                gru_model,
                train_split,
                val_split,
                seed=seed,
                lr=best_gru_lr,
                batch_size=batch_size,
                max_epochs=max_epochs,
                patience=patience,
                eval_batch_size=eval_batch_size,
            )
        gru_pred = _predict_split(
            gru_model, test_split, seed=seed, batch_size=eval_batch_size
        )
        gru_test_mse, gru_test_mae = _pooled_mse_mae(
            gru_pred.truth, gru_pred.predictions
        )
        logger.info(
            "GRU seed=%d val_mse=%.6f test_mse=%.6f test_mae=%.6f (ep=%d)",
            seed,
            gru_val,
            gru_test_mse,
            gru_test_mae,
            gru_ep,
        )
        gru_val_mses.append(round(float(gru_val), 6))
        gru_best_epochs.append(int(gru_ep))
        seed_pairs.append((apn_pred, gru_pred))

        # LinearForecaster context baseline
        set_seed(seed)
        lin_model = LinearForecaster(train).to(resolved_device)
        lin_model, _, _ = _train_model(
            lin_model,
            train_split,
            val_split,
            seed=seed,
            lr=linear_lr,
            batch_size=batch_size,
            max_epochs=max_epochs,
            patience=patience,
            eval_batch_size=eval_batch_size,
        )
        lin_pred = _predict_split(
            lin_model, test_split, seed=seed, batch_size=eval_batch_size
        )
        linear_scores.append(_pooled_mse_mae(lin_pred.truth, lin_pred.predictions))

    # 3. Persistence (LastValueForecaster) deterministic baseline.
    locf_model = LastValueForecaster(train).to(resolved_device)
    locf_pred = _predict_split(
        locf_model, test_split, seed=int(seeds[0]), batch_size=eval_batch_size
    )
    locf_mse, locf_mae = _pooled_mse_mae(locf_pred.truth, locf_pred.predictions)

    aggregated = aggregate_multiseed_forecasts(
        seed_pairs,
        draws=bootstrap_draws,
        bootstrap_seed=bootstrap_seed,
    )

    lin_arr = np.asarray(linear_scores, dtype=np.float64)
    extra_baselines = {
        "linear_forecaster": {
            "model": "pyhealth.models.LinearForecaster",
            "learning_rate": linear_lr,
            "mse_mean": round(float(lin_arr[:, 0].mean()), 6),
            "mse_std": round(float(lin_arr[:, 0].std(ddof=0)), 6),
            "mae_mean": round(float(lin_arr[:, 1].mean()), 6),
            "mae_std": round(float(lin_arr[:, 1].std(ddof=0)), 6),
        },
        "last_value_forecaster": {
            "model": "pyhealth.models.LastValueForecaster",
            "mse": round(float(locf_mse), 6),
            "mae": round(float(locf_mae), 6),
        },
    }

    default_deviations = [
        (
            "PyHealth's PhysioNet2012Forecasting bins hours 0-35 and scales "
            "times by hour/48, whereas the upstream tsdm loader scales by "
            "hour/47 with a 35.5/48 cutoff (~hour 34.8) and drops each "
            "record's final hourly bin."
        ),
        (
            "PhysioNet2012Forecasting yields 11,917 stays after filtering "
            "empty contexts/targets vs. 11,981 reported in Table 1 of Liu et "
            "al. (AAAI 2026)."
        ),
        (
            "Standardization follows the paper's all-record z-score "
            "convention in the primary run; a leakage-free train-only "
            "standardization check is reported separately when run via the "
            "CLI."
        ),
    ]

    report = build_apn_rq5_report(
        aggregated,
        commit=commit,
        samples={
            "train": len(train),
            "validation": len(val),
            "test": len(test),
        },
        training={
            "source": "APN paper Table 2 / Section 4.1 PhysioNet 2012 protocol",
            "model": "pyhealth.models.APN",
            "model_params": apn_cfg,
            "optimizer": "Adam",
            "learning_rate": apn_lr,
            "lr_decay": apn_lr_decay,
            "warmup_constant_epochs": 2,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "monitor": "val_mse",
            "validation_mse_per_seed": apn_val_mses,
            "best_epochs": apn_best_epochs,
        },
        baseline_info={
            "model": "pyhealth.models.GRUForecaster",
            "hidden_dim": gru_hidden_dim,
            "num_layers": gru_num_layers,
            "optimizer": "Adam",
            "learning_rate": best_gru_lr,
            "learning_rate_validation_mse": gru_lr_val,
            "batch_size": batch_size,
            "max_epochs": max_epochs,
            "patience": patience,
            "validation_mse_per_seed": gru_val_mses,
            "best_epochs": gru_best_epochs,
        },
        deviations=default_deviations if deviations is None else deviations,
        controls=controls,
        extra_baselines=extra_baselines,
    )

    if output_path is not None:
        _write_json_atomic(Path(output_path), report)

    return report
