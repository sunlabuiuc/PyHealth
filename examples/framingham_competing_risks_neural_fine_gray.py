"""Neural Fine-Gray on Framingham: reproduction and ablations in PyHealth.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
Jeanselme, Yoon, Tom and Barrett, CHIL 2023.
https://proceedings.mlr.press/v209/jeanselme23a.html

Pipeline: ``FraminghamDataset`` -> ``CompetingRisksFramingham`` ->
``CompetingRisksPreprocessor`` (fitted on training patients only) ->
``NeuralFineGray`` trained with ``Trainer`` -> competing-risk Brier score and
concordance at the paper's horizons (the 0.25, 0.5 and 0.75 quantiles of the
uncensored event times). The protocol follows the paper: 5-fold
cross-validation stratified by event type, 10% of each development fold held
out for early stopping and model selection, random search over the paper's
grid (learning rate, batch size, dropout, depth and width), Adam, Tanh
activations and float64 parameters.

Ablation arms (every arm reuses the configuration selected for ``competing``
and the same patient folds, so differences are paired by fold):

``competing``
    The paper's model: exact joint likelihood with the balancing network.
``non_competing``
    The paper's Non-Competing model, ``cause_specific=True`` (Table 3).
``weight_exp`` / ``weight_softplus``
    Exponential / softplus instead of squared positive-weight parameters.
``log_time``
    The monotonic heads see ``log(1 + t)`` instead of ``t``.
``ranking``
    DeepHit's pairwise ranking penalty added to the likelihood.
``risk_score``
    Only the 7 Framingham risk-score covariates instead of all 18.
``death_censored``
    Death treated as censoring: a single-risk CVD model on the same patients.

Usage::

    # End-to-end smoke run on fabricated data (no download, a few minutes):
    python examples/framingham_competing_risks_neural_fine_gray.py \\
        --synthetic --output-dir runs/synthetic --trials 2 --epochs 20

    # The study on the real cohort (framingham.csv in --data-root):
    python examples/framingham_competing_risks_neural_fine_gray.py \\
        --data-root /data/framingham --output-dir runs/framingham \\
        --trials 20 --paper-metrics

    # Folds can run in separate processes (--fold k), then be merged:
    python examples/framingham_competing_risks_neural_fine_gray.py \\
        --data-root /data/framingham --output-dir runs/framingham --report-only

Outputs: ``fold-k/metrics.json`` and ``fold-k/selection.json`` per fold,
then ``metrics.csv`` (every score), ``summary.csv`` (mean and SD over folds),
``paired_differences.csv`` (arm minus ``competing`` per fold) and
``RESULTS.md``. Measured results and their discussion are in
``examples/framingham_competing_risks_neural_fine_gray_results.md``.

``--paper-metrics`` additionally scores every arm with the authors' own
convention (scikit-survival's IPCW concordance and Brier score with each cause
treated as a binary outcome and the other cause censored), which is the
convention behind the paper's Tables 2 and 3; the primary PyHealth metrics keep
competing events as known outcomes.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import time
from collections.abc import Sequence
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split

from pyhealth.datasets import FraminghamDataset, create_sample_dataset, get_dataloader
from pyhealth.metrics.competing_risks import (
    CensoringDistribution,
    MetricSupportError,
    competing_risk_brier,
    competing_risk_concordance,
)
from pyhealth.models import NeuralFineGray
from pyhealth.tasks import CompetingRisksFramingham, CompetingRisksPreprocessor
from pyhealth.tasks.competing_risks_framingham import (
    FRAMINGHAM_CATEGORICAL,
    FRAMINGHAM_NUMERIC,
)
from pyhealth.trainer import Trainer

Sample = dict[str, Any]
QUANTILES = (0.25, 0.5, 0.75)
BASE_ARM = "competing"
RISK_NAMES = {1: "CVD", 2: "Death"}
SEARCH_GRID = {
    "layers": [[width] * depth for width in (25, 50) for depth in (1, 2, 3, 4)],
    "layers_surv": [[width] * depth for width in (25, 50) for depth in (1, 2, 3, 4)],
    "dropout": [0.0, 0.25, 0.5, 0.75],
    "learning_rate": [1e-3, 1e-4],
    "batch": [100, 250],
}
"""The paper's random-search grid (Section 4.3)."""

# Paper Table 2 (Framingham, CVD) and Table 3 (Competing vs Non-Competing).
PAPER = {
    ("competing", 1, "concordance"): (0.872, 0.812, 0.782),
    ("competing", 1, "brier"): (0.050, 0.095, 0.128),
    ("competing", 2, "concordance"): (0.745, 0.717, 0.713),
    ("competing", 2, "brier"): (0.027, 0.070, 0.112),
    ("non_competing", 1, "concordance"): (0.862, 0.807, 0.780),
    ("non_competing", 1, "brier"): (0.053, 0.099, 0.129),
    ("non_competing", 2, "concordance"): (0.741, 0.718, 0.719),
    ("non_competing", 2, "brier"): (0.027, 0.071, 0.109),
}


def arm_configurations(ranking_weight: float, ranking_sigma: float) -> dict[str, dict]:
    """Describe every ablation arm as task and model keyword arguments.

    Args:
        ranking_weight: Weight of the DeepHit penalty in the ``ranking`` arm.
        ranking_sigma: Temperature of that penalty.

    Returns:
        Arm name mapped to ``{"task": kwargs, "model": kwargs}``.

    Examples:
        >>> sorted(arm_configurations(0.5, 0.1))[:3]
        ['competing', 'death_censored', 'log_time']
    """
    return {
        "competing": {"task": {}, "model": {}},
        "non_competing": {"task": {}, "model": {"cause_specific": True}},
        "weight_exp": {"task": {}, "model": {"weight_transform": "exp"}},
        "weight_softplus": {"task": {}, "model": {"weight_transform": "softplus"}},
        "log_time": {"task": {}, "model": {"log_time": True}},
        "ranking": {
            "task": {},
            "model": {"ranking_weight": ranking_weight, "ranking_sigma": ranking_sigma},
        },
        "risk_score": {"task": {"covariates": "risk_score"}, "model": {}},
        "death_censored": {"task": {"competing": False}, "model": {}},
    }


def synthetic_csv(path: Path, seed: int, size: int = 400) -> None:
    """Write a fabricated Framingham-shaped CSV for an end-to-end smoke run.

    Covariates are random, event times are exponential with rates that depend
    on age and systolic blood pressure, and about a third of the participants
    are censored. Some baseline values are blank so that the run exercises the
    missingness mask and training-only imputation. Nothing comes from the real
    cohort.

    Args:
        path: CSV destination; parent directories are created.
        seed: Seed of the fabricated records.
        size: Number of participants.

    Examples:
        >>> import tempfile
        >>> with tempfile.TemporaryDirectory() as d:
        ...     synthetic_csv(Path(d) / "framingham.csv", 0, size=5)
        ...     len(open(Path(d) / "framingham.csv").read().splitlines())
        6
    """
    rng = np.random.default_rng(seed)
    rows = []
    for index in range(size):
        age = rng.uniform(35, 70)
        sysbp = rng.normal(132, 20)
        risk = math.exp(0.05 * (age - 50) + 0.01 * (sysbp - 130))
        time_cvd = rng.exponential(5000 / risk)
        time_death = rng.exponential(7000 / risk)
        censor = rng.uniform(2000, 9000)
        end = min(time_cvd, time_death, censor)
        cvd = end == time_cvd
        # Non-events carry the end of follow-up in their time column, as in
        # the teaching dataset; a death after CVD keeps its own later time.
        time_dth = min(time_death, censor) if cvd else end
        row = {
            "RANDID": str(10_000 + index),
            "TIME": 0,
            "PERIOD": 1,
            **{
                name: int(rng.choice(codes))
                for name, codes in FRAMINGHAM_CATEGORICAL.items()
            },
            "AGE": round(age, 1),
            "SYSBP": round(sysbp, 1),
            "DIABP": round(rng.normal(82, 11), 1),
            "TOTCHOL": round(rng.normal(237, 44), 1),
            "CIGPDAY": int(rng.integers(0, 40)),
            "BMI": round(rng.normal(25.8, 4.1), 2),
            "HEARTRTE": int(rng.integers(50, 110)),
            "GLUCOSE": round(rng.normal(82, 24), 1),
            "CVD": int(cvd),
            "DEATH": int(time_death <= censor),
            "TIMECVD": int(end),
            "TIMEDTH": int(time_dth),
        }
        for name in FRAMINGHAM_NUMERIC:
            if rng.random() < 0.03:
                row[name] = ""
        rows.append(row)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_samples(
    root: Path, cache_dir: Path, task_kwargs: dict[str, Any]
) -> list[Sample]:
    """Load one baseline sample per participant through the public PyHealth API.

    Args:
        root: Directory containing framingham.csv.
        cache_dir: PyHealth cache directory for the event table and task.
        task_kwargs: Keyword arguments of CompetingRisksFramingham.

    Returns:
        Raw (un-imputed, unscaled) samples sorted by patient id.
    """
    dataset = FraminghamDataset(str(root), cache_dir=str(cache_dir), num_workers=1)
    samples = dataset.set_task(CompetingRisksFramingham(**task_kwargs), num_workers=1)
    samples = sorted(samples, key=lambda sample: sample["patient_id"])
    if len({sample["patient_id"] for sample in samples}) != len(samples):
        raise ValueError("Expected exactly one baseline sample per participant")
    return samples


def horizons_from(samples: list[Sample]) -> list[float]:
    """Paper horizons: quantiles of the uncensored event times of the cohort.

    Args:
        samples: Samples with ``time`` and ``event`` fields.

    Returns:
        The 0.25, 0.5 and 0.75 quantiles of the event times, in task units.

    Examples:
        >>> horizons_from([{"time": t, "event": 1} for t in (1.0, 2.0, 3.0, 4.0)])
        [1.75, 2.5, 3.25]
    """
    times = np.array([s["time"] for s in samples if s["event"] != 0], dtype=float)
    return [float(value) for value in np.quantile(times, QUANTILES)]


def fit_model(
    train: list[Sample],
    validation: list[Sample],
    config: dict[str, Any],
    model_kwargs: dict[str, Any],
    num_risks: int,
    args: argparse.Namespace,
) -> tuple[NeuralFineGray, dict[str, Any]]:
    """Train one Neural Fine-Gray configuration with the PyHealth Trainer.

    Early stopping and model selection use the validation ``loss`` (the plain
    negative log-likelihood unless the arm adds the ranking penalty).

    Args:
        train: Preprocessed training samples.
        validation: Preprocessed validation samples (same statistics).
        config: Sampled ``layers``, ``layers_surv``, ``dropout``,
            ``learning_rate`` and ``batch``.
        model_kwargs: Arm-specific NeuralFineGray options.
        num_risks: Number of competing events in the labels.
        args: Device, seed, epoch limit and patience.

    Returns:
        The model in evaluation mode and a record with the validation NLL,
        epochs trained, parameter count and wall time.
    """
    schema_in = {"features": "raw", "missing_mask": "raw"}
    schema_out = {"time": "raw", "event": "raw"}
    train_dataset = create_sample_dataset(train, schema_in, schema_out)
    val_dataset = create_sample_dataset(validation, schema_in, schema_out)
    torch.manual_seed(args.seed)
    model = NeuralFineGray(
        train_dataset,
        len(train[0]["features"]),
        num_risks=num_risks,
        hidden_dims=tuple(config["layers"]),
        survival_dims=tuple(config["layers_surv"]),
        dropout=config["dropout"],
        **model_kwargs,
    ).to(args.device)
    train_loader = get_dataloader(
        train_dataset, batch_size=config["batch"], shuffle=True, seed=args.seed
    )
    val_loader = get_dataloader(val_dataset, batch_size=512, shuffle=False)
    trainer = Trainer(model, device=args.device, enable_logging=False)
    steps = [0]

    def count_steps(module: NeuralFineGray, inputs: Any, output: Any) -> None:
        """Count training batches without counting validation forwards."""
        if module.training:
            steps[0] += 1

    hook = model.register_forward_hook(count_steps)
    started = time.perf_counter()
    try:
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            trainer.train(
                train_loader,
                val_loader,
                epochs=args.epochs,
                patience=args.patience,
                optimizer_params={"lr": config["learning_rate"]},
                monitor="loss",
                monitor_criterion="min",
            )
    finally:
        hook.remove()
    model.eval()
    batch = {key: [s[key] for s in validation] for key in (*schema_in, *schema_out)}
    with torch.no_grad():
        output = model(**batch)
    info = {
        "config": config,
        "model_kwargs": model_kwargs,
        "validation_nll": float(output["nll"]),
        "validation_loss": float(output["loss"]),
        "epochs": math.ceil(steps[0] / max(1, len(train_loader))),
        "parameters": sum(p.numel() for p in model.parameters()),
        "seconds": time.perf_counter() - started,
    }
    if not math.isfinite(info["validation_nll"]):
        raise FloatingPointError("Nonfinite validation likelihood")
    return model, info


def evaluate_predictions(
    predictions: np.ndarray,
    train: list[Sample],
    test: list[Sample],
    horizons: Sequence[float],
    paper_metrics: bool = False,
) -> list[dict[str, Any]]:
    """Score CIFs at every horizon and cause with the PyHealth metrics.

    Args:
        predictions: Held-out CIFs ``[patients, horizons, risks]`` in task
            time units matching ``horizons``.
        train: Raw training samples; their labels fit the censoring weights.
        test: Raw held-out samples in prediction order.
        horizons: Scoring times in task units.
        paper_metrics: Also compute the authors' binary-cause convention with
            scikit-survival (``lane="paper_binary_cause"``).

    Returns:
        One row per lane, horizon, cause and metric with ``value`` or an
        ``unsupported`` reason.

    Examples:
        >>> train = [{"time": t, "event": e} for t, e in ((1, 1), (2, 2), (3, 0))]
        >>> rows = evaluate_predictions(
        ...     np.zeros((3, 1, 2)) + 0.5, train, train, [1.5]
        ... )
        >>> sorted({row["metric"] for row in rows})
        ['brier', 'concordance']
    """
    if predictions.ndim != 3 or predictions.shape[:2] != (len(test), len(horizons)):
        raise ValueError("predictions must be [patients, horizons, risks]")
    decreasing = (np.diff(predictions, axis=1) < -1e-8).any()
    if not np.isfinite(predictions).all() or decreasing:
        raise FloatingPointError("CIFs must be finite and nondecreasing in time")
    train_time = np.array([s["time"] for s in train], float)
    train_event = np.array([s["event"] for s in train], int)
    test_time = np.array([s["time"] for s in test], float)
    test_event = np.array([s["event"] for s in test], int)
    censoring = CensoringDistribution(train_time, train_event)
    rows = []
    for position, horizon in enumerate(horizons):
        for risk in range(1, predictions.shape[2] + 1):
            scores = np.clip(predictions[:, position, risk - 1], 0.0, 1.0)
            for metric, function in (
                ("brier", competing_risk_brier),
                ("concordance", competing_risk_concordance),
            ):
                row = {
                    "lane": "pyhealth",
                    "horizon": horizon,
                    "quantile": QUANTILES[position],
                    "risk": risk,
                    "metric": metric,
                }
                try:
                    value = function(
                        test_time, test_event, scores, horizon, risk, censoring
                    )
                    value = value[0] if isinstance(value, tuple) else value
                    row.update(status="ok", value=float(value))
                except MetricSupportError as error:
                    row.update(status="unsupported", reason=str(error))
                rows.append(row)
            if paper_metrics:
                rows.extend(
                    paper_convention_metrics(
                        scores,
                        (train_time, train_event),
                        (test_time, test_event),
                        horizon,
                        position,
                        risk,
                    )
                )
    return rows


def paper_convention_metrics(
    scores: np.ndarray,
    train: tuple[np.ndarray, np.ndarray],
    test: tuple[np.ndarray, np.ndarray],
    horizon: float,
    position: int,
    risk: int,
) -> list[dict[str, Any]]:
    """Score one cause the way the authors' analysis notebook does.

    Each cause is a binary outcome and the other cause is censoring;
    scikit-survival's IPCW concordance (truncated at the horizon) and Brier
    score are applied to ``1 - CIF``. Held-out records with the target event
    after the longest training follow-up are dropped, as in the reference.

    Args:
        scores: Target-cause CIF at the horizon for every held-out patient.
        train: Training ``(times, events)``.
        test: Held-out ``(times, events)``.
        horizon: Scoring time.
        position: Index of the horizon among the paper quantiles.
        risk: Target cause.

    Returns:
        Two rows with ``lane="paper_binary_cause"``.
    """
    from sksurv.metrics import brier_score, concordance_index_ipcw
    from sksurv.util import Surv

    train_time, train_event = train
    test_time, test_event = test
    keep = (test_time < train_time.max()) | (test_event != risk)
    train_labels = Surv.from_arrays(train_event == risk, train_time)
    test_labels = Surv.from_arrays(test_event[keep] == risk, test_time[keep])
    rows = []
    for metric in ("brier", "concordance"):
        row = {
            "lane": "paper_binary_cause",
            "horizon": horizon,
            "quantile": QUANTILES[position],
            "risk": risk,
            "metric": metric,
        }
        try:
            if metric == "brier":
                value = brier_score(
                    train_labels, test_labels, (1 - scores[keep])[:, None], [horizon]
                )[1][0]
            else:
                value = concordance_index_ipcw(
                    train_labels, test_labels, scores[keep], tau=horizon
                )[0]
            row.update(status="ok", value=float(value))
        except ValueError as error:
            row.update(status="unsupported", reason=str(error))
        rows.append(row)
    return rows


def predict(
    model: NeuralFineGray,
    processor: CompetingRisksPreprocessor,
    samples: list[Sample],
    horizons: Sequence[float],
) -> np.ndarray:
    """Predict CIFs for raw samples at horizons given in task time units."""
    processed = processor.transform(samples)
    scale = processor.state["time_scale"]
    with torch.no_grad():
        curves = model.predict_cif(
            [s["features"] for s in processed],
            np.asarray(horizons, float) / scale,
            [s["missing_mask"] for s in processed],
        )
    return curves.cpu().numpy()


def run_fold(
    fold: int,
    split: tuple[np.ndarray, np.ndarray, np.ndarray],
    data: dict[str, list[Sample]],
    arms: dict[str, dict],
    horizons: Sequence[float],
    args: argparse.Namespace,
) -> None:
    """Select hyperparameters on the base arm, then train and score every arm.

    Args:
        fold: Fold index.
        split: Training, validation and test sample indices.
        data: Raw samples per task variant, keyed by the task kwargs JSON.
        arms: Arm configurations from :func:`arm_configurations`.
        horizons: Scoring times in task units.
        args: Parsed command-line options.
    """
    directory = args.output_dir / f"fold-{fold}"
    directory.mkdir(parents=True, exist_ok=True)
    training, validating, testing = split
    rows: list[dict[str, Any]] = []
    selection: dict[str, Any] = {"fold": fold, "trials": []}
    configs = list(
        ParameterSampler(SEARCH_GRID, n_iter=args.trials, random_state=args.seed)
    )
    best_config, best_nll = None, math.inf
    for name, arm in arms.items():
        if args.arms and name not in args.arms:
            continue
        samples = data[json.dumps(arm["task"], sort_keys=True)]
        train = [samples[i] for i in training]
        validation = [samples[i] for i in validating]
        test = [samples[i] for i in testing]
        num_risks = 1 if arm["task"].get("competing") is False else 2
        processor = CompetingRisksPreprocessor().fit(train)
        processed_train = processor.transform(train)
        processed_validation = processor.transform(validation)
        if name == BASE_ARM or best_config is None:
            # Random search on the base arm; other arms reuse its selection.
            for trial, config in enumerate(configs):
                _, info = fit_model(
                    processed_train,
                    processed_validation,
                    config,
                    arm["model"],
                    num_risks,
                    args,
                )
                selection["trials"].append({"trial": trial, **info})
                print(
                    f"fold={fold} trial={trial} nll={info['validation_nll']:.5f} "
                    f"epochs={info['epochs']} {info['seconds']:.0f}s",
                    flush=True,
                )
                if info["validation_nll"] < best_nll:
                    best_config, best_nll = config, info["validation_nll"]
        model, info = fit_model(
            processed_train,
            processed_validation,
            best_config,
            arm["model"],
            num_risks,
            args,
        )
        selection[name] = info
        predictions = predict(model, processor, test, horizons)
        for row in evaluate_predictions(
            predictions, train, test, horizons, args.paper_metrics
        ):
            rows.append({"fold": fold, "arm": name, **row})
        np.savez_compressed(
            directory / f"predictions_{name}.npz",
            cif=predictions,
            time=[s["time"] for s in test],
            event=[s["event"] for s in test],
        )
        print(f"fold={fold} arm={name} epochs={info['epochs']} done", flush=True)
    (directory / "metrics.json").write_text(json.dumps(rows, indent=1))
    (directory / "selection.json").write_text(json.dumps(selection, indent=1))


def report(output_dir: Path, horizons: Sequence[float]) -> pd.DataFrame:
    """Aggregate fold metrics into CSV tables and a Markdown summary.

    Args:
        output_dir: Directory containing ``fold-*/metrics.json``.
        horizons: Scoring times, for the Markdown header.

    Returns:
        The long metrics table that was written to ``metrics.csv``.
    """
    rows = []
    for path in sorted(output_dir.glob("fold-*/metrics.json")):
        rows.extend(json.loads(path.read_text()))
    if not rows:
        raise FileNotFoundError(f"No fold metrics under {output_dir}")
    frame = pd.DataFrame(rows)
    if "value" not in frame:
        frame["value"] = np.nan
    frame.to_csv(output_dir / "metrics.csv", index=False)
    scored = frame[frame.status == "ok"]
    keys = ["lane", "arm", "risk", "metric", "quantile"]
    summary = scored.groupby(keys).value.agg(["mean", "std", "count"]).reset_index()
    summary.to_csv(output_dir / "summary.csv", index=False)
    base = scored[scored.arm == BASE_ARM].set_index(["fold", *keys[2:], "lane"]).value
    pairs = []
    for arm, group in scored[scored.arm != BASE_ARM].groupby("arm"):
        indexed = group.set_index(["fold", *keys[2:], "lane"]).value
        common = indexed.index.intersection(base.index)
        difference = (indexed[common] - base[common]).reset_index()
        difference["arm"] = arm
        pairs.append(difference)
    paired = pd.concat(pairs) if pairs else pd.DataFrame()
    paired.to_csv(output_dir / "paired_differences.csv", index=False)
    lines = [
        "# Framingham Neural Fine-Gray results",
        "",
        "Horizons (task time units): "
        + ", ".join(f"{h:.1f}" for h in horizons)
        + f"; folds scored: {sorted(frame.fold.unique().tolist())}.",
        "",
    ]
    for lane, lane_summary in summary.groupby("lane"):
        lines += [f"## Lane: {lane}", ""]
        for risk, risk_summary in lane_summary.groupby("risk"):
            lines += [
                f"### Risk {risk} ({RISK_NAMES.get(int(risk), risk)})",
                "",
                "| Arm | Metric | q0.25 | q0.50 | q0.75 |",
                "|---|---|---:|---:|---:|",
            ]
            for (arm, metric), cell in risk_summary.groupby(["arm", "metric"]):
                values = cell.set_index("quantile").reindex(QUANTILES)
                text = " | ".join(
                    "n/a" if np.isnan(m) else f"{m:.3f} ({s:.3f})"
                    for m, s in zip(values["mean"], values["std"].fillna(0))
                )
                lines.append(f"| {arm} | {metric} | {text} |")
                paper = PAPER.get((arm, int(risk), metric))
                if paper and lane == "paper_binary_cause":
                    lines.append(
                        f"| {arm} (paper) | {metric} | "
                        + " | ".join(f"{p:.3f}" for p in paper)
                        + " |"
                    )
            lines.append("")
    unsupported = int((frame.status != "ok").sum())
    lines.append(f"Unsupported metric rows: {unsupported}. See metrics.csv.")
    (output_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")
    return frame


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse and validate command-line options.

    Args:
        argv: Arguments, or None for the process arguments.

    Returns:
        The parsed namespace.

    Examples:
        >>> parse_args(["--synthetic", "--output-dir", "runs/x"]).folds
        5
    """
    parser = argparse.ArgumentParser(description=__doc__.split("Usage::")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--data-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--fold", type=int, default=None, help="Run one fold only")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arms", nargs="*", default=None)
    parser.add_argument("--ranking-weight", type=float, default=0.5)
    parser.add_argument("--ranking-sigma", type=float, default=0.1)
    parser.add_argument("--paper-metrics", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)
    if args.folds < 2 or min(args.trials, args.epochs, args.patience) < 1:
        parser.error("Require folds >= 2 and positive trials, epochs and patience")
    if args.fold is not None and not 0 <= args.fold < args.folds:
        parser.error("--fold must lie in [0, folds)")
    return args


def main(argv: Sequence[str] | None = None) -> None:
    """Run the Framingham study: data, folds, selection, arms and report."""
    args = parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.threads)
    arms = arm_configurations(args.ranking_weight, args.ranking_sigma)
    if args.synthetic:
        root = args.output_dir / "synthetic-source"
        if not (root / "framingham.csv").exists():
            synthetic_csv(root / "framingham.csv", args.seed)
    else:
        root = args.data_root
    cache = args.output_dir / "cache"
    data = {
        key: load_samples(root, cache, json.loads(key))
        for key in {json.dumps(arm["task"], sort_keys=True) for arm in arms.values()}
    }
    base = data[json.dumps({}, sort_keys=True)]
    horizons = horizons_from(base)
    if args.report_only:
        report(args.output_dir, horizons)
        print((args.output_dir / "RESULTS.md").read_text())
        return
    labels = np.array([s["event"] for s in base])
    splitter = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
    for fold, (development, testing) in enumerate(splitter.split(labels, labels)):
        if args.fold is not None and fold != args.fold:
            continue
        training, validating = train_test_split(
            development,
            test_size=0.1,
            stratify=labels[development],
            random_state=args.seed + fold,
        )
        run_fold(fold, (training, validating, testing), data, arms, horizons, args)
    report(args.output_dir, horizons)
    print((args.output_dir / "RESULTS.md").read_text())


if __name__ == "__main__":
    main()
