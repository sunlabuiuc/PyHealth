"""Run PyHealth GRAFT on synthetic or local Rotterdam/GBSG survival data.

Contributors (UIUC CS598 Deep Learning for Healthcare):
Shiyuan Wang (NetID: shiyuan8; GitHub: Saran-Wang).
Kyle Cruz (NetID: kcruz27; GitHub: kcruz27).
Dangelo Feliciano (NetID: dfeli3; GitHub: dangelofeli).
Dataset/task reuse: https://github.com/sunlabuiuc/PyHealth/pull/1443

Paper: GRAFT: Decoupling Ranking and Calibration for Survival Analysis.
https://proceedings.mlr.press/v340/ashhad26a.html

Offline smoke run (no downloads):
    python examples/gbsg_survival_graft.py --epochs 3 --output-dir /tmp/graft-demo

Paired five-arm ablation for one seed/fold (offline by default):
    python examples/gbsg_survival_graft.py --ablation --epochs 3 \
        --output-dir /tmp/graft-ablation-demo

Real GBSG, using the existing loader and duration/event task:
    python examples/gbsg_survival_graft.py --gbsg-root /data/gbsg_csv \
        --epochs 1000 --patience 8 --output-dir /tmp/graft-gbsg

Outer GRAFT-style row fold with an inner validation partition:
    python examples/gbsg_survival_graft.py --gbsg-root /data/gbsg_csv \
        --protocol graft-cv --fold 1 --seed 42 --epochs 1000 \
        --output-dir /tmp/graft-fold1

Use a fresh output directory. Optional dependencies: lifelines and torchsort
(built for your installed PyTorch). GBSG CSV preparation is provided by
pyhealth.datasets.prepare_gbsg_csv; the example does not download patient data.

Default grouped 80/10/10 partitions keep identical feature/outcome records
together. graft-cv pools source train/test groups in original order, uses the
original three-fold row split, then holds out 15% of the outer training pool
for validation. Both modes fit normalization only on actual training records.
Validation selects the neural checkpoint; training records fit calibration.
These choices differ from the release's whole-cohort scaling, training-loss
stopping and retained final weights. This is not an exact paper reproduction.

Primary Harrell C-index uses lifelines with raw scores, matching GRAFT. A
separate PyHealth C-index uses negative raw scores (larger risk = earlier event)
and excludes equal-duration pairs; lifelines includes some observed/censored
ties. IBS uses training-fitted censoring KM, 50 evaluation-range times, and the
released 0.01 censoring floor. Valid times use aligned integration coordinates.
Neither metric is the Antolini C-index/IBS protocol used by SurvivalMDN.
Use --reg-weight and --linear-only to run individual ablation settings.
Select settings using validation results. Synthetic scores demonstrate execution
only; they are not GBSG results. Checkpoints contain training reference data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import KFold, train_test_split

from pyhealth.datasets import GBSGDataset, create_sample_dataset, get_dataloader
from pyhealth.metrics.survival import concordance_index as pyhealth_concordance_index
from pyhealth.models import GRAFT
from pyhealth.processors import TensorProcessor
from pyhealth.tasks import SurvivalTimeToEventGBSG
from pyhealth.trainer import Trainer


def _labels(duration: Any, event: Any) -> tuple[np.ndarray, np.ndarray]:
    """Validate aligned follow-up times and binary event indicators."""
    t, e = np.asarray(duration, dtype=float), np.asarray(event, dtype=float)
    if t.ndim != 1 or e.shape != t.shape or not t.size:
        raise ValueError("Labels must be nonempty matching 1-D arrays")
    if not np.isfinite(t).all() or (t <= 0).any() or not np.isin(e, [0, 1]).all():
        raise ValueError("Need positive finite durations and 0/1 events")
    return t, e


def integrated_brier_training_km(
    train_duration: np.ndarray,
    train_event: np.ndarray,
    duration: np.ndarray,
    event: np.ndarray,
    survival: np.ndarray,
    grid: np.ndarray,
    censoring_floor: float = 0.01,
) -> dict[str, Any]:
    """Evaluate GRAFT-style IPCW IBS with a training censoring distribution.

    See pyhealth.metrics.survival_curve.integrated_brier_score_td for the
    shared metric. This helper retains the released training-KM reference,
    censoring floor and retained-grid integration protocol.

    Args:
        train_duration: Training follow-up times [Ntrain].
        train_event: Training observed-event indicators [Ntrain].
        duration: Evaluation follow-up times [N].
        event: Evaluation observed-event indicators [N].
        survival: Probabilities [N,T] on grid.
        grid: Increasing positive evaluation times [T].
        censoring_floor: Ignore grid times with G(t) below this floor; observed
            cases contribute only when G(duration) is strictly above the floor,
            following the released GRAFT evaluator.

    Returns:
        IBS plus the retained grid and per-time Brier values. IBS is None if
        fewer than two supported times remain, rather than inventing a score.
    """
    from lifelines import KaplanMeierFitter

    train_t, train_e = _labels(train_duration, train_event)
    t, e = _labels(duration, event)
    grid, survival = np.asarray(grid, float), np.asarray(survival, float)
    if (
        grid.ndim != 1
        or grid.size < 2
        or not np.isfinite(grid).all()
        or (grid <= 0).any()
        or (np.diff(grid) <= 0).any()
    ):
        raise ValueError("grid must contain at least two increasing positive times")
    if (
        survival.shape != (len(t), len(grid))
        or not np.isfinite(survival).all()
        or ((survival < 0) | (survival > 1)).any()
        or (np.diff(survival, axis=1) > 1e-6).any()
    ):
        raise ValueError("survival must be finite, bounded, nonincreasing [N,T]")
    if not 0 < censoring_floor < 1:
        raise ValueError("censoring_floor must be in (0,1)")
    km = KaplanMeierFitter().fit(train_t, 1 - train_e)
    g_grid = km.survival_function_at_times(np.minimum(grid, train_t.max())).to_numpy()
    g_case = km.survival_function_at_times(t).to_numpy()
    keep = g_grid >= censoring_floor
    selected = grid[keep]
    s = survival[:, keep]
    case = (t[:, None] <= selected) & (e[:, None] == 1)
    case_weight = np.zeros(len(t))
    usable = g_case > censoring_floor
    case_weight[usable] = 1 / g_case[usable]
    control = t[:, None] > selected
    brier = (
        case * case_weight[:, None] * s**2 + control * (1 - s) ** 2 / g_grid[keep]
    ).mean(axis=0)
    ibs = None
    if len(selected) >= 2:
        ibs = float(np.trapezoid(brier, selected) / (selected[-1] - selected[0]))
    return {
        "ibs": ibs,
        "retained_grid": selected.tolist(),
        "brier_scores": brier.tolist(),
        "grid_points_requested": len(grid),
        "grid_points_retained": int(keep.sum()),
        "censoring_floor": censoring_floor,
    }


def synthetic_samples(n: int, seed: int) -> list[dict[str, Any]]:
    """Generate seven-feature records with independent censoring, offline."""
    if n < 40:
        raise ValueError("Use at least 40 synthetic samples")
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 7))
    event_time = rng.lognormal(1 + 0.6 * x[:, 0] - 0.3 * x[:, 1], 0.6)
    censor_time = rng.lognormal(1.5, 0.8, n)
    t, e = np.minimum(event_time, censor_time), event_time <= censor_time
    return [
        {
            "patient_id": f"synthetic_{i}",
            "features": row.tolist(),
            "duration": [float(t[i])],
            "event": [float(e[i])],
        }
        for i, row in enumerate(x)
    ]


def split_samples(
    samples: list[dict[str, Any]],
    protocol: str,
    seed: int,
    fold: int,
) -> tuple[tuple, dict[str, Any]]:
    """Split first, then reuse one training-fitted processor on every subset."""
    ids = [str(s["patient_id"]) for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Source IDs must be unique")
    matrix = np.asarray([s["features"] + s["duration"] + s["event"] for s in samples])
    indices = np.arange(len(samples))
    if protocol == "grouped":
        _, group = np.unique(matrix, axis=0, return_inverse=True)
        pool, test_group = train_test_split(
            np.unique(group), test_size=0.1, random_state=seed
        )
        train_group, valid_group = train_test_split(
            pool, test_size=1 / 9, random_state=seed
        )
        partitions = [
            indices[np.isin(group, g)] for g in (train_group, valid_group, test_group)
        ]
    elif protocol == "graft-cv":
        if fold not in (1, 2, 3):
            raise ValueError("fold must be 1, 2 or 3")
        pool, test = list(KFold(3, shuffle=True, random_state=seed).split(indices))[
            fold - 1
        ]
        train, valid = train_test_split(pool, test_size=0.15, random_state=seed)
        partitions = [np.sort(train), np.sort(valid), test]
    else:
        raise ValueError("Unknown split protocol")
    if any(len(part) < 2 for part in partitions):
        raise ValueError("Every partition requires at least two records")
    raw_parts = [[samples[i] for i in part] for part in partitions]
    feature_processor = TensorProcessor(normalization="zscore")
    feature_processor.fit(raw_parts[0], "features")
    datasets = tuple(
        create_sample_dataset(
            rows,
            {"features": "tensor"},
            {"duration": "tensor", "event": "tensor"},
            input_processors={"features": feature_processor},
            in_memory=True,
            task_name="survival",
            dataset_name="GBSG or synthetic demonstration",
        )
        for rows in raw_parts
    )
    names = ("train", "valid", "test")
    metadata = {
        "protocol": protocol,
        "seed": seed,
        "fold": fold if protocol == "graft-cv" else None,
        "counts": {name: len(ds) for name, ds in zip(names, datasets)},
        "split_source_ids": {
            name: [ids[i] for i in part] for name, part in zip(names, partitions)
        },
        "feature_order": [f"x{i}" for i in range(7)],
        "preprocessing": {
            "feature_mean": feature_processor.center,
            "feature_scale": feature_processor.scale,
            "fitted_on": "train only",
        },
    }
    return datasets, metadata


def load_samples(args: argparse.Namespace, output: Path) -> tuple[list, dict]:
    """Reuse the official GBSG dataset/task or generate offline demo records."""
    if args.gbsg_root is None:
        return synthetic_samples(args.synthetic_samples, args.seed), {
            "source": "synthetic",
            "time_unit": "arbitrary synthetic units",
        }
    root = args.gbsg_root.expanduser().resolve()
    dataset = GBSGDataset(str(root), cache_dir=output / "cache", num_workers=1)
    processed = dataset.set_task(SurvivalTimeToEventGBSG())
    samples = [
        {
            "patient_id": s["source_id"],
            "features": s["features"].tolist(),
            "duration": s["duration"].tolist(),
            "event": s["event"].tolist(),
        }
        for s in processed
    ]
    # Reconstruct pycox's source-group/row order for original KFold membership.
    samples.sort(
        key=lambda s: (
            s["patient_id"].split("_")[0] != "train",
            int(s["patient_id"].split("_")[1]),
        )
    )
    return samples, {
        "source": "GBSGDataset + SurvivalTimeToEventGBSG",
        "time_unit": "months",
        "source_csv_sha256": hashlib.sha256(
            (root / "gbsg.csv").read_bytes()
        ).hexdigest(),
    }


def evaluate_survival(model: GRAFT, train, test, grid_points: int) -> dict[str, Any]:
    """Calculate patient-level metrics once after training and calibration."""
    from lifelines.utils import concordance_index

    def arrays(ds):
        """Collect processed features and outcomes in the same record order."""
        rows = list(ds)
        return (
            torch.stack([r["features"] for r in rows]),
            np.array([r["duration"].item() for r in rows]),
            np.array([r["event"].item() for r in rows]),
        )

    _, train_t, train_e = arrays(train)
    x, t, e = arrays(test)
    if t.min() == t.max():
        raise ValueError("Evaluation requires a nonzero duration range")
    grid = np.linspace(t.min(), t.max(), grid_points)
    score = model.predict_score(x).cpu().numpy().ravel()
    survival = model.predict_survival(x, torch.tensor(grid)).cpu().numpy()
    try:
        cindex = concordance_index(t, score, e)
    except ZeroDivisionError:
        cindex = float("nan")
    pyhealth_cindex = pyhealth_concordance_index(t, e, -score)
    brier = integrated_brier_training_km(train_t, train_e, t, e, survival, grid)
    return {
        "harrell_c_index": float(cindex) if math.isfinite(cindex) else None,
        "pyhealth_harrell_c_index": (
            float(pyhealth_cindex) if math.isfinite(pyhealth_cindex) else None
        ),
        **brier,
        "c_index_protocol": "lifelines with raw score (larger means longer survival)",
        "pyhealth_c_index_protocol": "strict duration pairs with negative raw score",
        "ibs_censoring_reference": "training subset",
        "ibs_grid_policy": "evaluation duration min/max, equally spaced",
    }


def main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run one documented setting; save metrics, metadata and checkpoint."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--gbsg-root",
        type=Path,
        help="Prepared gbsg.csv directory; absent means synthetic",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--synthetic-samples", type=int, default=96)
    parser.add_argument(
        "--protocol", choices=["grouped", "graft-cv"], default="grouped"
    )
    parser.add_argument("--fold", type=int, choices=[1, 2, 3], default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--reg-weight", type=float, default=0.01)
    parser.add_argument("--linear-only", action="store_true")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--grid-points", type=int, default=50)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    if (
        args.epochs < 1
        or args.patience < 1
        or args.batch_size < 2
        or args.grid_points < 2
        or args.threads < 1
        or args.seed < 0
    ):
        parser.error("epochs/patience/threads >= 1; batch/grid >= 2; seed >= 0")
    if (
        not math.isfinite(args.lr)
        or args.lr <= 0
        or not math.isfinite(args.weight_decay)
        or args.weight_decay < 0
    ):
        parser.error("lr must be positive; weight decay nonnegative and finite")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    samples, source = load_samples(args, output)
    (train, valid, test), metadata = split_samples(
        samples, args.protocol, args.seed, args.fold
    )
    config = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }
    metadata.update(
        source=source,
        config=config,
        versions={
            name: version(name)
            for name in ("pyhealth", "torch", "torchsort", "lifelines", "numpy")
        },
        python=platform.python_version(),
    )
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
    batch_size = min(args.batch_size, len(train))
    while len(train) % batch_size == 1:
        batch_size -= 1
    if batch_size < 2:
        raise ValueError("Unable to form ranking batches with at least two records")
    model = GRAFT(
        train,
        hidden_dim=args.hidden_dim,
        reg_weight=args.reg_weight,
        use_residual=not args.linear_only,
        seed=args.seed,
    )
    start = time.perf_counter()
    model.prepare_training_data(train)
    preparation_seconds = time.perf_counter() - start
    fallback_records = sum(int(value[2]) for value in model._conditional_cache.values())
    trainer = Trainer(model, device="cpu", enable_logging=False)
    validation = get_dataloader(valid, batch_size=len(valid), shuffle=False)
    initial = trainer.evaluate(validation)["loss"]
    start = time.perf_counter()
    trainer.train(
        get_dataloader(train, batch_size=batch_size, shuffle=True),
        validation,
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        weight_decay=args.weight_decay,
        monitor="loss",
        monitor_criterion="min",
        patience=args.patience,
    )
    training_seconds = time.perf_counter() - start
    selected_loss = trainer.evaluate(validation)["loss"]
    model.fit_calibration(train)
    result = evaluate_survival(model, train, test, args.grid_points)
    result.update(
        initial_validation_loss=initial,
        selected_validation_loss=selected_loss,
        preparation_seconds=preparation_seconds,
        training_seconds=training_seconds,
        training_censored_fallback_records=fallback_records,
        effective_batch_size=batch_size,
        gate_values=model.get_feature_importance()["gate_values"].cpu().tolist(),
        active_feature_threshold=0.5,
        active_features=int(
            (model.get_feature_importance()["gate_values"] > 0.5).sum()
        ),
        cox_coefficient=float(model.cox_coefficient),
        interpretation="Synthetic execution demo"
        if args.gbsg_root is None
        else "One held-out GBSG experiment; see run.json for protocol",
    )
    trainer.save_ckpt(str(output / "graft.pt"))
    # Strict JSON: undefined survival metrics use null rather than NaN.
    (output / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "interpretation",
                    "harrell_c_index",
                    "ibs",
                    "selected_validation_loss",
                    "active_features",
                    "training_seconds",
                )
            },
            indent=2,
            allow_nan=False,
        )
    )
    print(f"Artifacts: {output}")
    return result


def ablation_main(argv: list[str] | None = None) -> dict[str, Any]:
    """Run all five fixed arms with shared seed, partitions and fit settings.

    Args:
        argv: Example CLI arguments, including --ablation and a fresh output
            directory. Other options are forwarded unchanged to each arm.

    Returns:
        All arm results and explicit feature-count/selection conventions.
    """
    parser = argparse.ArgumentParser(description="Five-arm GRAFT ablation")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    args, shared = parser.parse_known_args(argv)
    if any(flag.split("=")[0] in {"--reg-weight", "--linear-only"} for flag in shared):
        parser.error("The ablation fixes reg-weight and linear-only for each arm")
    root = args.output_dir.expanduser().resolve()
    root.mkdir(parents=True, exist_ok=False)
    arms = [
        ("full_penalty_0", 0.0, False),
        ("full_penalty_0.001", 0.001, False),
        ("full_penalty_0.01", 0.01, False),
        ("full_penalty_0.1", 0.1, False),
        ("linear_penalty_0.01", 0.01, True),
    ]
    results = {}
    baseline_metadata = None
    for name, weight, linear in arms:
        folder = root / name
        command = [*shared, "--output-dir", str(folder), "--reg-weight", str(weight)]
        if linear:
            command.append("--linear-only")
        results[name] = main(command)
        metadata = json.loads((folder / "run.json").read_text())
        if baseline_metadata is None:
            baseline_metadata = metadata
        for key in ("split_source_ids", "preprocessing", "source"):
            if metadata[key] != baseline_metadata[key]:
                raise RuntimeError(f"Ablation pairing mismatch: {key}")
    report = {
        "arms": results,
        "selection": "Report every fixed arm; choose settings using validation only",
        "feature_count": "Gate value > 0.5 is descriptive, not a hard-zero count",
        "architecture_initialization": (
            "Same numeric seed; linear-only consumes a different "
            "initialization RNG stream"
        ),
        "scope": "One seed/fold; repeat with matched seeds/folds for a multi-run study",
    }
    (root / "ablation.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print("Ablation results:", root / "ablation.json")
    return report


if __name__ == "__main__":
    if "--ablation" in sys.argv[1:]:
        ablation_main()
    else:
        main()
