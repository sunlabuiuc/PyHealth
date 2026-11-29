"""Compare Survival MDN weight modes on the authors' released SUPPORT split 1.

Run with --synthetic for an offline smoke test. See
survival_mdn_weight_ablation.md for commands and the evaluation conventions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from survival_mdn_data import Bundle, load_released_support, synthetic
from survival_mdn_metrics import paper_metrics

from pyhealth.datasets import get_dataloader
from pyhealth.models import SurvivalMDN
from pyhealth.trainer import Trainer

WEIGHT_MODES = ("uniform", "shared", "patient")
MODEL_SETTINGS = {"num_components": 5, "num_hidden_layers": 3}
TRAINING_SETTINGS = {
    "optimizer_params": {"lr": 0.001},
    "max_grad_norm": 100.0,
    "monitor": "loss",
    "monitor_criterion": "min",
    "load_best_model_at_last": True,
}
BATCH_SIZE = 256


def run_sweep(
    bundle: Bundle,
    modes: tuple[str, ...],
    widths: tuple[int, ...],
    seeds: tuple[int, ...],
    epochs: int,
    patience: int,
) -> pd.DataFrame:
    """Fit each configuration on matched batches and score the held-out split."""
    train, valid = bundle.train.dataset(), bundle.valid.dataset()
    # BatchNorm needs at least two examples in a training batch.
    valid_loader = get_dataloader(valid, batch_size=len(valid))
    rows = []
    for width in widths:
        for seed in seeds:
            for mode in modes:
                torch.manual_seed(seed)
                model = SurvivalMDN(
                    train, hidden_dim=width, weight_mode=mode, **MODEL_SETTINGS
                )
                trainer = Trainer(model, device="cpu", enable_logging=False)
                train_loader = get_dataloader(
                    train,
                    batch_size=BATCH_SIZE,
                    shuffle=True,
                    seed=seed,
                    drop_last=len(train) % BATCH_SIZE == 1,
                )
                start = time.perf_counter()
                trainer.train(
                    train_loader,
                    val_dataloader=valid_loader,
                    epochs=epochs,
                    patience=patience,
                    **TRAINING_SETTINGS,
                )
                seconds = time.perf_counter() - start
                scores = paper_metrics(model, bundle.test)
                if not np.isfinite(list(scores.values())).all():
                    raise ValueError(
                        f"Undefined test score for {mode}, width {width}, seed {seed}"
                    )
                rows.append(
                    {
                        "weight_mode": mode,
                        "hidden_size": width,
                        "seed": seed,
                        "n_params": sum(p.numel() for p in model.parameters()),
                        "train_seconds": seconds,
                        **scores,
                    }
                )
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    """Run the released or synthetic sweep and archive its aggregate tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data-dir", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--hidden-sizes", type=int, nargs="+", default=[32, 64])
    args = parser.parse_args(argv)
    if min(args.epochs, args.patience, *args.hidden_sizes) < 1:
        parser.error("epochs, patience and widths must be positive")
    if any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("seeds must be in [0, 2**32)")
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.hidden_sizes)) != len(
        args.hidden_sizes
    ):
        parser.error("seeds and widths must be unique")

    data = {"source": "synthetic", "generator_seed": 0, "samples": 480}
    if args.synthetic:
        bundle = synthetic(480, 0)
    else:
        bundle, hashes = load_released_support(args.data_dir)
        data = {
            "source": "released SUPPORT",
            "split": 1,
            "sha256": hashes,
            "duration_offset": 0.001,
        }
    try:
        args.output_dir.mkdir(parents=True)
    except FileExistsError:
        parser.error(f"{args.output_dir} already exists. Choose a fresh --output-dir.")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    logging.getLogger("pyhealth.trainer").setLevel(logging.WARNING)
    runs = run_sweep(
        bundle,
        WEIGHT_MODES,
        tuple(args.hidden_sizes),
        tuple(args.seeds),
        args.epochs,
        args.patience,
    )
    metric_names = [
        name for name in runs if name in ("c", "c2", "c4") or name.startswith("ib")
    ]
    summary = runs.groupby(["weight_mode", "hidden_size"])[
        [*metric_names, "n_params", "train_seconds"]
    ].agg(["mean", "std"])
    summary.columns = [f"{name}_{stat}" for name, stat in summary.columns]
    matched = runs.pivot(
        index=["hidden_size", "seed"], columns="weight_mode", values=metric_names
    )
    diffs = pd.concat(
        {
            f"patient - {other}": (
                matched.xs("patient", axis=1, level="weight_mode")
                - matched.xs(other, axis=1, level="weight_mode")
            )
            .groupby(level="hidden_size")
            .agg(["mean", "std"])
            for other in ("shared", "uniform")
        },
        names=["comparison"],
    )
    diffs.columns = [f"{name}_{stat}" for name, stat in diffs.columns]
    files = {"runs.csv": runs, "summary.csv": summary, "matched_differences.csv": diffs}
    for name, table in files.items():
        table.to_csv(args.output_dir / name, index=name != "runs.csv")
    try:
        root = Path(__file__).resolve().parents[1]
        revision = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "-C", str(root), "status", "--porcelain"],
                stderr=subprocess.DEVNULL,
            )
        )
    except (OSError, subprocess.CalledProcessError):
        revision = dirty = None
    marker = {
        "arguments": {
            key: value
            for key, value in vars(args).items()
            if key not in ("data_dir", "output_dir")
        },
        "data": data,
        "model": {
            **MODEL_SETTINGS,
            "modes": WEIGHT_MODES,
            "time_transform": "softplus",
            "reference_initialization": True,
        },
        "training": {
            **TRAINING_SETTINGS,
            "batch_size": BATCH_SIZE,
            "optimizer": "Adam",
            "device": "cpu",
            "drop_singleton_batch": True,
        },
        "evaluation": {"cutoffs": [1e-8, 0.2, 0.4], "integration_steps": 1000},
        "environment": {
            "git_revision": revision,
            "git_dirty": dirty,
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "threads": 1,
            "deterministic_algorithms": True,
        },
        "sha256": {
            name: hashlib.sha256((args.output_dir / name).read_bytes()).hexdigest()
            for name in files
        },
    }
    temporary = args.output_dir / "run_complete.json.tmp"
    temporary.write_text(json.dumps(marker, indent=2, default=str) + "\n")
    temporary.replace(args.output_dir / "run_complete.json")
    print(diffs[["ibs_mean", "ibs_std", "c_mean", "ibll_mean"]].to_string())


if __name__ == "__main__":
    main()
