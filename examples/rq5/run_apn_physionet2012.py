# Author: Haixiang Tang (@hansontang)
# Description: Reproduces APN vs. GRU irregular forecasting on PhysioNet 2012
#     for RQ5 (BTY-108).
"""Reproduces APN vs. GRU forecasting on PhysioNet 2012 for RQ5 (BTY-108).

Downloads (when ``--download`` is passed) the open-access PhysioNet 2012 ICU
dataset (12,000 stays, ~20 MB), builds :class:`~pyhealth.tasks.PhysioNet2012Forecasting`
with the deterministic 81/9/10 benchmark split, trains
:class:`~pyhealth.models.APN` and :class:`~pyhealth.models.GRUForecaster`
(plus :class:`~pyhealth.models.LinearForecaster` and
:class:`~pyhealth.models.LastValueForecaster`) across the same seeds, and
writes an aggregate-only ``result.json`` compatible with
``examples/rq5_report.py``.

Usage:
    python examples/rq5/run_apn_physionet2012.py \\
        --root data/physionet2012 --download \\
        --output examples/rq5/physionet2012/forecasting/apn/result.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import subprocess
from pathlib import Path
from typing import Any

_DEFAULT_SEEDS = (0, 1, 2, 3, 4)


def _git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _train_patient_ids_by_benchmark_split(
    dataset: Any,
    test_size: float = 0.1,
    val_size: float = 0.1,
) -> list[str]:
    """Determines the training RecordIDs matching physionet2012_benchmark_split."""
    from pyhealth.tasks import PhysioNet2012Forecasting

    raw_samples = dataset.set_task(PhysioNet2012Forecasting(mean=None, std=None))
    ids = sorted(raw_samples.patient_to_index, key=int)
    n_test = math.ceil(test_size * len(ids))
    rest = ids[: len(ids) - n_test]
    n_val = math.ceil(val_size * len(rest))
    return rest[: len(rest) - n_val]


def _run_once(
    dataset: Any,
    *,
    standardization: str,
    args: argparse.Namespace,
    commit: str,
    output_path: Path | None = None,
) -> dict[str, Any]:
    from pyhealth.benchmarks.apn_forecasting import (
        run_apn_physionet2012_benchmark,
    )
    from pyhealth.tasks import (
        PhysioNet2012Forecasting,
        physionet2012_benchmark_split,
        physionet2012_statistics,
    )

    if standardization == "train_only":
        train_ids = _train_patient_ids_by_benchmark_split(dataset)
        mean, std = physionet2012_statistics(dataset, patient_ids=train_ids)
    else:
        mean, std = physionet2012_statistics(dataset)

    samples = dataset.set_task(
        PhysioNet2012Forecasting(mean=mean, std=std),
        num_workers=args.num_workers,
    )
    train, val, test = physionet2012_benchmark_split(samples)
    controls = {
        "dataset": {
            "name": "PhysioNet2012Dataset",
            "params": {"sets": ["a", "b", "c"]},
        },
        "task": {
            "name": "PhysioNet2012Forecasting",
            "params": {
                "observation_hours": 36,
                "prediction_steps": 3,
                "outlier_sd": 5.0,
                "total_hours": 48.0,
                "standardization": standardization,
            },
        },
        "split": {
            "strategy": "physionet2012_benchmark_split",
            "ratios": {"train": 0.81, "validation": 0.09, "test": 0.10},
            "ordering": "RecordID ascending",
        },
        "seeds": list(args.seeds),
    }
    return run_apn_physionet2012_benchmark(
        train,
        val,
        test,
        seeds=args.seeds,
        device=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        batch_size=args.batch_size,
        gru_lrs=args.gru_lrs,
        bootstrap_draws=args.bootstrap_draws,
        bootstrap_seed=args.bootstrap_seed,
        commit=commit,
        controls=controls,
        output_path=output_path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Directory holding (or to download) PhysioNet 2012 sets a/b/c.",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download open-access PhysioNet 2012 files if missing.",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Optional PyHealth cache directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "examples/rq5/physionet2012/forecasting/apn/result.json"
        ),
        help="Path to write aggregate RQ5 result.json.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(_DEFAULT_SEEDS),
        help="Integer seeds for APN and GRU.",
    )
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--gru-lrs",
        type=float,
        nargs="+",
        default=[3e-4, 1e-3, 3e-3],
    )
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--standardization",
        choices=["paper", "train_only", "both"],
        default="both",
        help=(
            "paper: all-record z-score matching Liu et al. (AAAI 2026); "
            "train_only: train-split z-score only; both: run paper as primary "
            "and attach train_only under sensitivity_checks."
        ),
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    from pyhealth.datasets import PhysioNet2012Dataset

    dataset = PhysioNet2012Dataset(
        root=str(args.root),
        download=args.download,
        cache_dir=str(args.cache_dir) if args.cache_dir else None,
        num_workers=args.num_workers,
    )
    commit = _git_commit()

    if args.standardization == "both":
        report = _run_once(
            dataset,
            standardization="paper",
            args=args,
            commit=commit,
            output_path=None,
        )
        train_only = _run_once(
            dataset,
            standardization="train_only",
            args=args,
            commit=commit,
            output_path=None,
        )
        report["sensitivity_checks"] = {
            "train_only_standardization": {
                "samples": train_only["samples"],
                "n_observed_test_targets": train_only["n_observed_test_targets"],
                "summary": train_only["summary"],
                "bootstrap_95": train_only["bootstrap_95"],
                "extra_baselines": train_only.get("extra_baselines", {}),
            }
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    else:
        report = _run_once(
            dataset,
            standardization=args.standardization,
            args=args,
            commit=commit,
            output_path=args.output,
        )

    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote aggregate RQ5 report to {args.output}")


if __name__ == "__main__":
    main()
