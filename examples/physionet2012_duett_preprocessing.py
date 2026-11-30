"""Prepare reproducible DuETT mortality inputs without training a model.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

Run from the PyHealth checkout after an editable installation::

    python examples/physionet2012_duett_preprocessing.py --synthetic \
        --output-dir .artifacts/duett/synthetic
    python examples/physionet2012_duett_preprocessing.py \
        --root ../data/physionet2012 --download --output-dir .artifacts/duett/32
    python examples/physionet2012_duett_preprocessing.py \
        --root ../data/physionet2012 --bins 16 \
        --splits .artifacts/duett/32/splits.json --output-dir .artifacts/duett/16

The output contains normalized arrays, raw counts, fixed split IDs (including
unused training patients), fitted preprocessing, and a cohort/source audit.
All variants share --cache-dir (default .artifacts/duett/cache), independently
of --output-dir, to reuse the raw dataset's event cache.
For a corrupted test set, pass --splits and --preprocessing from a clean run;
only the test partition is exported and no statistics are refitted. See the
PhysioNet2012DuETTMortality API documentation for preprocessing decisions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

import pyhealth
from pyhealth.data import Patient
from pyhealth.datasets import PhysioNet2012Dataset
from pyhealth.tasks import (
    DuETTPreprocessor,
    PhysioNet2012DuETTMortality,
    duett_patient_split,
)


def _synthetic_root(root: Path) -> None:
    """Write 40 small artificial raw records with both classes."""
    folder = root / "set-a"
    folder.mkdir(parents=True)
    labels = ["RecordID,In-hospital_death"]
    rng = np.random.default_rng(42)
    for i in range(40):
        pid, label = 100001 + i, i % 2
        rows = [
            "Time,Parameter,Value",
            f"00:00,RecordID,{pid}",
            f"00:00,Age,{40 + i}",
            f"00:00,Gender,{i % 2}",
            "00:00,Height,-1",
            f"00:00,ICUType,{1 + i % 4}",
            f"00:00,Weight,{60 + i}",
        ]
        for minutes in (5, 10, 90, 180, 720, 1440, 2880):
            stamp = f"{minutes // 60:02}:{minutes % 60:02}"
            rows.extend(
                [
                    f"{stamp},HR,{70 + 10 * label + rng.normal():.4f}",
                    f"{stamp},MechVent,{label}",
                ]
            )
        (folder / f"{pid}.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")
        labels.append(f"{pid},{label}")
    (root / "Outcomes-a.txt").write_text("\n".join(labels) + "\n", encoding="utf-8")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _check_splits(splits: dict, eligible_ids: set[str]) -> None:
    if set(splits) != {"train", "val", "test", "unused_train"}:
        raise ValueError(
            "Split manifest must contain train, val, test and unused_train"
        )
    flat = []
    for key, part in splits.items():
        if not isinstance(part, list) or not all(isinstance(pid, str) for pid in part):
            raise ValueError(f"Split {key} must be a list of string patient IDs")
        if key != "unused_train" and not part:
            raise ValueError(f"Split {key} is empty")
        flat.extend(part)
    if len(flat) != len(set(flat)) or set(flat) != eligible_ids:
        raise ValueError(
            "Splits must be disjoint and cover the complete clean eligible cohort"
        )


def _run(args: argparse.Namespace, root: Path, synthetic: bool) -> dict:
    started = time.perf_counter()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    # Validate before loading even when generated CSVs are already cached.
    dataset = PhysioNet2012Dataset(
        str(root.resolve()),
        sets=("a",) if synthetic else tuple(args.sets),
        download=args.download and not synthetic,
        validate=True,
        cache_dir=args.cache_dir,
        num_workers=1,
    )
    task = PhysioNet2012DuETTMortality(n_bins=args.bins)
    # Materialize once rather than scanning the event table for each patient.
    # Patient preserves source-row ordering for equal timestamps.
    frame = dataset.global_event_df.collect(engine="streaming")
    raw, excluded = {}, []
    corrupted = {}
    corruption_task = PhysioNet2012DuETTMortality(
        n_bins=args.bins,
        missingness_rate=args.missingness_rate,
        corruption_seed=args.corruption_seed,
        keep_empty=True,
    )
    for patient_frame in frame.partition_by("patient_id", maintain_order=True):
        pid = str(patient_frame["patient_id"][0])
        patient = Patient(pid, patient_frame)
        samples = task(patient)
        if not samples:
            excluded.append(
                {"patient_id": pid, "reason": "no_valid_dynamic_observations"}
            )
            continue
        raw[pid] = samples[0]
        if args.missingness_rate:
            corrupted[pid] = corruption_task(patient)[0]
    splits = (
        _read_json(args.splits)
        if args.splits
        else duett_patient_split(
            raw.values(),
            seed=args.split_seed,
            train_limit=args.train_limit,
        )
    )
    _check_splits(splits, set(raw))
    if args.preprocessing:
        prep = DuETTPreprocessor.from_dict(_read_json(args.preprocessing))
        if prep.to_dict()["training_patient_ids"] != sorted(splits["train"]):
            raise ValueError(
                "Preprocessing training patients do not match the split manifest"
            )
        if (
            prep.n_bins != args.bins
            or prep.observation_hours != 48
            or prep.variables != task.variables
        ):
            raise ValueError(
                "Saved preprocessing does not match this bin/window configuration"
            )
    else:
        prep = DuETTPreprocessor(n_bins=args.bins, clip=args.clip).fit(
            raw[pid] for pid in splits["train"]
        )
    summary = {}
    parts = ("test",) if args.missingness_rate else ("train", "val", "test")
    for name in parts:
        ids = splits[name]
        selected = corrupted if args.missingness_rate else raw
        samples = [prep.transform(selected[pid]) for pid in ids]
        arrays = {
            key: np.stack([sample[key] for sample in samples])
            for key in ("values", "counts", "static", "bin_times")
        }
        if not all(np.isfinite(array).all() for array in arrays.values()):
            raise ValueError(f"Nonfinite normalized arrays in {name}")
        arrays["patient_ids"] = np.asarray(ids, dtype=str)
        arrays["mortality"] = np.array(
            [s["mortality"] for s in samples], dtype=np.int64
        )
        np.savez_compressed(output / f"{name}.npz", **arrays)
        summary[name] = {
            "records": len(ids),
            "positive_labels": int(arrays["mortality"].sum()),
            "observations": int(arrays["counts"].sum()),
            "values_shape": list(arrays["values"].shape),
        }
    source_paths = sorted(root.glob("Outcomes-*.txt")) + sorted(
        root.glob("set-*.tar.gz")
    )
    source_paths += sorted(root.glob("physionet2012-pyhealth-*.csv"))
    metadata = {
        "synthetic": synthetic,
        "dataset_version": "1.0.0",
        "source_validation": dataset.validation_report,
        "cache_dir": str(dataset.cache_dir.resolve()),
        "eligible_records": len(raw),
        "excluded_records": sorted(excluded, key=lambda r: r["patient_id"]),
        "splits_reused": str(args.splits) if args.splits else None,
        "split_seed": None if args.splits else args.split_seed,
        "train_limit": None if args.splits else args.train_limit,
        "preprocessing_reused": str(args.preprocessing) if args.preprocessing else None,
        "missingness_rate": args.missingness_rate,
        "corruption_seed": args.corruption_seed,
        "partitions": summary,
        "unused_training_records": len(splits["unused_train"]),
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pyhealth": getattr(pyhealth, "__version__", "unknown"),
        "elapsed_seconds": time.perf_counter() - started,
        "deviations": [
            "Fixed 48-hour bins instead of per-record final-time scaling",
            "Training-only statistics over observed last-value bins; ddof=0",
            "Clip normalized dynamic and static features; missing entries zero-filled",
            (
                "Paper: three median absolute deviations for outliers; released "
                f"physionet.py: no clipping; this run: normalized bound {prep.clip}"
            ),
            "Explicit stratified 70/15/15 split, not recovered torchtime membership",
            (
                "Counts include duplicate raw rows at the same variable/timestamp; "
                "the reference counts each variable at most once per timestamp"
            ),
        ],
    }
    _write_json(output / "splits.json", splits)
    _write_json(output / "preprocessing.json", prep.to_dict())
    _write_json(output / "cohort.json", metadata)
    print(
        json.dumps(
            {
                "output_dir": str(output),
                "eligible_records": len(raw),
                "excluded_records": len(excluded),
                "partitions": summary,
                "elapsed_seconds": metadata["elapsed_seconds"],
            },
            indent=2,
        ),
        flush=True,
    )
    return metadata


def main() -> None:
    """Parse preprocessing options and export source-to-array artifacts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/physionet2012"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".artifacts/duett/preprocessing")
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".artifacts/duett/cache"),
        help="Shared PyHealth event cache for all preprocessing variants",
    )
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--sets", nargs="+", choices=list("abc"), default=list("abc"))
    parser.add_argument("--bins", type=int, choices=(16, 32), default=32)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Optional training-patient cap; default uses all training patients",
    )
    parser.add_argument("--clip", type=float, default=5.0)
    parser.add_argument("--splits", type=Path)
    parser.add_argument("--preprocessing", type=Path)
    parser.add_argument("--missingness-rate", type=float, default=0.0)
    parser.add_argument("--corruption-seed", type=int, default=0)
    args = parser.parse_args()
    if args.missingness_rate and not (args.splits and args.preprocessing):
        parser.error("Corrupted evaluation requires clean --splits and --preprocessing")
    if args.synthetic:
        with tempfile.TemporaryDirectory() as folder:
            _synthetic_root(Path(folder))
            _run(args, Path(folder), synthetic=True)
    else:
        _run(args, args.root, synthetic=False)


if __name__ == "__main__":
    main()
