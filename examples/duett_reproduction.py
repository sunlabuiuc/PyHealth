"""Run the reduced-budget DuETT A/B/C training matrix on prepared real data.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

    python examples/duett_reproduction.py --device cuda

Prepare real32 and real16 with the preprocessing example first, sharing split
IDs. Defaults implement the agreed 2,000-record, 20 SSL / 10 fine-tuning budget,
batch size 32, training seed 2020 and top-five checkpoint averaging. This is a
reduced-budget reproduction, not the authors' full training schedule. Append
--resume to recover complete epochs with matching data/code/configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from duett_training import _json


def _validate_inputs(real32: Path, real16: Path) -> dict:
    """Require identical cohort/partitions/labels and ordered feature schemas."""
    metadata = {}
    for bins, folder in ((32, real32), (16, real16)):
        schema = json.loads((folder / "preprocessing.json").read_text())
        cohort = json.loads((folder / "cohort.json").read_text())
        if (
            schema["n_bins"] != bins
            or cohort["synthetic"]
            or cohort["missingness_rate"] != 0.0
        ):
            raise ValueError(f"Expected real {bins}-bin data in {folder}")
        split_ids = json.loads((folder / "splits.json").read_text())
        parts = {}
        seen = set()
        for part in ("train", "val", "test"):
            with np.load(folder / f"{part}.npz", allow_pickle=False) as archive:
                ids = archive["patient_ids"].tolist()
                labels = archive["mortality"].tolist()
                if sorted(ids) != sorted(split_ids[part]):
                    raise ValueError(f"Export and split IDs differ: {folder}/{part}")
                if len(set(ids)) != len(ids) or seen.intersection(ids):
                    raise ValueError("Patients must be unique across partitions")
                seen.update(ids)
                parts[part] = {"ids": ids, "labels": labels}
        if len(parts["train"]["ids"]) != 2000:
            raise ValueError("The agreed reproduction requires 2,000 training records")
        if sorted(parts["train"]["ids"]) != schema["training_patient_ids"]:
            raise ValueError("Training records differ from fitted preprocessing")
        metadata[bins] = {
            "schema": schema,
            "cohort": cohort,
            "parts": parts,
            "splits": split_ids,
        }
    if metadata[16]["parts"] != metadata[32]["parts"]:
        raise ValueError("16/32-bin exports must have the same ordered IDs and labels")
    for field in (
        "variables",
        "static_features",
        "schema_version",
        "observation_hours",
    ):
        if metadata[16]["schema"][field] != metadata[32]["schema"][field]:
            raise ValueError(f"16/32-bin preprocessing schemas differ in {field}")
    if metadata[16]["splits"] != metadata[32]["splits"]:
        raise ValueError("16/32-bin split manifests differ")
    # Timing, shapes and split-reuse bookkeeping legitimately differ. Compare
    # the source cohort and immutable raw archives rather than derived caches.
    for field in (
        "dataset_version",
        "source_validation",
        "eligible_records",
        "excluded_records",
    ):
        if metadata[16]["cohort"][field] != metadata[32]["cohort"][field]:
            raise ValueError(f"16/32-bin source cohorts differ in {field}")
    raw_names = [f"Outcomes-{s}.txt" for s in "abc"] + [
        f"set-{s}.tar.gz" for s in "abc"
    ]
    for name in raw_names:
        if (
            metadata[16]["cohort"]["source_sha256"][name]
            != metadata[32]["cohort"]["source_sha256"][name]
        ):
            raise ValueError(f"16/32-bin raw sources differ: {name}")
    seed = metadata[32]["cohort"]["split_seed"]
    if seed is None or metadata[16]["cohort"]["split_seed"] not in (None, seed):
        raise ValueError("The shared split seed must be recorded in the 32-bin cohort")
    for item in metadata.values():
        item["split_seed"] = seed
    return metadata


def _result_row(run_id: str, result: dict, metadata: dict) -> dict:
    """Produce the results schema required by the experiment plan."""
    return {
        "run_id": run_id,
        "model": "DuETT",
        "bins": result["bins"],
        "count_mode": result["count_mode"],
        "dataset_version": metadata["cohort"]["dataset_version"],
        "schema_version": metadata["schema"]["schema_version"],
        "split_seed": metadata["split_seed"],
        "training_seed": result["seed"],
        "corruption_seed": None,
        "missingness_rate": 0.0,
        "train_count": result["training_records"],
        "val_count": result["validation_records"],
        "test_count": result["test_records"],
        "ssl_epochs": result["ssl_epochs"],
        "finetune_epochs": result["finetune_epochs"],
        "metric_estimator": result["metric_estimator"],
        "pr_auc": result["test"]["pr_auc"],
        "roc_auc": result["test"]["roc_auc"],
        "training_seconds": result["training_seconds"],
        "validation_seconds": result["validation_seconds"],
        "workflow_seconds": result["workflow_seconds"],
        "peak_gpu_memory_mb": result["peak_gpu_memory_mb"],
        "checkpoint": result["finetune_checkpoint"],
        "source_commit": result["source_commit"],
        "notes": result["notes"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real32", type=Path, default=Path(".artifacts/duett/real32"))
    parser.add_argument("--real16", type=Path, default=Path(".artifacts/duett/real16"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".artifacts/duett/reproduction")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--include-none",
        action="store_true",
        help="Also train D: 32 bins with no explicit observation indicator",
    )
    args = parser.parse_args()
    metadata = _validate_inputs(args.real32, args.real16)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    workflow = Path(__file__).with_name("physionet2012_mortality_duett.py")
    matrix = (("A", 32, "counts"), ("B", 16, "counts"), ("C", 32, "presence"))
    if args.include_none:
        matrix += (("D", 32, "none"),)
    commands = []
    for run_id, bins, count_mode in matrix:
        folder = args.real32 if bins == 32 else args.real16
        output = args.output_dir / run_id
        command = [
            sys.executable,
            str(workflow),
            "--preprocessed-dir",
            str(folder),
            "--output-dir",
            str(output),
            "--device",
            args.device,
            "--count-mode",
            count_mode,
            "--ssl-epochs",
            "20",
            "--finetune-epochs",
            "10",
            "--batch-size",
            "32",
            "--seed",
            "2020",
            "--top-k",
            "5",
        ]
        if args.resume:
            command.append("--resume")
        commands.append({"run_id": run_id, "bins": bins, "command": command})
        if not args.resume and (output / "ssl_last.pt").exists():
            raise ValueError(
                f"{output} contains checkpoints; use --resume or a new folder"
            )
    _json(
        args.output_dir / "recipe.json", {"runs": commands, "warmup": "auto_10_percent"}
    )
    _json(
        args.output_dir / "environment.json",
        {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: version(name)
                for name in ("torch", "numpy", "scikit-learn", "pyhealth")
            },
        },
    )
    rows = []
    for specification in commands:
        run_id, bins = specification["run_id"], specification["bins"]
        output = args.output_dir / run_id
        output.mkdir(exist_ok=True)
        folder = args.real32 if bins == 32 else args.real16
        for name in ("preprocessing.json", "splits.json", "cohort.json"):
            shutil.copyfile(folder / name, output / name)
        print(
            f"Starting {run_id}: {bins} bins; log {output / 'training.log'}", flush=True
        )
        with (output / "training.log").open("a", encoding="utf-8") as log:
            subprocess.run(
                specification["command"],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        result = json.loads((output / "results.json").read_text())
        rows.append(_result_row(run_id, result, metadata[bins]))
        _json(args.output_dir / "metrics.json", rows)
        with (args.output_dir / "metrics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(json.dumps(rows[-1]), flush=True)


if __name__ == "__main__":
    main()
