# Contributor: KrysT4L75
"""Run a synthetic RQ7 integration check with the PyHealth model benchmark.

From an editable install: python examples/rq7_windows.py --output /tmp/rq7
No patient files are needed. Only the benchmark's aggregate JSON leaves the
temporary directory. Synthetic scores must not be used as clinical results.
"""

import argparse
import shutil
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl
import yaml

TASKS = {
    "dka": "WindowedDKAPredictionMIMIC4",
    "arrest": "InHospitalCardiacArrestMIMIC4",
    "intubation": "UnplannedIntubationMIMIC4",
}


def synthetic_dataset(root: Path) -> dict:
    """Write small timestamped event tables for all three tasks."""
    rng = np.random.default_rng(42)
    start = datetime(2000, 1, 1)
    hour = timedelta(hours=1)
    rows = {}

    def add(table, when, *, admission=None, **attrs):
        rows.setdefault(table, []).append(
            {
                "subject_id": str(i),
                "timestamp": when,
                "hadm_id": str(i if admission is None else admission),
                **attrs,
            }
        )

    for i in range(100):
        later = start + (10 if i % 2 else 150) * 24 * hour
        add("admissions", start, dischtime=start + 48 * hour)
        add("admissions", later, admission=i + 100, dischtime=later + 24 * hour)
        add(
            "diagnoses_icd",
            later + 24 * hour,
            admission=i + 100,
            icd_code="E1110" if i % 2 else "I10",
            icd_version=10,
        )
        add("icustays", start, stay_id=i, outtime=start + 22 * hour)
        for h in (1, 3, 5):
            when = start + h * hour
            add(
                "labevents",
                when,
                itemid=50931,
                storetime=when,
                valuenum=rng.normal(110, 20),
            )
            add(
                "chartevents",
                when,
                stay_id=i,
                itemid=220045,
                storetime=when,
                valuenum=rng.normal(80, 10),
            )
        add(
            "radiology",
            start + hour,
            storetime=start + 2 * hour,
            text="edema" if rng.random() < 0.35 else "clear",
        )
        if (i // 2) % 2:
            add(
                "procedureevents",
                start + 10 * hour,
                stay_id=i,
                itemid=225466,
                statusdescription="FinishedRunning",
                intent=None,
            )
        if (i // 4) % 2:
            add(
                "procedureevents",
                start + 11 * hour,
                stay_id=i,
                itemid=224385,
                statusdescription="FinishedRunning",
                intent="unplanned",
            )

    tables = {}
    for name, records in rows.items():
        frame = pl.DataFrame(records)
        frame.write_csv(root / f"{name}.csv", datetime_format="%Y-%m-%d %H:%M:%S")
        tables[name] = {
            "file_path": f"{name}.csv",
            "patient_id": "subject_id",
            "timestamp": "timestamp",
            "attributes": frame.columns[2:],
        }
    config = root / "synthetic.yaml"
    config.write_text(yaml.safe_dump({"version": "2.2", "tables": tables}))
    return {
        "target": "pyhealth.datasets.base_dataset.BaseDataset",
        "root": str(root),
        "tables": list(tables),
        "config_path": str(config),
    }


def _fit(paths: dict, tasks: list) -> None:
    """Keep all memory-mapped dataset readers inside one training process."""
    import torch

    from pyhealth.benchmarks.model import ModelBenchmark

    torch.set_num_threads(1)
    results = ModelBenchmark({"paths": paths}, tasks).run()
    if len(results) != len(tasks) or any(
        result.status != "success" for result in results.values()
    ):
        raise RuntimeError("An RQ7 synthetic benchmark failed. See the log.")


def run(output: Path, root: Path) -> None:
    """Fit one small GRU for each task, with three patient-level splits."""
    version = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    output.mkdir(exist_ok=True, parents=True)
    root.mkdir(exist_ok=True, parents=True)
    dataset = synthetic_dataset(root)
    tasks = [
        {
            "task": {
                "id": name,
                "target": f"pyhealth.tasks.{target}",
                "dataset": dataset,
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.6, 0.2, 0.2], "seeds": [42, 1337, 2024]},
            },
            "models": [
                {
                    "id": "rnn_v2",
                    "target": "pyhealth.models.RNN_V2",
                    "params": {
                        "embedding_dim": {"dynamic": [{"values": 8}]},
                        "hidden_dim": 8,
                        "mask": "concat",
                    },
                    "version": version,
                }
            ],
            "training": {
                "batch_size": 16,
                "epochs": 1,
                "metrics": ["roc_auc", "pr_auc", "brier"],
                "optimizer": {"params": {"lr": 0.001}},
            },
        }
        for name, target in TASKS.items()
    ]
    paths = {"cache_dir": str(root / "cache"), "output_dir": str(root / "runs")}
    _fit(paths, tasks)
    for task in TASKS:
        rel = Path(task) / "rnn_v2" / "result.json"
        dest = output / "synthetic" / rel
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(root / "runs" / rel, dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--work-dir", type=Path, help="Keep synthetic training files here"
    )
    args = parser.parse_args()
    if args.work_dir:
        run(args.output, args.work_dir.resolve())
    else:
        # Close all memory-mapped readers before removing the training cache
        # on Windows. PyHealth requires set_task to run in a main process.
        args.output.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=args.output.resolve()) as temp:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--output",
                    str(args.output),
                    "--work-dir",
                    temp,
                ],
                check=True,
            )
