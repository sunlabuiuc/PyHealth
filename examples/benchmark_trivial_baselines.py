"""End-to-end RQ4 trivial-baseline suite demonstration (BTY-97).

Runs :class:`~pyhealth.benchmarks.SequenceLengthBaseline`,
:class:`~pyhealth.benchmarks.CountBaseline`,
:class:`~pyhealth.benchmarks.TimeSinceAdmissionBaseline`, and
:class:`~pyhealth.benchmarks.DemographicsBaseline` inside
:class:`~pyhealth.benchmarks.ModelBenchmark` on either a fast offline synthetic
cohort (default, no downloads required) or a leaderboard task YAML.

Usage:
    # Offline synthetic demo (all four trivial baselines, 2 seeds):
    python examples/benchmark_trivial_baselines.py

    # Run a leaderboard task YAML with trivial baselines:
    python examples/benchmark_trivial_baselines.py \
        --task-yaml path/to/task.yaml \
        --env leaderboard/model/env.yaml
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, ClassVar

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class SyntheticTrivialTask:
    """Synthetic ICU cohort with length, count, time, and demographic signals."""

    task_name: str = "synthetic_trivial_bty97"
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "series",
                        "values": [2],
                        "impute": [{"method": "zero"}],
                        "missing_indicator": True,
                    }
                ]
            },
        ),
        "static": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "single",
                        "values": [2],
                        "impute": [{"method": "zero"}],
                        "missing_indicator": True,
                    }
                ]
            },
        ),
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self, n_patients: int = 40) -> list[dict[str, Any]]:
        from pyhealth.processors import Records

        samples: list[dict[str, Any]] = []
        for idx in range(n_patients):
            n_hours = 2 + (idx % 6)
            age = float(40 + 4 * (idx % 10))
            sex = float(idx % 2)
            dyn_vals = [
                [float(h), float("nan") if h % 2 == 1 else float(idx % 5)]
                for h in range(n_hours)
            ]
            dyn_times = [float(h) for h in range(n_hours)]
            label = 1 if (n_hours <= 3 or age >= 68.0) else 0
            samples.append(
                {
                    "patient_id": f"PT_{idx:03d}",
                    "dynamic": Records(values=dyn_vals, time=dyn_times),
                    "static": Records(values=[[age, sex]]),
                    "label": label,
                }
            )
        return samples


class SyntheticTrivialDataset:
    """Lightweight offline dataset wrapper for the synthetic demo."""

    def __init__(
        self, root: str | None = None, dev: bool = False, cache_dir: str | None = None
    ) -> None:
        self.root = root
        self.dev = dev
        self.cache_dir = cache_dir

    def set_task(self, task: Any, split: Any) -> tuple[Any, Any, Any]:
        from pyhealth.datasets import create_sample_dataset

        samples = task.build_samples()
        patient_to_index: dict[str, list[int]] = {}
        for idx, sample in enumerate(samples):
            patient_to_index.setdefault(sample["patient_id"], []).append(idx)
        parts_idx = split.split_indices(patient_to_index)
        train_ds = create_sample_dataset(
            [samples[int(i)] for i in parts_idx[0]],
            task.input_schema,
            task.output_schema,
            dataset_name="SyntheticTrivialEHR",
            task_name=task.task_name,
            in_memory=False,
        )
        other_parts = [
            create_sample_dataset(
                [samples[int(i)] for i in idx_arr],
                task.input_schema,
                task.output_schema,
                dataset_name="SyntheticTrivialEHR",
                task_name=task.task_name,
                input_processors=train_ds.input_processors,
                output_processors=train_ds.output_processors,
                in_memory=False,
            )
            for idx_arr in parts_idx[1:]
        ]
        return (train_ds, *other_parts)


def _run_synthetic() -> int:
    from pyhealth.benchmarks import ModelBenchmark

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        task_cfg = {
            "task": {
                "id": "synthetic_trivial_outcome",
                "target": "examples.benchmark_trivial_baselines.SyntheticTrivialTask",
                "params": {},
                "dataset": {
                    "target": (
                        "examples.benchmark_trivial_baselines.SyntheticTrivialDataset"
                    ),
                },
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.6, 0.2, 0.2], "seeds": [42, 1337]},
            },
            "training": {
                "batch_size": 16,
                "epochs": 8,
                "metrics": ["roc_auc", "pr_auc"],
                "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 0.05}},
                "trainer": {"load_best_model_at_last": False},
            },
            "models": [
                {
                    "id": "sequence_length",
                    "version": "demo-v1",
                    "target": "pyhealth.benchmarks.SequenceLengthBaseline",
                    "params": {},
                },
                {
                    "id": "observed_count",
                    "version": "demo-v1",
                    "target": "pyhealth.benchmarks.CountBaseline",
                    "params": {"count_mode": "codes"},
                },
                {
                    "id": "time_since_admission",
                    "version": "demo-v1",
                    "target": "pyhealth.benchmarks.TimeSinceAdmissionBaseline",
                    "params": {},
                },
                {
                    "id": "demographics",
                    "version": "demo-v1",
                    "target": "pyhealth.benchmarks.DemographicsBaseline",
                    "params": {},
                },
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(tmp_path / "cache"),
                "output_dir": str(tmp_path / "outputs"),
            },
            "dev": False,
        }
        bench = ModelBenchmark(env, [task_cfg])
        results = bench.run()
        failed = 0
        for ev, res in results.items():
            label = f"{ev.params['task_id']} / {ev.params['model_id']}"
            if res.status != "success":
                failed += 1
                print(f"{label}: FAILED")
                continue
            print(f"=== {label} ===")
            print(json.dumps(res.metrics, indent=2))
        return 1 if failed else 0


def _run_task_yaml(task_yaml: Path, env_yaml: Path, dev: bool) -> int:
    env = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
    env["dev"] = bool(env.get("dev", False)) or dev
    for name, value in (env.get("env") or {}).items():
        os.environ[name] = str(value)

    from pyhealth.benchmarks import ModelBenchmark

    task_cfg = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    bench = ModelBenchmark(env, [task_cfg])
    results = bench.run()
    failed = 0
    for ev, res in results.items():
        label = f"{ev.params['task_id']} / {ev.params['model_id']}"
        if res.status != "success":
            failed += 1
            print(f"{label}: FAILED")
            continue
        print(f"=== {label} ===")
        print(json.dumps(res.metrics, indent=2))
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run RQ4 trivial baselines with ModelBenchmark."
    )
    parser.add_argument("--task-yaml", type=Path, default=None)
    parser.add_argument(
        "--env",
        type=Path,
        default=REPO_ROOT / "leaderboard" / "model" / "env.yaml",
    )
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    if args.task_yaml is None:
        return _run_synthetic()
    return _run_task_yaml(args.task_yaml, args.env, args.dev)


if __name__ == "__main__":
    sys.exit(main())
