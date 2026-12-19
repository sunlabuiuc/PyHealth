"""End-to-end ModelBenchmark uncertainty and calibration demonstration (BTY-96).

Runs :class:`~pyhealth.benchmarks.ModelBenchmark` either on an offline
synthetic EHR cohort (default, ~2 seconds, no downloads required) or on a
leaderboard task YAML (e.g. ``leaderboard/model/yaib_mimic4_mortality.yaml``)
and prints the aggregate ``result.json`` containing ``ECE``, ``brier`` and
per-seed patient-clustered bootstrap confidence intervals.

Usage:
    # Fast offline synthetic run (no downloads required):
    python examples/benchmark_uncertainty_calibration.py

    # Run on a real leaderboard task YAML (respects YAML bootstrap config):
    python examples/benchmark_uncertainty_calibration.py \
        --task-yaml leaderboard/model/yaib_mimic4_mortality.yaml \
        --env leaderboard/model/env.yaml \
        --dev
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from pathlib import Path
from typing import Any, ClassVar

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Populated lazily after env.yaml thread variables are applied so torch and
# polars observe OMP/MKL/POLARS thread settings on first import.
ModelBenchmark: Any = None


def _get_model_benchmark() -> Any:
    if ModelBenchmark is not None:
        return ModelBenchmark
    from pyhealth.benchmarks import ModelBenchmark as _ModelBenchmark

    return _ModelBenchmark


class SyntheticBinaryOutcomeTask:
    """Binary outcome prediction from synthetic diagnosis code sequences."""

    task_name: str = "synthetic_binary_outcome_bty96"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return []

    def build_samples(self, n_patients: int = 36) -> list[dict[str, Any]]:
        rng = random.Random(2026)
        vocab = [f"DX_{i:02d}" for i in range(10)]
        samples = []
        for idx in range(n_patients):
            pid = f"PT_{idx:03d}"
            codes = rng.sample(vocab, 4)
            high_risk = ("DX_01" in codes) or ("DX_02" in codes)
            label = int(high_risk) if idx % 5 != 0 else int(not high_risk)
            samples.append(
                {
                    "patient_id": pid,
                    "visit_id": f"{pid}-v0",
                    "conditions": codes,
                    "label": label,
                }
            )
        return samples


class SyntheticEHRDataset:
    """Lightweight offline synthetic dataset for the one-command demo."""

    def __init__(
        self, root: str | None = None, dev: bool = False, cache_dir: str | None = None
    ):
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
            dataset_name="SyntheticUncertaintyEHR",
            task_name=task.task_name,
            in_memory=False,
        )
        other_parts = [
            create_sample_dataset(
                [samples[int(i)] for i in idx_arr],
                task.input_schema,
                task.output_schema,
                dataset_name="SyntheticUncertaintyEHR",
                task_name=task.task_name,
                input_processors=train_ds.input_processors,
                output_processors=train_ds.output_processors,
                in_memory=False,
            )
            for idx_arr in parts_idx[1:]
        ]
        return (train_ds, *other_parts)


def _run_synthetic(n_boot: int) -> int:
    bench_cls = _get_model_benchmark()
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        cache_dir = tmp_path / "cache"
        output_dir = tmp_path / "outputs"

        task_cfg = {
            "task": {
                "id": "synthetic_binary_outcome",
                "target": (
                    "examples.benchmark_uncertainty_calibration."
                    "SyntheticBinaryOutcomeTask"
                ),
                "params": {},
                "dataset": {
                    "target": (
                        "examples.benchmark_uncertainty_calibration."
                        "SyntheticEHRDataset"
                    ),
                },
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.6, 0.2, 0.2], "seeds": [42, 1337]},
            },
            "training": {
                "batch_size": 8,
                "epochs": 2,
                "metrics": ["roc_auc", "pr_auc"],
                "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
                "trainer": {"load_best_model_at_last": False},
            },
            "evaluation": {
                "bootstrap": {"enabled": True, "n_boot": n_boot, "alpha": 0.05}
            },
            "models": [
                {
                    "id": "mlp",
                    "name": "MLP Baseline",
                    "version": "demo-v1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 16, "hidden_dim": 16, "n_layers": 1},
                }
            ],
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {"cache_dir": str(cache_dir), "output_dir": str(output_dir)},
            "dev": False,
        }
        bench = bench_cls(env, [task_cfg])
        results = bench.run()
        failed = 0
        for ev, res in results.items():
            if res.status != "success":
                failed += 1
                print(f"{ev.params['task_id']} / {ev.params['model_id']}: FAILED")
                continue
            result_path = bench.run_output_dir(ev, output_dir) / "result.json"
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            print(f"=== {ev.params['task_id']} / {ev.params['model_id']} ===")
            print(json.dumps(payload, indent=2))
        return 1 if failed else 0


def _run_task_yaml(
    task_yaml: Path, env_yaml: Path, dev: bool, n_boot: int | None
) -> int:
    env = yaml.safe_load(env_yaml.read_text(encoding="utf-8"))
    env["dev"] = bool(env.get("dev", False)) or dev
    # Apply thread variables before importing PyHealth / torch / polars.
    for name, value in (env.get("env") or {}).items():
        os.environ[name] = str(value)

    task_cfg = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
    if n_boot is not None:
        task_cfg.setdefault("evaluation", {}).setdefault("bootstrap", {})[
            "n_boot"
        ] = n_boot
        for model in task_cfg.get("models", []):
            if "evaluation" in model and "bootstrap" in model["evaluation"]:
                model["evaluation"]["bootstrap"]["n_boot"] = n_boot

    bench = _get_model_benchmark()(env, [task_cfg])
    results = bench.run()
    output_dir = Path(env["paths"]["output_dir"])
    failed = 0
    for ev, res in results.items():
        label = f"{ev.params['task_id']} / {ev.params['model_id']}"
        if res.status != "success":
            failed += 1
            print(f"{label}: FAILED ({res.metadata.get('error_type')})")
            continue
        result_path = bench.run_output_dir(ev, output_dir) / "result.json"
        print(f"=== {label} ({result_path}) ===")
        print(json.dumps(res.metrics, indent=2))
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run ModelBenchmark with calibration and bootstrap CIs."
    )
    parser.add_argument(
        "--task-yaml",
        type=Path,
        default=None,
        help="Optional leaderboard task YAML (omit for fast offline synthetic run).",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=REPO_ROOT / "leaderboard" / "model" / "env.yaml",
        help="Environment YAML when using --task-yaml.",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Run in 1000-patient dev mode when using --task-yaml.",
    )
    parser.add_argument(
        "--n-boot",
        type=int,
        default=None,
        help=(
            "Override bootstrap resample count. Defaults to 100 in synthetic "
            "mode; in --task-yaml mode, omitting this flag preserves the YAML "
            "and library default (1000)."
        ),
    )
    args = parser.parse_args()
    if args.task_yaml is None:
        return _run_synthetic(n_boot=100 if args.n_boot is None else args.n_boot)
    return _run_task_yaml(
        task_yaml=args.task_yaml,
        env_yaml=args.env,
        dev=args.dev,
        n_boot=args.n_boot,
    )


if __name__ == "__main__":
    sys.exit(main())
