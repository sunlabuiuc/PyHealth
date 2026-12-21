# Author: Junwei He
# Description: Runnable example comparing a standard PyHealth model arm with an
# AutoImprover benchmark arm in ModelBenchmark on identical patient splits.

"""Run AutoImprover as a ModelBenchmark arm alongside a standard PyHealth model.

Builds a small synthetic EHR dataset in a temporary directory, defines a binary
outcome task over diagnosis code sequences, and runs :class:`ModelBenchmark`
over two split seeds (``42`` and ``1337``) with two arms:

1. ``mlp``: a fixed :class:`~pyhealth.models.MLP` baseline trained with the
   task's ``training`` block (``epochs=3``, ``batch_size=8``, ``lr=0.005``);
2. ``autoimprove``: :class:`~pyhealth.autoimprove.AutoImprover` configured via
   :func:`~pyhealth.benchmarks.autoimprove_model_entry`, which reads only
   ``training.metrics`` and ``trainer.monitor`` from the task's ``training``
   block and searches over its own ``RunConfig`` / ``SearchSpace``
   ``train_params`` on the exact same ``(train, val, test)`` splits.

Prints the test-metric comparison across seeds, prints the configuration
``AutoImprover`` selected on each seed from ``result.json``, and verifies that
both arms used byte-for-byte identical ``split.json`` patient partitions.

Usage:
    python examples/benchmark_autoimprove_arm.py
"""

from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path
from typing import ClassVar

from pyhealth.autoimprove import ModelSpec, Param, SearchSpace
from pyhealth.benchmarks import ModelBenchmark, autoimprove_model_entry
from pyhealth.tasks import BaseTask

DATASET_CONFIG = """version: "1.0"
tables:
  diagnoses:
    file_path: "diagnoses.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "codes"
      - "risk_flag"
"""


class SyntheticOutcomeTask(BaseTask):
    """Binary outcome prediction from synthetic diagnosis code sequences."""

    task_name: str = "synthetic_outcome"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        events = patient.get_events("diagnoses")
        if not events:
            return []
        event = events[-1]
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-v0",
                "conditions": event.codes.split("|"),
                "label": int(event.risk_flag),
            }
        ]


def _write_synthetic_ehr(root: Path, n_patients: int = 36) -> None:
    """Writes a tiny deterministic synthetic EHR CSV and dataset schema."""
    rng = random.Random(2026)
    vocab = [f"DX_{i:02d}" for i in range(10)]
    rows = ["patient_id,timestamp,codes,risk_flag"]
    for idx in range(n_patients):
        pid = f"PT_{idx:03d}"
        codes = rng.sample(vocab, 4)
        # Positive outcome correlates with high-risk codes DX_01 / DX_02.
        high_risk = ("DX_01" in codes) or ("DX_02" in codes)
        label = int(high_risk) if idx % 5 != 0 else int(not high_risk)
        ts = f"2024-01-{(idx % 28) + 1:02d} 08:00:00"
        rows.append(f"{pid},{ts},{'|'.join(codes)},{label}")
    root.mkdir(parents=True, exist_ok=True)
    (root / "diagnoses.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(DATASET_CONFIG, encoding="utf-8")


def _compact_search_space() -> SearchSpace:
    """Builds a small, fast search space for CPU demonstration."""
    dim = Param("int", 8, 16, default=16)
    models = {
        "LogisticRegression": ModelSpec(
            "pyhealth.models.LogisticRegression",
            {"embedding_dim": dim},
            rung=1,
        ),
        "MLP": ModelSpec(
            "pyhealth.models.MLP",
            {
                "embedding_dim": dim,
                "hidden_dim": dim,
                "n_layers": Param("int", 1, 2, default=1),
            },
            rung=3,
        ),
    }
    train_params = {
        "epochs": Param("int", 2, 4, default=3),
        "lr": Param("float", 1e-3, 2e-2, log=True, default=5e-3),
        "weight_decay": Param("float", 1e-6, 1e-3, log=True, default=1e-5),
        "batch_size": Param("choice", choices=(8, 16), default=8),
        "patience": Param("int", 1, 3, default=2),
    }
    return SearchSpace(models=models, train_params=train_params)


def main() -> None:
    seeds = [42, 1337]
    metrics = ["roc_auc", "pr_auc", "accuracy"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_root = tmp_path / "synthetic_ehr"
        cache_dir = tmp_path / "cache"
        output_dir = tmp_path / "outputs"
        _write_synthetic_ehr(data_root, n_patients=36)

        task_cfg = {
            "task": {
                "id": "synthetic_outcome",
                "target": SyntheticOutcomeTask,
                "params": {},
                "dataset": {
                    "target": "pyhealth.datasets.BaseDataset",
                    "root": str(data_root),
                    "tables": ["diagnoses"],
                    "dataset_name": "SyntheticBenchmarkEHR",
                    "config_path": str(data_root / "config.yaml"),
                    "num_workers": 1,
                },
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {
                    "ratios": [0.6, 0.2, 0.2],
                    "seeds": seeds,
                },
            },
            "training": {
                "batch_size": 8,
                "epochs": 3,
                "metrics": metrics,
                "optimizer": {
                    "target": "torch.optim.Adam",
                    "params": {"lr": 0.005},
                },
                "trainer": {
                    "monitor": "loss",
                    "monitor_criterion": "min",
                },
            },
            "models": [
                {
                    "id": "mlp",
                    "name": "MLP Baseline",
                    "version": "demo-v1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 16, "hidden_dim": 16},
                },
                autoimprove_model_entry(
                    model_id="autoimprove",
                    name="AutoImprover",
                    version="demo-v1",
                    config={
                        "search": {
                            "metric": "roc_auc",
                            "proposals_per_round": 2,
                        },
                        "budget": {"rounds": 1, "patience": 1},
                        "baseline": {
                            "model": "LogisticRegression",
                            "model_params": {"embedding_dim": 16},
                            "train_params": {"epochs": 3, "batch_size": 8, "lr": 0.01},
                        },
                        "evaluation": {"check": False},
                    },
                    space=_compact_search_space(),
                    n_boot=50,
                ),
            ],
        }

        env = {
            "compute": {"device": "cpu"},
            "paths": {
                "cache_dir": str(cache_dir),
                "output_dir": str(output_dir),
            },
        }

        benchmark = ModelBenchmark(env, [task_cfg])
        results = benchmark.run()

        print("=== Benchmark Comparison (mean +/- std across seeds) ===")
        for ev, res in results.items():
            arm_id = ev.params["model_id"]
            formatted = ", ".join(
                f"{m}={res.metrics[m]['mean']:.4f}+/-{res.metrics[m]['std']:.4f}"
                for m in metrics
            )
            print(f"  {arm_id:12s} [{res.status}]: {formatted}")

        auto_dir = output_dir / "synthetic_outcome" / "autoimprove"
        mlp_dir = output_dir / "synthetic_outcome" / "mlp"
        saved_result = json.loads(
            (auto_dir / "result.json").read_text(encoding="utf-8")
        )

        print("\n=== AutoImprover Selected Configurations (from result.json) ===")
        for seed in seeds:
            mlp_split = (mlp_dir / f"seed{seed}" / "split.json").read_bytes()
            auto_split = (auto_dir / f"seed{seed}" / "split.json").read_bytes()
            if mlp_split != auto_split:
                raise AssertionError(f"Split mismatch on seed {seed}")
            sel = saved_result["metadata"]["seeds"][str(seed)]["selected_config"]
            score = sel["selection_score"]
            score_text = "N/A" if score is None else f"{score:.4f}"
            print(
                f"  seed {seed}: trial=#{sel['trial_id']} model={sel['model']} "
                f"model_params={sel['model_params']} "
                f"train_params={sel['train_params']} "
                f"val_{sel['selection_metric']}={score_text} "
                f"(n_trials={sel['n_trials']}) "
                f"held_back={sel['test_summary']['held_back']}"
            )
        print(
            "\nVerified: split.json is byte-for-byte identical across arms "
            "on all seeds."
        )


if __name__ == "__main__":
    main()
