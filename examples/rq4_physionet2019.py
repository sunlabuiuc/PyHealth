# Author: SpiliosDimakopoulos
# Description: RQ4 model comparison on PhysioNet 2019 sepsis (BTY-98).

"""Trains the RQ4 models on PhysioNet 2019 sepsis and compares them in pairs.

Data, split and training follow the PhysioNet 2019 setup of BTY-96. Writes one
result.json per model and the paired_gaps.json that examples/rq4_report.py reads.
Checkpoints and test predictions go to --work, which must stay local. --root is the
folder that holds training_setA/ and training_setB/:

    python examples/rq4_physionet2019.py --root physionet2019 \
        --results leaderboard/research/rq4 --work rq4_work --commit $(git rev-parse HEAD)
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import MissingHistoryBenchmark
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.benchmarks.model import _write_json, deep_merge
from pyhealth.benchmarks.trust_report import paired_gaps
from pyhealth.datasets import get_dataloader
from pyhealth.models import (
    MLP,
    RNN,
    TCN,
    LogisticRegression,
    SequenceTransformerNetwork,
    Transformer,
)
from pyhealth.trainer import Trainer

DATASET_ID, TASK_ID = "physionet2019", "sepsis_model_comparison"


def _unhide(x: torch.Tensor) -> torch.Tensor:
    """Turns hours hidden by the missing-history masks back into NaN.

    The masks write 0.0, which in raw units is a heart rate of 0, not a missing one.
    """
    return x.masked_fill((x == 0).all(dim=-1, keepdim=True), math.nan)


def _filled(model_cls):
    """The model on standardized inputs, with missing values at the training mean."""

    class Filled(model_cls):
        def __init__(self, dataset, **params):
            super().__init__(dataset=dataset, **params)
            for key in ("x", "x_time"):
                # A sample is a view into its data file; without a copy all files stay open.
                values = [sample[key].clone() for sample in dataset]
                values = torch.stack(values).numpy()
                axis = (0, 1) if key == "x" else None
                mean, std = np.nanmean(values, axis=axis), np.nanstd(values, axis=axis)
                std = np.where(std > 1e-8, std, 1.0)
                for name, value in (("mean", mean), ("std", std)):
                    value = torch.tensor(value, dtype=torch.float32)
                    self.register_buffer(f"{key}_{name}", value)

        def forward(self, **batch):
            x, x_time = _unhide(batch["x"]).to(self.device), batch["x_time"]
            x = (x - self.x_mean) / self.x_std
            x_time = (x_time.to(self.device) - self.x_time_mean) / self.x_time_std
            batch["x"], batch["x_time"] = x.nan_to_num(nan=0.0), x_time.nan_to_num(0.0)
            return super().forward(**batch)

    Filled.__name__ = Filled.__qualname__ = f"Filled{model_cls.__name__}"
    return Filled


class RawSequenceTransformer(SequenceTransformerNetwork):
    """SequenceTransformerNetwork, which handles missing values itself."""

    def forward(self, **batch):
        batch["x"] = _unhide(batch["x"])
        return super().forward(**batch)


FilledLogisticRegression = _filled(LogisticRegression)
FilledMLP = _filled(MLP)
FilledRNN = _filled(RNN)
FilledTCN = _filled(TCN)
FilledTransformer = _filled(Transformer)

MODELS = {
    "sequence_transformer": (
        "RawSequenceTransformer",
        {"seq_len": 60, "hidden_dim": 64, "dropout": 0.2},
    ),
    "logistic_regression": ("FilledLogisticRegression", {}),
    "mlp": ("FilledMLP", {}),
    "rnn": ("FilledRNN", {}),
    "tcn": ("FilledTCN", {}),
    "transformer": ("FilledTransformer", {}),
}

# From BTY-97 (#1896), whose module must be installed. Its CountBaseline is left out: it
# counts missing values too, so every stay gets the same count here.
BASELINES = {
    "sequence_length": ("SequenceLengthBaseline", {}),
    "time_since_admission": ("TimeSinceAdmissionBaseline", {"time_key": "x_time"}),
}


class PairedBenchmark(MissingHistoryBenchmark):
    """MissingHistoryBenchmark that also keeps the test predictions in a local folder."""

    predictions: Path

    def _train_and_evaluate_seed(self, task, model, seed, parts, artifact_dir):
        report = super()._train_and_evaluate_seed(
            task, model, seed, parts, artifact_dir
        )
        train, _, test = parts
        training = deep_merge(task["training"], model.get("training", {}))
        trainer = Trainer(
            model=_resolve(model["target"])(dataset=train, **model["params"]),
            device=self.device,
            checkpoint_path=str(artifact_dir / f"seed{seed}" / "best.ckpt"),
            enable_logging=False,
        )
        y_true, y_prob, _, patient_ids = trainer.inference(
            get_dataloader(test, training["batch_size"]), return_patient_ids=True
        )
        out = self.predictions / model["id"]
        out.mkdir(parents=True, exist_ok=True)
        np.savez(
            out / f"seed{seed}.npz",
            y_true=y_true.ravel(),
            y_prob=y_prob.ravel(),
            patient_ids=np.array(patient_ids, dtype=str),
        )
        return report


def build_task(args: argparse.Namespace) -> dict:
    """The benchmark config: BTY-96's settings plus calibration and the models."""
    models = [
        {"id": k, "version": args.commit, "target": f"{__name__}.{t}", "params": p}
        for k, (t, p) in MODELS.items()
    ]
    if args.baselines:
        prefix = "pyhealth.benchmarks.trivial_baselines"
        models += [
            {"id": k, "version": args.commit, "target": f"{prefix}.{t}", "params": p}
            for k, (t, p) in BASELINES.items()
        ]
    return {
        "task": {
            "id": TASK_ID,
            "dataset_id": DATASET_ID,
            "target": "pyhealth.tasks.PhysioNet2019Sepsis",
            "params": {"clean_clinical_units": True, "missing_mode": "vital_ffill"},
            "dataset": {
                "target": "pyhealth.datasets.PhysioNet2019Dataset",
                "root": str(args.root.resolve()),
            },
            "missing_history_fields": ["x"],
        },
        "split": {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {"ratios": [0.8, 0.1, 0.1], "seeds": args.seeds},
        },
        "training": {
            "batch_size": 128,
            "epochs": args.epochs,
            "metrics": ["roc_auc", "pr_auc", "ECE", "brier"],
            "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 1e-3}},
            "trainer": {
                "weight_decay": 1e-4,
                "max_grad_norm": 5.0,
                "monitor": "loss",
                "monitor_criterion": "min",
                "load_best_model_at_last": True,
            },
        },
        "models": models,
    }


def compare(
    predictions: Path, models: list[str], seeds: list[int], n_boot: int
) -> dict:
    """Paired gaps of every seed, after checking that the test rows are the same."""
    gaps = {}
    for seed in seeds:
        saved = {m: np.load(predictions / m / f"seed{seed}.npz") for m in models}
        first = saved[models[0]]
        for name, other in saved.items():
            for key in ("y_true", "patient_ids"):
                if not np.array_equal(first[key], other[key]):
                    raise ValueError(f"{name} has a different {key} in seed {seed}.")
        y_prob = {m: s["y_prob"] for m, s in saved.items()}
        gaps[str(seed)] = paired_gaps(
            first["y_true"], y_prob, first["patient_ids"], n_boot=n_boot
        )
    return {"metric": "roc_auc", "seeds": gaps}


def main() -> None:
    parser = argparse.ArgumentParser(description="RQ4 runs on PhysioNet 2019")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--commit", required=True, help="git commit of this run")
    parser.add_argument("--baselines", action="store_true", help="add BTY-97's models")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--dev",
        action="store_true",
        help="a small subset, for a trial; its results go to the folder dev in --results",
    )
    args = parser.parse_args()
    results_dir = args.results / "dev" if args.dev else args.results
    target = results_dir / DATASET_ID / TASK_ID
    if target.exists():
        parser.error(f"{target} holds an earlier run; remove it first")

    task = build_task(args)
    runs = args.work / "runs"
    paths = {"cache_dir": str(args.work / "cache"), "output_dir": str(runs)}
    env = {"compute": {"device": args.device}, "paths": paths, "dev": args.dev}
    bench = PairedBenchmark(env, [task])
    bench.predictions = args.work / ("dev" if args.dev else "full") / "predictions"
    results = bench.run()

    succeeded = []
    for ev, result in results.items():
        model = ev.params["model_id"]
        per_seed = result.metadata.get("seeds", {}).values()
        scores = [s["metrics"]["roc_auc"] for s in per_seed]
        print(model, result.status, scores or result.metadata.get("error"))
        if result.status == "success" and None not in scores:
            succeeded.append(model)
    ranked = [m for m in succeeded if m in MODELS]
    if len(ranked) < 4:
        sys.exit(f"Only {len(ranked)} ranked models succeeded: {ranked}")

    source = bench.task_output_dir(task, runs)
    target.mkdir(parents=True)
    for model in succeeded:
        result = json.loads((source / model / "result.json").read_text())
        for seed in result["metadata"]["seeds"].values():
            del seed["missing_history"]  # the same scores as in seed["metrics"]
        _write_json(target / model / "result.json", result)
    gaps = compare(bench.predictions, ranked, args.seeds, args.n_boot)
    _write_json(target / "paired_gaps.json", gaps)
    print(json.dumps({"ranked": ranked, "results": str(target)}))


if __name__ == "__main__":
    main()
