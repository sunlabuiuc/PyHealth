"""BTY-91: RQ3 results across model families on PhysioNet 2019 under a change of hospital.

Each model is trained on one hospital and scored twice: on held-out patients of
that hospital (``in_dist``) and on every patient of the other hospital
(``shifted``). The protocol is set out in README.md in this folder.

Example::

    python leaderboard/research/rq3/physionet2019/run_shift.py \\
        --root data/physionet2019 --cache-dir cache --work-dir work \\
        --output-dir leaderboard/research/rq3/physionet2019 \\
        --source A --models length_only summary_lr rnn_gru

Only aggregate metrics and interval endpoints go into ``result.json``.
Training logs and checkpoints stay under ``--work-dir``.
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

from pyhealth.benchmarks.cpbench.scenarios.splits import _hold_out
from pyhealth.benchmarks.model import summarize
from pyhealth.datasets import PhysioNet2019Dataset, Split, get_dataloader
from pyhealth.metrics import binary_metrics_fn
from pyhealth.models import RNN_V2
from pyhealth.tasks import PhysioNet2019Sepsis
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

SEEDS = (42, 1337, 2024)
RATIOS = (0.8, 0.1, 0.1)
PARTS = ("in_dist", "shifted")
METRICS = [
    "roc_auc",
    "pr_auc",
    "ECE",
    "brier",
    "calibration_intercept",
    "calibration_slope",
]
N_BOOT = 1000
SUMMARY_C_GRID = (0.01, 0.1, 1.0)

# The rnn_gru entry and training block of leaderboard/model/yaib_mimic4_sepsis.yaml,
# so the GRU here matches the GRU of the RQ1 leaderboard.
RNN_PARAMS: dict[str, Any] = {
    "embedding_dim": {"dynamic": [{"values": 64}]},
    "hidden_dim": 128,
    "rnn_type": "GRU",
    "dropout": 0.3,
    "bidirectional": False,
    "mask": "concat",
}
RNN_TRAINING: dict[str, Any] = {
    "batch_size": 64,
    "epochs": 10,
    "lr": 1e-3,
    "weight_decay": 0.0,
    "max_grad_norm": 5.0,
}


class SepsisSeries(PhysioNet2019Sepsis):
    """``PhysioNet2019Sepsis`` with each stay's raw hourly values as one series.

    The task itself leaves values unscaled. The processors then forward fill,
    mean impute and z-score them, as the YAIB tasks do. ``set_task`` fits the
    processors on the training part only, so neither test part shapes them.
    """

    task_name = "PhysioNet2019SepsisSeries"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        # The parent sets input_schema in __init__, so it must be replaced here.
        self.input_schema = {
            "dynamic": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "series",
                            "values": [len(self.variables)],
                            "impute": [
                                {"method": "forward_fill"},
                                {"method": "mean", "by_dims": ()},
                                {"method": "zero"},
                            ],
                            "normalize": {"method": "zscore"},
                            "missing_indicator": True,
                        }
                    ]
                },
            )
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples = []
        for sample in super().__call__(patient):
            n = sample["seq_length"]
            samples.append(
                {
                    "patient_id": sample["patient_id"],
                    "hospital": sample["hospital"],
                    "seq_length": n,
                    "dynamic": {
                        "time": sample["x_time"][:n].tolist(),
                        "values": sample["x"][:n],
                    },
                    "sepsis": sample["sepsis"],
                }
            )
        return samples


class HospitalShiftSplit(Split):
    """Source patients split at random by ``ratios``; all target patients form the last part.

    It reuses the assignment of CPBench's ``ShiftSplit``, so the parts are drawn
    the same way as in the shift protocols already merged for other datasets.
    PhysioNet 2019 is not in the CPBench registry, so the hospital of each
    patient is passed in rather than read from it.
    """

    def __init__(
        self,
        hospitals: Mapping[str, str],
        target: str,
        ratios: Sequence[float] = RATIOS,
        seed: int = 0,
    ) -> None:
        self.hospitals = {str(k): str(v) for k, v in hospitals.items()}
        self.target = target
        self.ratios = tuple(float(r) for r in ratios)
        self.seed = int(seed)

    def split_indices(self, patient_to_index):
        return _hold_out(
            patient_to_index, self.hospitals, (self.target,), self.ratios, self.seed
        )

    def to_dict(self) -> dict:
        return {
            "kind": "hospital_shift",
            "target": self.target,
            "ratios": list(self.ratios),
            "seed": self.seed,
            "patients": len(self.hospitals),
        }


def patient_hospitals(dataset: PhysioNet2019Dataset) -> dict[str, str]:
    """Maps every patient id to its hospital, ``"A"`` or ``"B"``."""
    rows = (
        dataset.global_event_df.filter(pl.col("event_type") == "patients")
        .select(pl.col("patient_id"), pl.col("patients/hospital"))
        .collect()
    )
    return dict(zip(rows["patient_id"].cast(str), rows["patients/hospital"]))


def scores(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """The metrics of one test part, with prevalence and AUPRC over prevalence."""
    out = {k: float(v) for k, v in binary_metrics_fn(y_true, y_prob, METRICS).items()}
    out["prevalence"] = float(np.mean(y_true))
    out["pr_auc_lift"] = out["pr_auc"] / out["prevalence"]
    return out


def bootstrap_intervals(
    y_true: np.ndarray, y_prob: np.ndarray, seed: int, n_boot: int = N_BOOT
) -> dict[str, list[float]]:
    """Percentile 95 percent intervals from resampling patients within one test part.

    Each stay is one patient in PhysioNet 2019, so resampling samples resamples
    patients. A resample whose classes separate perfectly has an infinite
    calibration slope; such values are left out of that metric's interval.
    """
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].min() == y_true[idx].max():
            continue
        for name, value in scores(y_true[idx], y_prob[idx]).items():
            if np.isfinite(value):
                draws.setdefault(name, []).append(value)
    return {
        name: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        for name, v in draws.items()
    }


def _labels(ds: Any) -> np.ndarray:
    return np.array([int(ds[i]["sepsis"].item()) for i in range(len(ds))])


def _lengths(ds: Any) -> np.ndarray:
    return np.array([[float(ds[i]["seq_length"])] for i in range(len(ds))])


def summary_features(ds: Any) -> np.ndarray:
    """Per-stay summaries of the processed series: mean, min, max, last and share observed.

    The values are already imputed and z-scored with training-part statistics,
    so the summaries need no further fitting beyond the model's own scaler.
    """
    roles = ds.input_processors["dynamic"].schema()
    values_at, mask_at = roles.index((0, "values")), roles.index((0, "mask"))
    rows = []
    for i in range(len(ds)):
        fields = ds[i]["dynamic"]
        values = fields[values_at].float().numpy()
        observed = 1.0 - fields[mask_at].float().numpy()
        rows.append(
            np.concatenate(
                [
                    values.mean(0),
                    values.min(0),
                    values.max(0),
                    values[-1],
                    observed.mean(0),
                ]
            )
        )
    return np.stack(rows)


def _fit_logistic(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    c_grid: Sequence[float],
) -> tuple[Callable[[np.ndarray], np.ndarray], float]:
    """Unweighted logistic regression, C chosen by validation log loss.

    Class weights are left out because they would shift the predicted
    probabilities away from the observed risk, which the calibration metrics
    measure.
    """
    scaler = StandardScaler().fit(x_train)
    best = None
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=5000).fit(
            scaler.transform(x_train), y_train
        )
        loss = log_loss(y_val, model.predict_proba(scaler.transform(x_val))[:, 1])
        if best is None or loss < best[0]:
            best = (loss, c, model)
    _, c, model = best

    def predict(x: np.ndarray) -> np.ndarray:
        return model.predict_proba(scaler.transform(x))[:, 1]

    return predict, c


def run_length_only(train, val, tests, seed, work_dir):
    """Logistic regression on the number of hours the series covers."""
    predict, c = _fit_logistic(
        _lengths(train), _labels(train), _lengths(val), _labels(val), (1.0,)
    )
    preds = {part: (_labels(ds), predict(_lengths(ds))) for part, ds in tests.items()}
    return preds, {"C": c}


def run_summary_lr(train, val, tests, seed, work_dir):
    """Logistic regression on per-stay summaries of each variable."""
    predict, c = _fit_logistic(
        summary_features(train),
        _labels(train),
        summary_features(val),
        _labels(val),
        SUMMARY_C_GRID,
    )
    preds = {
        part: (_labels(ds), predict(summary_features(ds))) for part, ds in tests.items()
    }
    return preds, {"C": c}


def run_rnn_gru(train, val, tests, seed, work_dir, epochs=None):
    """``RNN_V2`` with a GRU cell, trained as in ``ModelBenchmark``."""
    cfg = dict(RNN_TRAINING, **({"epochs": epochs} if epochs else {}))
    set_seed(seed)
    trainer = Trainer(
        model=RNN_V2(dataset=train, **RNN_PARAMS),
        metrics=["roc_auc", "pr_auc"],
        device="cpu",
        enable_logging=True,
        output_path=str(work_dir),
        exp_name=f"seed{seed}",
    )
    trainer.train(
        train_dataloader=get_dataloader(train, cfg["batch_size"], shuffle=True, seed=seed),
        val_dataloader=get_dataloader(val, cfg["batch_size"]),
        epochs=cfg["epochs"],
        optimizer_class=torch.optim.AdamW,
        optimizer_params={"lr": cfg["lr"]},
        weight_decay=cfg["weight_decay"],
        max_grad_norm=cfg["max_grad_norm"],
        monitor="loss",
        monitor_criterion="min",
        load_best_model_at_last=True,
    )
    preds = {}
    for part, ds in tests.items():
        y_true, y_prob, _ = trainer.inference(get_dataloader(ds, cfg["batch_size"]))
        preds[part] = (np.asarray(y_true).ravel(), np.asarray(y_prob).ravel())
    return preds, {"params": RNN_PARAMS, "training": cfg}


MODELS: dict[str, Callable] = {
    "length_only": run_length_only,
    "summary_lr": run_summary_lr,
    "rnn_gru": run_rnn_gru,
}


def task_id(source: str, max_stay_hours: int | None) -> str:
    target = "b" if source == "A" else "a"
    suffix = "" if max_stay_hours is None else f"_max{max_stay_hours}"
    return f"sepsis_{source.lower()}_to_{target}{suffix}"


def _commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run(args: argparse.Namespace) -> dict[str, dict]:
    """Runs every requested model for every seed and writes one result.json each."""
    torch.set_num_threads(args.threads)
    dataset = PhysioNet2019Dataset(root=args.root, cache_dir=args.cache_dir)
    hospitals = patient_hospitals(dataset)
    target = "B" if args.source == "A" else "A"
    max_stay = args.max_stay_hours if args.max_stay_hours > 0 else None
    task = SepsisSeries(
        max_stay_hours=max_stay,
        missing_mode="raw",
        clean_clinical_units=True,
    )
    tid = task_id(args.source, max_stay)
    per_model: dict[str, dict[str, Any]] = {m: {} for m in args.models}
    details: dict[str, dict[str, Any]] = {m: {} for m in args.models}
    for seed in args.seeds:
        split = HospitalShiftSplit(hospitals, target, RATIOS, seed)
        train, val, in_dist, shifted = dataset.set_task(
            task, split=split, num_workers=args.num_workers
        )
        tests = {"in_dist": in_dist, "shifted": shifted}
        for name in args.models:
            work_dir = Path(args.work_dir) / tid / name
            work_dir.mkdir(parents=True, exist_ok=True)
            kwargs = {"epochs": args.epochs} if name == "rnn_gru" and args.epochs else {}
            preds, info = MODELS[name](train, val, tests, seed, work_dir, **kwargs)
            flat, intervals, sizes = {}, {}, {}
            for part, (y_true, y_prob) in preds.items():
                for metric, value in scores(y_true, y_prob).items():
                    flat[f"{part}/{metric}"] = value
                boot = bootstrap_intervals(y_true, y_prob, seed, args.n_boot)
                for metric, bounds in boot.items():
                    intervals[f"{part}/{metric}"] = bounds
                sizes[part] = int(len(y_true))
            for metric in METRICS + ["pr_auc_lift"]:
                flat[f"change/{metric}"] = flat[f"shifted/{metric}"] - flat[f"in_dist/{metric}"]
            sizes.update(train=len(train), val=len(val))
            per_model[name][seed] = flat
            details[name][str(seed)] = {
                "metrics": flat,
                "intervals": intervals,
                "n": sizes,
                "fit": info,
            }
            print(json.dumps({"task": tid, "model": name, "seed": seed, **flat}), flush=True)
    results = {}
    for name in args.models:
        result = {
            "version": _commit(),
            "metrics": summarize(list(per_model[name].values())),
            "metadata": {
                "seeds": details[name],
                "protocol": {
                    "source": args.source,
                    "target": target,
                    "ratios": list(RATIOS),
                    "parts": ["train", "val", "in_dist", "shifted"],
                    "max_stay_hours": max_stay,
                    "missing_mode": "raw",
                    "clean_clinical_units": True,
                    "processors_fit_on": "train",
                },
                "bootstrap": {
                    "resamples": args.n_boot,
                    "unit": "patient, within each test part",
                    "interval": "percentile, 95 percent",
                },
                "command": " ".join([Path(sys.executable).name, *sys.argv]),
                "environment": {
                    "python": platform.python_version(),
                    "torch": torch.__version__,
                    "device": "cpu",
                },
            },
        }
        out = Path(args.output_dir) / tid / name / "result.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        results[name] = result
    return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="Folder holding training_setA and training_setB.")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--work-dir", required=True, help="Training logs and checkpoints.")
    parser.add_argument("--output-dir", required=True, help="Where <task>/<model>/result.json go.")
    parser.add_argument("--source", choices=["A", "B"], default="A")
    parser.add_argument("--max-stay-hours", type=int, default=0, help="0 keeps stays of every length.")
    parser.add_argument("--models", nargs="+", choices=sorted(MODELS), default=sorted(MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--n-boot", type=int, default=N_BOOT)
    parser.add_argument("--epochs", type=int, default=0, help="0 keeps the GRU's 10 epochs.")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    return parser.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
