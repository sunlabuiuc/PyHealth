"""Run the RQ3 target-site recalibration benchmark protocol (BTY-94).

Measures how post-hoc recalibration (:class:`~pyhealth.calib.calibration.LogisticRecalibration`
and :class:`~pyhealth.calib.calibration.TemperatureScaling`) recovers calibration
error (ECE, Brier, NLL) under site shift as a function of the number of labeled
target-site patients.

Built-in suites (runnable from a clean checkout without credentialed data):
    1. ``synthetic_site_shift``: multi-site EHR cohort extending
       ``examples/logistic_recalibration_new_site.py`` with combined prevalence
       shift (~0.19 -> ~0.39) and log-odds slope shift across
       ``LogisticRegression``, ``MLP`` and ``RNN`` over 3 target-split seeds
       and target-site budgets ``[25, 50, 100, 250, 500]``.
    2. ``physionet2019`` (optional via ``--physionet2019-root``): cross-hospital
       PhysioNet 2019 sepsis transfer (Hospital A -> Hospital B).

Usage:
    python examples/recalibration_new_site_benchmark.py \
        --output-dir leaderboard/research/rq3
"""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path

from pyhealth.benchmarks import (
    RECALIBRATION_BUDGETS,
    RECALIBRATION_METHODS,
    RECALIBRATION_SEEDS,
    NewSiteRecalibrationBenchmark,
)
from pyhealth.datasets import SampleDataset, create_sample_dataset
from pyhealth.models import LogisticRegression, MLP, RNN

REPO_ROOT = Path(__file__).resolve().parents[1]

CODES = [f"dx-{i}" for i in range(16)]
HIGH_RISK = {"dx-0", "dx-1", "dx-2"}
MOD_RISK = {"dx-3", "dx-4", "dx-5"}


def make_site_samples(
    n: int,
    *,
    intercept: float,
    slope: float,
    high_risk_prob: float,
    seed: int,
    prefix: str,
) -> list[dict]:
    """Generate synthetic EHR samples with controlled site prevalence and slope shift."""
    rng = random.Random(seed)
    samples = []
    for i in range(n):
        k = rng.randint(2, 5)
        codes: list[str] = []
        for code in sorted(HIGH_RISK):
            if rng.random() < high_risk_prob:
                codes.append(code)
        while len(codes) < k:
            c = rng.choice(CODES)
            if c not in codes:
                codes.append(c)
        n_high = len(HIGH_RISK.intersection(codes))
        n_mod = len(MOD_RISK.intersection(codes))
        linear = intercept + slope * (0.95 * n_high + 0.45 * n_mod - 0.8)
        prob = 1.0 / (1.0 + math.exp(-linear))
        samples.append(
            {
                "patient_id": f"{prefix}-{i}",
                "visit_id": f"{prefix}-{i}",
                "conditions": codes,
                "label": int(rng.random() < prob),
            }
        )
    return samples


def build_synthetic_site_shift_datasets(
    *,
    n_source_train: int = 2000,
    n_source_test: int = 1000,
    n_target: int = 2000,
) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
    """Build source-train, source-test and shifted target-site SampleDatasets.

    Feature and label processors are fitted strictly on ``source_train`` and
    reused unchanged on ``source_test`` and ``target``.
    """
    src_train = create_sample_dataset(
        samples=make_site_samples(
            n_source_train,
            intercept=-2.2,
            slope=1.15,
            high_risk_prob=0.18,
            seed=100,
            prefix="siteA-tr",
        ),
        input_schema={"conditions": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_site_shift_source_train",
    )
    shared = {
        "input_processors": src_train.input_processors,
        "output_processors": src_train.output_processors,
    }
    src_test = create_sample_dataset(
        samples=make_site_samples(
            n_source_test,
            intercept=-2.2,
            slope=1.15,
            high_risk_prob=0.18,
            seed=101,
            prefix="siteA-te",
        ),
        input_schema={"conditions": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_site_shift_source_test",
        **shared,
    )
    # Target hospital: higher baseline event rate (prevalence shift) AND
    # compressed log-odds slope (miscalibration in both intercept and slope).
    target = create_sample_dataset(
        samples=make_site_samples(
            n_target,
            intercept=-0.85,
            slope=0.72,
            high_risk_prob=0.28,
            seed=202,
            prefix="siteB",
        ),
        input_schema={"conditions": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_site_shift_target",
        **shared,
    )
    return src_train, src_test, target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "leaderboard" / "research" / "rq3",
        help="Root output directory for aggregate RQ3 result.json files.",
    )
    parser.add_argument(
        "--budgets",
        type=int,
        nargs="+",
        default=list(RECALIBRATION_BUDGETS),
        help="Target-site labeled patient budgets.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(RECALIBRATION_SEEDS),
        help="Evaluation seeds for target calibration/test splits.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    src_train, src_test, target = build_synthetic_site_shift_datasets()

    bench = NewSiteRecalibrationBenchmark(
        budgets=args.budgets,
        methods=RECALIBRATION_METHODS,
        seeds=args.seeds,
        epochs=args.epochs,
        n_bootstrap=args.n_bootstrap,
        device=args.device,
    )

    models = {
        "logistic_regression": lambda ds: LogisticRegression(dataset=ds),
        "mlp": lambda ds: MLP(dataset=ds, embedding_dim=32, hidden_dim=32, n_layers=2),
        "rnn": lambda ds: RNN(dataset=ds, embedding_dim=32, hidden_dim=32, num_layers=1),
    }

    for model_id, factory in models.items():
        report = bench.run_model(
            model_id=model_id,
            model_factory=factory,
            source_train=src_train,
            source_test=src_test,
            target_dataset=target,
            dataset_name="synthetic_site_shift",
            task_name="site_a_to_site_b",
            output_dir=args.output_dir,
        )
        sorted_budgets = report.budgets
        src_ece = report.source_id_metrics["ECE"]["mean"]
        max_b = str(sorted_budgets[-1])
        mid_b = str(sorted_budgets[min(1, len(sorted_budgets) - 1)])
        uncal_ece = report.curves["uncalibrated"][max_b]["metrics"]["ECE"]["mean"]
        int_ece_mid = report.curves["logistic_intercept"][mid_b]["metrics"]["ECE"]["mean"]
        int_ece_max = report.curves["logistic_intercept"][max_b]["metrics"]["ECE"]["mean"]
        is_ece_max = report.curves["logistic_intercept_slope"][max_b]["metrics"]["ECE"]["mean"]
        ts_ece_max = report.curves["temperature_scaling"][max_b]["metrics"]["ECE"]["mean"]
        print(
            f"[{model_id:20s}] src_ECE={src_ece:.4f} -> uncal_target_ECE={uncal_ece:.4f} | "
            f"intercept(n={mid_b})={int_ece_mid:.4f}, "
            f"intercept(n={max_b})={int_ece_max:.4f}, "
            f"int+slope(n={max_b})={is_ece_max:.4f}, "
            f"temp_scale(n={max_b})={ts_ece_max:.4f}"
        )


if __name__ == "__main__":
    main()
