"""CaliForest ablation study on public benchmark datasets.

Compares uncalibrated random forest, unweighted OOB calibration,
and Bayesian-weighted OOB calibration.

Datasets:
    - Wisconsin Breast Cancer
    - Synthetic Hastie classification

Metrics:
    - AUROC
    - Brier score

Reference:
    Park and Ho (2020).
    CaliForest: Calibrated Random Forest for Health Data.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_breast_cancer,
    make_hastie_10_2,
)
from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures

from pyhealth.datasets import (
    SampleDataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import CaliForest

CONFIGURATIONS = [
    ("RF-NoCal", "none", False),
    ("OOB-Iso", "isotonic", False),
    ("CF-Iso", "isotonic", True),
    ("OOB-Logit", "logistic", False),
    ("CF-Logit", "logistic", True),
]


def load_data(
    dataset_name: str,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load a public benchmark dataset."""

    if dataset_name == "breast_cancer":
        X, y = load_breast_cancer(return_X_y=True)

    elif dataset_name == "hastie":
        X, y = make_hastie_10_2(
            n_samples=10000,
            random_state=seed,
        )
        y = (y > 0).astype(int)

    else:
        raise ValueError("Unknown dataset")

    X = PolynomialFeatures().fit_transform(X)

    return X.astype(np.float32), y.astype(int)


def make_dataset(
    X: np.ndarray,
    y: np.ndarray,
    name: str,
) -> SampleDataset:
    """Convert tabular data into a PyHealth sample dataset."""

    samples = [
        {
            "patient_id": f"{name}-{i}",
            "visit_id": f"{name}-{i}",
            "features": X[i].tolist(),
            "label": int(y[i]),
        }
        for i in range(len(X))
    ]

    return create_sample_dataset(
        samples=samples,
        input_schema={"features": "tensor"},
        output_schema={"label": "binary"},
        dataset_name=name,
    )


def run_experiment(
    dataset_name: str,
    seed: int,
    n_estimators: int,
) -> list[dict]:
    """Evaluate five calibration configurations."""

    X, y = load_data(dataset_name, seed)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=seed,
        stratify=y,
    )

    train_dataset = make_dataset(
        X_train,
        y_train,
        f"{dataset_name}_train_{seed}",
    )

    test_dataset = make_dataset(
        X_test,
        y_test,
        f"{dataset_name}_test_{seed}",
    )

    train_loader = get_dataloader(
        train_dataset,
        batch_size=256,
        shuffle=False,
    )

    test_loader = get_dataloader(
        test_dataset,
        batch_size=256,
        shuffle=False,
    )

    results = []

    for name, calibration, use_weights in CONFIGURATIONS:
        start = time.perf_counter()

        model = CaliForest(
            dataset=train_dataset,
            n_estimators=n_estimators,
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=1,
            calibration=calibration,
            use_weights=use_weights,
            alpha0=100.0,
            random_state=seed,
        )

        model.fit(train_loader)

        fit_seconds = time.perf_counter() - start

        predictions = []
        labels = []

        for batch in test_loader:
            probs = model.predict_proba_numpy(**batch)
            predictions.append(probs.reshape(-1))
            labels.append(batch["label"].detach().cpu().numpy().reshape(-1))

        y_prob = np.concatenate(predictions)
        y_true = np.concatenate(labels)

        auroc = roc_auc_score(y_true, y_prob)
        brier = brier_score_loss(y_true, y_prob)

        result = {
            "dataset": dataset_name,
            "seed": seed,
            "model": name,
            "calibration": calibration,
            "use_weights": use_weights,
            "n_estimators": n_estimators,
            "train_size": len(y_train),
            "test_size": len(y_test),
            "auroc": float(auroc),
            "brier": float(brier),
            "fit_seconds": fit_seconds,
        }

        results.append(result)

        print(
            f"{dataset_name} | Seed {seed} | {name:10s} | "
            f"AUROC: {auroc:.5f} | "
            f"Brier: {brier:.5f} | "
            f"Time: {fit_seconds:.2f}s",
            flush=True,
        )

    return results


def main() -> None:
    """Run experiments and save evaluation results."""

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--dataset",
        choices=["breast_cancer", "hastie"],
        default="breast_cancer",
    )

    parser.add_argument(
        "--seeds",
        type=int,
        default=10,
    )

    parser.add_argument(
        "--trees",
        type=int,
        default=300,
    )

    args = parser.parse_args()

    if args.seeds < 1 or args.trees < 1:
        parser.error("--seeds and --trees must be positive")

    output_dir = Path("califorest_results")
    output_dir.mkdir(exist_ok=True)

    results = []

    for seed in range(args.seeds):
        results.extend(
            run_experiment(
                args.dataset,
                seed,
                args.trees,
            )
        )

        pd.DataFrame(results).to_csv(
            output_dir / f"{args.dataset}_results.csv",
            index=False,
        )

    df = pd.DataFrame(results)

    summary = df.groupby("model")[["auroc", "brier", "fit_seconds"]].agg(
        ["mean", "std"]
    )

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(summary.round(5).to_string())

    summary.to_csv(output_dir / f"{args.dataset}_summary.csv")

    print(f"\nResults saved to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
