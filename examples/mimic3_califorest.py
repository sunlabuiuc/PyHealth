"""Evaluate CaliForest on MIMIC-III in-hospital mortality prediction.

Contributors:
    Johnathan Doan (jdoan39)
    Jaehee Min (jmin48)

Reference:
    Park, Y., and Ho, J. C. (2020).
    CaliForest: Calibrated Random Forest for Health Data.
    https://joyceho.github.io/assets/pdf/paper/park-chil20.pdf

Compares uncalibrated random forest with weighted and
unweighted isotonic and logistic calibration.
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from pyhealth.datasets import (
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


def make_dataset(X: np.ndarray, y: np.ndarray, name: str):
    """Create a PyHealth dataset for binary classification.

    Args:
        X: Input feature matrix.
        y: Binary mortality labels.
        name: Dataset name.

    Returns:
        A PyHealth sample dataset.

    Examples:
        >>> dataset = make_dataset(
        ...     np.array([[1.0], [2.0]]),
        ...     np.array([0, 1]),
        ...     "example",
        ... )
    """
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


def main() -> None:
    """Run the MIMIC-III mortality calibration benchmark.

    Examples:
        >>> main() # doctest: +SKIP
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--trees", type=int, default=100)
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument(
        "--input", type=Path, default=Path("data/processed/mortality_features.csv")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    output = args.output_dir / f"trees_{args.trees}"
    output.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input)

    X = df.drop(columns=["mortality"])
    y = df["mortality"].to_numpy(dtype=int)

    X = X.replace([np.inf, -np.inf], np.nan)

    assert set(np.unique(y)) == {0, 1}

    print("Dataset size:", len(df))
    print("Features:", X.shape[1])
    print("Mortality rate:", y.mean())

    results = []

    for seed in range(args.seeds):
        print(f"\nRunning seed {seed}", flush=True)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=seed,
            stratify=y,
        )

        # Fit preprocessing on training data only.
        imputer = SimpleImputer(
            strategy="median",
            keep_empty_features=True,
        )

        X_train = imputer.fit_transform(X_train)
        X_test = imputer.transform(X_test)

        X_train = X_train.astype(np.float32)
        X_test = X_test.astype(np.float32)

        assert np.isfinite(X_train).all()
        assert np.isfinite(X_test).all()

        print("Training samples:", len(y_train))
        print("Testing samples:", len(y_test))

        train_dataset = make_dataset(X_train, y_train, f"train-{seed}")

        test_dataset = make_dataset(X_test, y_test, f"test-{seed}")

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

        fig, ax = plt.subplots(figsize=(8, 6))

        ax.plot(
            [0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration"
        )

        for name, calibration, weights in CONFIGURATIONS:
            print(f"\nTraining {name}...", flush=True)

            start = time.perf_counter()

            model = CaliForest(
                dataset=train_dataset,
                n_estimators=args.trees,
                max_depth=10,
                min_samples_split=3,
                min_samples_leaf=1,
                calibration=calibration,
                use_weights=weights,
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

            results.append(
                {
                    "dataset": "MIMIC-III",
                    "seed": seed,
                    "model": name,
                    "trees": args.trees,
                    "auroc": auroc,
                    "brier": brier,
                    "fit_seconds": fit_seconds,
                    "train_size": len(y_train),
                    "test_size": len(y_test),
                }
            )

            print(
                f"{name} | "
                f"AUROC: {auroc:.5f} | "
                f"Brier: {brier:.5f} | "
                f"Time: {fit_seconds:.2f}s",
                flush=True,
            )

            # Save after each model.
            pd.DataFrame(results).to_csv(output / "mimic_results.csv", index=False)

            observed, predicted = calibration_curve(
                y_true,
                y_prob,
                n_bins=10,
                strategy="quantile",
            )

            ax.plot(predicted, observed, marker="o", label=name)

        ax.set_xlabel("Mean predicted probability")
        ax.set_ylabel("Observed mortality rate")
        ax.set_title(
            f"MIMIC-III Mortality Calibration ({args.trees} trees, seed {seed})"
        )
        ax.legend()
        ax.grid(alpha=0.2)

        fig.tight_layout()

        fig.savefig(output / f"calibration_seed_{seed}.png", dpi=300)

        plt.close(fig)

    results_df = pd.DataFrame(results)

    summary = results_df.groupby("model")[["auroc", "brier", "fit_seconds"]].agg(
        ["mean", "std"]
    )

    summary.to_csv(output / "mimic_summary.csv")

    print("\nFINAL RESULTS")
    print(summary.round(5).to_string())
    print("\nResults saved to:", output)


if __name__ == "__main__":
    main()
