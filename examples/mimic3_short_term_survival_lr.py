# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Observation window ablation using PyHealth logistic regression.

"""Observation-window ablation for MIMIC-III short-term survival.

Uses the existing PyHealth LogisticRegression model to compare
12-, 24-, and 48-hour observation windows on a matched cohort.

All preprocessing statistics are estimated from training data.
Only aggregate experimental results are exported.
"""

import argparse
import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from examples.short_term_survival_experiment import (
    calculate_gaps,
    evaluate_groups,
    load_lab_mapping,
    safe_auc,
    split_patients,
)
from examples.short_term_survival_synthetic import (
    load_synthetic_cohorts,
)
from pyhealth.datasets import (
    MIMIC3Dataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import LogisticRegression
from pyhealth.tasks import ShortTermSurvivalMIMIC3

WINDOWS = (12, 24, 48)


def set_seed(seed):
    """Set reproducible random seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_cohorts(args):
    """Construct samples for each observation window."""
    mapping = load_lab_mapping(
        args.mapping_file,
        args.data_dir,
    )

    dataset = MIMIC3Dataset(
        root=str(args.data_dir),
        tables=["labevents"],
        dataset_name=("survival_dev" if args.dev else "survival_full"),
        cache_dir=str(args.cache_dir),
        dev=args.dev,
        num_workers=1,
    )

    cohorts = {}
    feature_names = None

    for hours in WINDOWS:
        print(
            f"\nConstructing {hours}h cohort",
            flush=True,
        )

        task = ShortTermSurvivalMIMIC3(
            lab_mapping=mapping,
            observation_hours=hours,
            prediction_days=7,
            observation_anchor=args.anchor,
            admission_selection="last",
        )

        sample_dataset = dataset.set_task(
            task,
            num_workers=1,
        )

        samples = {}

        for i in range(len(sample_dataset)):
            sample = sample_dataset[i]

            patient_id = str(sample["patient_id"])
            admission_id = str(sample["hadm_id"])

            key = (patient_id, admission_id)

            if key in samples:
                raise ValueError("Duplicate patient-admission sample.")

            samples[key] = sample

        cohorts[hours] = samples

        current_features = list(task.feature_names)

        if feature_names is None:
            feature_names = current_features
        elif feature_names != current_features:
            raise ValueError("Feature definitions differ across windows.")

        print(
            f"{hours}h eligible cohort: {len(samples)}",
            flush=True,
        )

    common = set.intersection(*(set(cohorts[h]) for h in WINDOWS))

    keys = sorted(common)

    if not keys:
        raise ValueError("No common eligible patients.")

    if len({key[0] for key in keys}) != len(keys):
        raise ValueError("Expected one admission per matched patient.")

    print(
        "\nMatched cohort:",
        len(keys),
        "patients",
        flush=True,
    )

    return cohorts, keys, feature_names


def extract_arrays(samples, keys):
    """Extract aligned clinical vectors and outcomes."""
    X = np.asarray(
        [samples[key]["lab_values"] for key in keys],
        dtype=float,
    )

    X[~np.isfinite(X)] = np.nan

    y = np.asarray(
        [int(samples[key]["label"]) for key in keys],
        dtype=int,
    )

    return X, y


def extract_groups(samples, keys):
    """Construct demographic groups for fairness metrics."""
    ethnicity = pd.Series([samples[key]["ethnicity"] for key in keys])

    gender = pd.Series([samples[key]["gender"] for key in keys])

    insurance = pd.Series([samples[key]["insurance"] for key in keys])

    return pd.DataFrame(
        {
            "Black": (
                ethnicity.fillna("").str.upper().str.contains("BLACK", regex=False)
            ),
            "Male": (gender.fillna("").str.upper().eq("M")),
            "Private": (insurance.fillna("").str.upper().eq("PRIVATE")),
        }
    )


def preprocess_features(X, train_indices, feature_mask):
    """Apply training-only median imputation and scaling."""
    X = X[:, feature_mask].copy()

    medians = np.nanmedian(
        X[train_indices],
        axis=0,
    )

    if not np.isfinite(medians).all():
        raise ValueError("Selected feature missing entirely in training.")

    completed = np.where(
        np.isnan(X),
        medians,
        X,
    )

    scaler = StandardScaler()

    scaler.fit(completed[train_indices])

    Z = scaler.transform(completed)

    if not np.isfinite(Z).all():
        raise ValueError("Nonfinite preprocessed feature values.")

    return Z.astype(np.float32)


def build_sample_dataset(X, y, indices, name):
    """Create model-compatible PyHealth sample datasets."""
    samples = [
        {
            "patient_id": f"sample-{i}",
            "visit_id": f"visit-{i}",
            "lab_values": X[i].tolist(),
            "label": int(y[i]),
        }
        for i in indices
    ]

    return create_sample_dataset(
        samples=samples,
        input_schema={
            "lab_values": "tensor",
        },
        output_schema={
            "label": "binary",
        },
        dataset_name=name,
    )


def predict_model(model, dataloader):
    """Generate probabilities using the PyHealth model."""
    model.eval()

    probabilities = []
    labels = []

    with torch.no_grad():
        for batch in dataloader:
            result = model(**batch)

            probabilities.append(result["y_prob"].detach().cpu().numpy().reshape(-1))

            labels.append(result["y_true"].detach().cpu().numpy().reshape(-1))

    return (
        np.concatenate(probabilities),
        np.concatenate(labels).astype(int),
    )


def fit_pyhealth_model(
    X,
    y,
    train,
    validation,
    test,
    args,
):
    """Train the existing PyHealth LogisticRegression model."""
    set_seed(args.seed)

    if np.unique(y[train]).size < 2:
        raise ValueError("Training partition must contain both classes.")

    if np.unique(y[validation]).size < 2:
        raise ValueError("Validation partition must contain both classes.")

    train_dataset = build_sample_dataset(
        X,
        y,
        train,
        "survival_ablation_train",
    )

    validation_dataset = build_sample_dataset(
        X,
        y,
        validation,
        "survival_ablation_validation",
    )

    test_dataset = build_sample_dataset(
        X,
        y,
        test,
        "survival_ablation_test",
    )

    train_loader = get_dataloader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
    )

    validation_loader = get_dataloader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    test_loader = get_dataloader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
    )

    model = LogisticRegression(
        dataset=train_dataset,
        embedding_dim=32,
    )

    model = model.to("cpu")

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )

    best_auc = -np.inf
    best_state = None
    best_epoch = None

    for epoch in range(1, args.epochs + 1):
        model.train()

        total_loss = 0.0
        total_samples = 0

        for batch in train_loader:
            optimizer.zero_grad()

            result = model(**batch)

            loss = result["loss"]

            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss.")

            loss.backward()
            optimizer.step()

            batch_size = result["y_true"].shape[0]

            total_loss += float(loss.item()) * batch_size

            total_samples += batch_size

        val_prob, val_true = predict_model(
            model,
            validation_loader,
        )

        np.testing.assert_array_equal(
            val_true,
            y[validation],
        )

        val_auc = safe_auc(
            val_true,
            val_prob,
        )

        if np.isfinite(val_auc) and val_auc > best_auc:
            best_auc = val_auc
            best_epoch = epoch

            best_state = copy.deepcopy(model.state_dict())

        print(
            f"  Epoch {epoch:02d}/{args.epochs}: "
            f"loss={total_loss / total_samples:.4f}, "
            f"val_auc={val_auc:.4f}",
            flush=True,
        )

    if best_state is None:
        raise ValueError("No valid model checkpoint selected.")

    model.load_state_dict(best_state)

    probabilities, labels = predict_model(
        model,
        test_loader,
    )

    np.testing.assert_array_equal(
        labels,
        y[test],
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite model predictions.")

    return probabilities, best_epoch, best_auc


def run_ablation(args):
    """Run matched-cohort observation-window ablation."""
    start_time = time.perf_counter()

    set_seed(args.seed)
    torch.set_num_threads(args.threads)

    if args.synthetic:
        print("Running with fully synthetic patients. No clinical data required.")

        cohorts, keys, feature_names = load_synthetic_cohorts(
            n_patients=args.synthetic_patients,
            seed=args.seed,
            anchor=args.anchor,
        )
    else:
        cohorts, keys, feature_names = load_cohorts(args)

    arrays = {
        hours: extract_arrays(
            cohorts[hours],
            keys,
        )
        for hours in WINDOWS
    }

    # Use one reference partition for all three windows.
    reference_y = arrays[24][1]

    train, validation, internal, external = split_patients(
        reference_y,
        args.seed,
    )

    test = np.sort(np.concatenate([internal, external]))

    print("\nMatched patient partitions:")

    print("Training:", len(train))
    print("Validation:", len(validation))
    print("Internal test:", len(internal))
    print("External test:", len(external))
    print("Combined test:", len(test))

    # Retain the same clinical features in every model.
    # Each feature must be observed at least once in
    # the training partition of every window.
    feature_mask = np.logical_and.reduce(
        [np.isfinite(arrays[hours][0][train]).any(axis=0) for hours in WINDOWS]
    )

    if not feature_mask.any():
        raise ValueError("No common observed training features.")

    print(
        "\nCommon model features:",
        int(feature_mask.sum()),
    )

    print(
        "Excluded features:",
        [
            name
            for name, keep in zip(
                feature_names,
                feature_mask,
            )
            if not keep
        ],
    )

    overall_rows = []
    subgroup_rows = []

    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    for hours in WINDOWS:
        window_start = time.perf_counter()

        X, y = arrays[hours]

        groups = extract_groups(
            cohorts[hours],
            keys,
        )

        strategy = f"window_{hours}h"

        print("\n" + "=" * 60)
        print(f"OBSERVATION WINDOW: {hours} HOURS")
        print("=" * 60)

        print("Matched patients:", len(y))
        print("Mortality cases:", int(y.sum()))

        print(
            "Missingness:",
            f"{np.isnan(X).mean():.2%}",
        )

        print(
            "Labels differing from 24h:",
            int((y != reference_y).sum()),
        )

        print(
            "Training deaths:",
            int(y[train].sum()),
        )

        print(
            "Validation deaths:",
            int(y[validation].sum()),
        )

        print(
            "Test deaths:",
            int(y[test].sum()),
        )

        Z = preprocess_features(
            X,
            train,
            feature_mask,
        )

        probabilities, best_epoch, val_auc = fit_pyhealth_model(
            Z,
            y,
            train,
            validation,
            test,
            args,
        )

        subgroup_metrics = evaluate_groups(
            y[test],
            probabilities,
            groups.iloc[test],
            strategy,
        )

        subgroup_rows.extend(subgroup_metrics)

        overall_metrics = next(
            row for row in subgroup_metrics if row["attribute"] == "Overall"
        )

        overall_rows.append(
            {
                "observation_hours": hours,
                "observation_anchor": args.anchor,
                "prediction_days": 7,
                "model": "PyHealth LogisticRegression",
                "imputation": "median",
                "eligible_patients": len(cohorts[hours]),
                "matched_patients": len(keys),
                "training_patients": len(train),
                "validation_patients": len(validation),
                "test_patients": len(test),
                "mortality_cases": int(y.sum()),
                "test_deaths": int(y[test].sum()),
                "candidate_features": X.shape[1],
                "model_features": int(feature_mask.sum()),
                "missingness": float(np.isnan(X).mean()),
                "changed_labels_vs_24h": int((y != reference_y).sum()),
                "best_epoch": best_epoch,
                "validation_auc": val_auc,
                "test_auc": overall_metrics["auc"],
                "test_fnr": overall_metrics["fnr"],
                "test_fpr": overall_metrics["fpr"],
                "test_brier": overall_metrics["brier"],
                "runtime_seconds": (time.perf_counter() - window_start),
            }
        )

        overall = pd.DataFrame(overall_rows)

        subgroups = pd.DataFrame(subgroup_rows)

        gaps = calculate_gaps(subgroups)

        overall.to_csv(
            args.output_dir / "ablation_overall.csv",
            index=False,
        )

        subgroups.to_csv(
            args.output_dir / "ablation_subgroups.csv",
            index=False,
        )

        gaps.to_csv(
            args.output_dir / "ablation_fairness_gaps.csv",
            index=False,
        )

        print(
            f"\n{hours}h test AUC:",
            f"{overall_metrics['auc']:.4f}",
        )

        print(
            f"{hours}h test FNR:",
            f"{overall_metrics['fnr']:.4f}",
        )

    print("\n" + "=" * 60)
    print("FINAL ABLATION RESULTS")
    print("=" * 60)

    columns = [
        "observation_hours",
        "matched_patients",
        "test_deaths",
        "missingness",
        "best_epoch",
        "test_auc",
        "test_fnr",
        "test_brier",
    ]

    print(overall[columns].round(4).to_string(index=False))

    print("\nResults:", args.output_dir)

    print(
        "Total runtime:",
        f"{time.perf_counter() - start_time:.2f} seconds",
    )

    print("\n[OK] PyHealth ablation complete")


def parse_args():
    """Parse ablation experiment options."""
    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--data-dir",
        type=Path,
    )

    parser.add_argument(
        "--mapping-file",
        type=Path,
    )

    parser.add_argument(
        "--cache-dir",
        type=Path,
    )

    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run without protected clinical data.",
    )

    parser.add_argument(
        "--synthetic-patients",
        type=int,
        default=200,
        help="Number of artificial demonstration patients.",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--dev",
        action="store_true",
    )

    parser.add_argument(
        "--anchor",
        choices=["hospital", "icu"],
        default="hospital",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.001,
    )

    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )

    args = parser.parse_args()

    if args.synthetic and args.dev:
        parser.error("--synthetic and --dev cannot be combined.")

    if not args.synthetic:
        required = {
            "--data-dir": args.data_dir,
            "--mapping-file": args.mapping_file,
            "--cache-dir": args.cache_dir,
        }

        missing = [name for name, value in required.items() if value is None]

        if missing:
            parser.error("Real-data mode requires: " + ", ".join(missing))

    return args


if __name__ == "__main__":
    run_ablation(parse_args())
