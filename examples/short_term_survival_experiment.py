"""Reproduce short-term mortality and clinical missingness experiments.
Inspired by Jeanselme et al. (2022), Imputation Strategies Under
Clinical Presence: Impact on Algorithmic Fairness.
Original implementation:
https://github.com/Jeanselme/ClinicalPresenceFairness
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from short_term_survival_imputation import (
    STRATEGIES,
    get_observed_feature_mask,
    multiple_imputations,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from pyhealth.datasets import MIMIC3Dataset
from pyhealth.tasks import ShortTermSurvivalMIMIC3

# Same as paper for grids
C_VALUES = (0.01, 0.1, 1.0, 10.0)
PUBLISHED_AUC = {
    "mean": np.nan,
    "median": 0.748,
    "mice": 0.742,
    "group_mice": 0.738,
    "group_mice_missing": 0.786,
}


def load_lab_mapping(
    mapping_file: Path,
    data_dir: Path,
) -> dict[str, str]:
    """Load standardized laboratory feature mappings."""
    mapping = pd.read_csv(
        mapping_file,
        dtype={"ITEMID": "Int64"},
    )

    selected = mapping.loc[
        mapping["LEVEL2"].fillna("").str.strip().ne("")
        & pd.to_numeric(mapping["COUNT"], errors="coerce").gt(0)
        & mapping["STATUS"].eq("ready")
    ].copy()
    lab_file = data_dir / "D_LABITEMS.csv.gz"
    if not lab_file.exists():
        lab_file = data_dir / "D_LABITEMS.csv"
    lab_items = pd.read_csv(
        lab_file,
        usecols=["ITEMID"],
        dtype={"ITEMID": "Int64"},
    )
    selected = selected.loc[selected["ITEMID"].isin(lab_items["ITEMID"])].copy()
    selected = selected.dropna(subset=["ITEMID", "LEVEL1"])
    selected["LEVEL1"] = selected["LEVEL1"].astype(str).str.strip()
    selected = selected.loc[selected["LEVEL1"].ne("")]
    conflicts = selected.groupby("ITEMID")["LEVEL1"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Conflicting laboratory mappings.")
    selected = selected.drop_duplicates(subset=["ITEMID"])
    return {
        str(int(row.ITEMID)): row.LEVEL1 for row in selected.itertuples(index=False)
    }


def load_samples(args):
    """Construct and retrieve samples through PyHealth."""
    lab_mapping = load_lab_mapping(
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
    task = ShortTermSurvivalMIMIC3(
        lab_mapping=lab_mapping,
        observation_anchor=args.anchor,
        observation_hours=args.hours,
        prediction_days=7,
        admission_selection="last",
    )
    sample_dataset = dataset.set_task(
        task,
        num_workers=1,
    )
    samples = [sample_dataset[i] for i in range(len(sample_dataset))]
    samples.sort(key=lambda row: str(row["patient_id"]))
    patient_ids = [str(sample["patient_id"]) for sample in samples]
    if len(set(patient_ids)) != len(patient_ids):
        raise ValueError("Expected one sample per patient.")
    X = np.asarray(
        [sample["lab_values"] for sample in samples],
        dtype=float,
    )
    y = np.asarray(
        [int(sample["label"]) for sample in samples],
        dtype=int,
    )
    demographics = pd.DataFrame(
        {
            "ethnicity": [sample["ethnicity"] for sample in samples],
            "gender": [sample["gender"] for sample in samples],
            "insurance": [sample["insurance"] for sample in samples],
        }
    )

    # Binary group definitions used in the released notebook.
    groups = pd.DataFrame(
        {
            "Black": (
                demographics["ethnicity"]
                .fillna("")
                .str.upper()
                .str.contains("BLACK", regex=False)
            ),
            "Male": (demographics["gender"].fillna("").str.upper().eq("M")),
            "Private": (demographics["insurance"].fillna("").str.upper().eq("PRIVATE")),
        }
    )
    return X, y, groups, task.feature_names


def split_patients(
    y: np.ndarray,
    seed: int,
):
    """Create disjoint 80/10/10 patient-level partitions.Same as paper for reproducibility."""
    indices = np.arange(len(y))

    train, heldout = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    validation, test = train_test_split(
        heldout,
        test_size=0.5,
        random_state=seed,
        stratify=y[heldout],
    )
    assert not np.intersect1d(train, validation).size
    assert not np.intersect1d(train, test).size
    assert not np.intersect1d(validation, test).size

    return train, validation, test


def safe_auc(
    y: np.ndarray,
    probabilities: np.ndarray,
) -> float:
    """Return NaN when ROC-AUC is undefined."""
    if len(y) == 0 or np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score(y, probabilities))


def fit_strategy(
    X,
    y,
    groups,
    train,
    validation,
    test,
    strategy,
    args,
):
    """Train one or multiple models and average predictions."""
    validation_predictions = {c: [] for c in C_VALUES}
    test_predictions = {c: [] for c in C_VALUES}
    group_matrix = groups.to_numpy(dtype=float)
    draws = multiple_imputations(
        X=X,
        train_indices=train,
        strategy=strategy,
        groups=group_matrix,
        n_imputations=args.imputations,
        max_iter=args.iterations,
        seed=args.seed,
    )
    for draw_number, completed in enumerate(draws, start=1):
        if not np.isfinite(completed).all():
            raise ValueError(f"Invalid completed matrix: {strategy}")
        # Fit scaling parameters on training patients only.
        scaler = StandardScaler()
        scaler.fit(completed[train])
        Z = scaler.transform(completed)
        for c in C_VALUES:
            model = LogisticRegression(
                C=c,
                solver="sag",
                max_iter=1000,
                random_state=args.seed,
            )
            model.fit(
                Z[train],
                y[train],
            )
            validation_predictions[c].append(model.predict_proba(Z[validation])[:, 1])
            test_predictions[c].append(model.predict_proba(Z[test])[:, 1])
        print(
            f"  Completed imputation draw {draw_number}",
            flush=True,
        )

    validation_auc = {
        c: safe_auc(
            y[validation],
            np.mean(
                validation_predictions[c],
                axis=0,
            ),
        )
        for c in C_VALUES
    }
    best_c = max(
        C_VALUES,
        key=lambda c: validation_auc[c],
    )
    probabilities = np.mean(
        test_predictions[best_c],
        axis=0,
    )
    return (
        probabilities,
        best_c,
        validation_auc[best_c],
    )


def prioritize(
    probabilities: np.ndarray,
    fraction: float = 0.3,
) -> np.ndarray:
    """Select the highest-risk fraction of the population."""
    selected = np.zeros(
        len(probabilities),
        dtype=bool,
    )
    count = int(np.ceil(len(probabilities) * fraction))
    order = np.argsort(
        -probabilities,
        kind="stable",
    )
    selected[order[:count]] = True
    return selected


def calculate_metrics(
    y: np.ndarray,
    probabilities: np.ndarray,
    selected: np.ndarray,
    mask: np.ndarray,
) -> dict:
    """Calculate performance and prioritization metrics."""
    labels = y[mask]
    scores = probabilities[mask]
    decisions = selected[mask]

    positives = labels == 1

    fnr = float((~decisions[positives]).mean()) if positives.any() else float("nan")
    return {
        "n": int(mask.sum()),
        "deaths": int(positives.sum()),
        "fnr": fnr,
        "auc": safe_auc(labels, scores),
        "prioritization_rate": (
            float(decisions.mean()) if len(decisions) else float("nan")
        ),
    }


def evaluate_groups(
    y,
    probabilities,
    groups,
    strategy,
):
    """Evaluate overall and subgroup performance."""
    selected = prioritize(probabilities)
    rows = []
    overall = calculate_metrics(
        y,
        probabilities,
        selected,
        np.ones(len(y), dtype=bool),
    )
    rows.append(
        {
            "strategy": strategy,
            "attribute": "Overall",
            "group": "All",
            **overall,
        }
    )

    definitions = [
        ("Ethnicity", "Black", "Non-Black"),
        ("Gender", "Male", "Female"),
        ("Insurance", "Private", "Non-private"),
    ]
    for attribute, positive, negative in definitions:
        membership = groups[positive].to_numpy(dtype=bool)

        for name, mask in (
            (positive, membership),
            (negative, ~membership),
        ):
            metrics = calculate_metrics(
                y,
                probabilities,
                selected,
                mask,
            )

            rows.append(
                {
                    "strategy": strategy,
                    "attribute": attribute,
                    "group": name,
                    **metrics,
                }
            )

    return rows


def bootstrap_metrics(
    y,
    probabilities,
    groups,
    strategy,
    repetitions,
    seed,
):
    """Estimate percentile intervals using patient resampling."""
    if repetitions <= 0:
        return []

    rng = np.random.default_rng(seed)
    records = []

    for _ in range(repetitions):
        indices = rng.integers(
            0,
            len(y),
            size=len(y),
        )

        records.extend(
            evaluate_groups(
                y[indices],
                probabilities[indices],
                groups.iloc[indices],
                strategy,
            )
        )

    frame = pd.DataFrame(records)
    intervals = []
    for keys, subset in frame.groupby(
        ["strategy", "attribute", "group"],
        sort=False,
    ):
        for metric in (
            "auc",
            "fnr",
            "prioritization_rate",
        ):
            values = subset[metric].dropna().to_numpy()

            if len(values):
                lower, upper = np.percentile(
                    values,
                    [2.5, 97.5],
                )
            else:
                lower = upper = np.nan

            intervals.append(
                {
                    "strategy": keys[0],
                    "attribute": keys[1],
                    "group": keys[2],
                    "metric": metric,
                    "lower_95": lower,
                    "upper_95": upper,
                    "valid_bootstraps": len(values),
                }
            )
    return intervals


def calculate_gaps(metrics: pd.DataFrame):
    """Compute signed subgroup differences."""
    comparisons = [
        ("Ethnicity", "Black", "Non-Black"),
        ("Gender", "Female", "Male"),
        ("Insurance", "Non-private", "Private"),
    ]
    rows = []
    for strategy, subset in metrics.groupby(
        "strategy",
        sort=False,
    ):
        for attribute, target, reference in comparisons:
            target_row = subset.loc[
                (subset["attribute"] == attribute) & (subset["group"] == target)
            ].iloc[0]

            reference_row = subset.loc[
                (subset["attribute"] == attribute) & (subset["group"] == reference)
            ].iloc[0]

            rows.append(
                {
                    "strategy": strategy,
                    "attribute": attribute,
                    "target": target,
                    "reference": reference,
                    "auc_gap": (target_row["auc"] - reference_row["auc"]),
                    "fnr_gap": (target_row["fnr"] - reference_row["fnr"]),
                    "prioritization_gap": (
                        target_row["prioritization_rate"]
                        - reference_row["prioritization_rate"]
                    ),
                }
            )

    return pd.DataFrame(rows)


def run_experiment(args):
    """Execute the complete reproduction pipeline."""
    start_time = time.perf_counter()
    X, y, groups, feature_names = load_samples(args)
    print("\n" + "=" * 60)
    print("SHORT-TERM SURVIVAL EXPERIMENT")
    print("=" * 60)
    print("Development mode:", args.dev)
    print("Observation anchor:", args.anchor)
    print("Observation hours:", args.hours)
    print("Patients:", len(y))
    print("Candidate features:", X.shape[1])
    print("Mortality cases:", int(y.sum()))
    print("Mortality rate:", f"{y.mean():.2%}")
    print("Missingness:", f"{np.isnan(X).mean():.2%}")
    train, validation, test = split_patients(
        y,
        args.seed,
    )
    print("\nPatient partitions:")
    for name, indices in (
        ("Training", train),
        ("Validation", validation),
        ("Test", test),
    ):
        print(f"{name}: {len(indices)} patients, {int(y[indices].sum())} deaths")
    keep = get_observed_feature_mask(
        X,
        train,
    )
    print("\nUsable training features:", int(keep.sum()))
    print(
        "Excluded features:",
        [name for name, usable in zip(feature_names, keep) if not usable],
    )

    overall_rows = []
    subgroup_rows = []
    bootstrap_rows = []

    # Limit BLAS threads to avoid excessive thread overhead.
    with threadpool_limits(limits=args.threads):
        for strategy in args.strategies:
            strategy_start = time.perf_counter()
            print("\n" + "-" * 60)
            print("Strategy:", strategy, flush=True)
            probabilities, best_c, val_auc = fit_strategy(
                X,
                y,
                groups,
                train,
                validation,
                test,
                strategy,
                args,
            )
            test_auc = safe_auc(
                y[test],
                probabilities,
            )
            overall_rows.append(
                {
                    "strategy": strategy,
                    "best_c": best_c,
                    "validation_auc": val_auc,
                    "test_auc": test_auc,
                    "published_auc": (PUBLISHED_AUC[strategy]),
                    "auc_difference": (test_auc - PUBLISHED_AUC[strategy]),
                    "runtime_seconds": (time.perf_counter() - strategy_start),
                }
            )
            subgroup_rows.extend(
                evaluate_groups(
                    y[test],
                    probabilities,
                    groups.iloc[test],
                    strategy,
                )
            )
            bootstrap_rows.extend(
                bootstrap_metrics(
                    y[test],
                    probabilities,
                    groups.iloc[test],
                    strategy,
                    args.bootstrap,
                    args.seed,
                )
            )
            print("Best C:", best_c)
            print("Validation AUC:", f"{val_auc:.4f}")
            print("Test AUC:", f"{test_auc:.4f}")

    overall = pd.DataFrame(overall_rows)
    subgroups = pd.DataFrame(subgroup_rows)
    gaps = calculate_gaps(subgroups)
    args.output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    overall.to_csv(
        args.output_dir / "overall_results.csv",
        index=False,
    )
    subgroups.to_csv(
        args.output_dir / "subgroup_results.csv",
        index=False,
    )
    gaps.to_csv(
        args.output_dir / "fairness_gaps.csv",
        index=False,
    )
    if bootstrap_rows:
        pd.DataFrame(bootstrap_rows).to_csv(
            args.output_dir / "bootstrap_intervals.csv",
            index=False,
        )
    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)
    print(overall.round(4).to_string(index=False))
    print("\nFAIRNESS GAPS")
    print(gaps.round(4).to_string(index=False))
    print("\nResults saved to:", args.output_dir)

    print(
        "Total runtime:",
        f"{time.perf_counter() - start_time:.2f} seconds",
    )
    print("\n[OK] Experiment complete")


def parse_args():
    """Parse command-line experiment configuration."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--mapping-file",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        required=True,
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
        "--hours",
        type=int,
        default=24,
    )
    parser.add_argument(
        "--imputations",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=10,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=100,
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--strategies",
        nargs="+",
        choices=STRATEGIES,
        default=list(STRATEGIES),
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
