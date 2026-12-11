"""
Example: temporal drift analysis for five acute ICD-10-CM outcomes using
a custom PyHealth MIMIC-IV task.

The example compares:
    Historical cohort: MIMIC-IV anchor_year_group == "2017 - 2019"
    Current cohort:    MIMIC-IV anchor_year_group == "2020 - 2022"

For each outcome, an independently trained historical model and current model
are evaluated on the same patient-disjoint held-out subset of the current cohort.

Requirements:
    - PyHealth 2.1.0
    - MIMIC-IV 3.1 files available locally (PhysioNet access required)
    - PyHealth with TemporalClinicalOutcomePredictionMIMIC4 installed

Run with --smoke-test for a synthetic, one-epoch integration check.
The AKI extension compares 30-, 60-, and 90-day prediction horizons.
Use --extension-only to run just that analysis.
Patient assignments are fixed across horizons; eligible samples may differ.
Extension p-values are adjusted separately and are exploratory.
Run with --mimic-root /path/to/mimiciv for the full experiment.

Set MIMIC_IV_ROOT to the directory containing the MIMIC-IV "hosp" directory.
For example:
    MIMIC_IV_ROOT=/path/to/mimiciv

PatientSplit is applied separately within each anchor-year cohort.
The one-sided patient-cluster permutation tests are exploratory; BH adjustment
is applied separately to the five overall tests and all subgroup tests.
Both models use a shared vocabulary fitted on both training cohorts, so this
is a retrospective comparison rather than a strictly prospective deployment.
Subgroup analysis uses only gender and anchor age from the patients table.

This is an example script, not a claim that MIMIC-IV anchor-year groups are
literal calendar-year admission dates. MIMIC-IV dates are shifted; the
anchor_year_group metadata is used for cohort assignment.
"""

from __future__ import annotations

import argparse
import os
import hashlib
import tempfile
from datetime import datetime, timedelta
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import log_loss

from pyhealth.datasets import MIMIC4Dataset, PatientSplit, Split, get_dataloader
from pyhealth.metrics import binary_metrics_fn
from pyhealth.models import LogisticRegression
from pyhealth.trainer import Trainer

# from pyhealth.tasks import TemporalClinicalOutcomePredictionMIMIC4
from pyhealth.tasks import TemporalClinicalOutcomePredictionMIMIC4


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PYHEALTH_VERSION = "2.1.0"

MIMIC_IV_ROOT = Path(os.environ.get("MIMIC_IV_ROOT", "./mimiciv"))
CACHE_DIR = Path(os.environ.get("PYHEALTH_CACHE_DIR", "./pyhealth_cache"))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_DIR", "./temporal_drift_results"))

HISTORICAL_COHORT = "2017 - 2019"
CURRENT_COHORT = "2020 - 2022"

# The five acute outcomes selected for this example.
OUTCOMES = {
    "N179": "Acute kidney injury",
    "J9601": "Acute respiratory failure with hypoxia",
    "J189": "Pneumonia",
    "N390": "Urinary tract infection",
    "E871": "Hypo-osmolality and hyponatremia",
}

ICD_VERSION = 10
LOOKBACK_DAYS = 30
PREDICTION_DAYS = 90
EXTENSION_HORIZONS = (30, 60, 90)
FEATURE_SET = "cond_proc"

RANDOM_SEED = 42
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 3
DEVICE = "cpu"

N_PERMUTATIONS = 2000

EHR_TABLES = [
    "patients",
    "admissions",
    "diagnoses_icd",
    "procedures_icd",
    
]


# ---------------------------------------------------------------------------
# Reproducibility and cohort metadata
# ---------------------------------------------------------------------------

def set_random_seeds(seed: int = RANDOM_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalize_patient_id(value: object) -> str:
    """Normalize PyHealth and pandas patient identifiers for matching."""
    return str(value).strip()


def load_patient_cohorts(patients_path: Path) -> Dict[str, str]:
    """Return patient_id -> anchor_year_group for eligible MIMIC-IV patients."""
    patients = pd.read_csv(
        patients_path,
        usecols=["subject_id", "anchor_year_group"],
    )
    patients = patients.drop_duplicates(subset="subject_id")

    patients["subject_id"] = patients["subject_id"].map(normalize_patient_id)
    return patients.set_index("subject_id")["anchor_year_group"].to_dict()


class TemporalCohortSplit(Split):
    """
    Six partitions (the combined training partition overlaps the two training partitions) for a historical/current comparison.

    Return order:
        0. Combined historical + current training samples (processor/model
           vocabulary fitting dataset)
        1. Historical training samples
        2. Historical validation samples
        3. Current training samples
        4. Current validation samples
        5. Current held-out test samples

    The historical test partition is intentionally unused. Both models are
    evaluated on the same held-out current-cohort patients.
    """

    def __init__(
        self,
        patient_cohorts: Dict[str, str],
        historical_cohort: str = HISTORICAL_COHORT,
        current_cohort: str = CURRENT_COHORT,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.patient_cohorts = patient_cohorts
        self.historical_cohort = historical_cohort
        self.current_cohort = current_cohort
        self.seed = seed
        self.cohort_hash = hashlib.sha256(repr(sorted(patient_cohorts.items())).encode()).hexdigest()

    def split_indices(self, patient_to_index):
        # Split the full cohort roster, not just patients with eligible samples.
        # Native PatientSplit therefore assigns patients consistently across tasks.
        def cohort_partitions(cohort):
            ids = sorted(pid for pid, group in self.patient_cohorts.items()
                         if group == cohort)
            roster = {pid: [i] for i, pid in enumerate(ids)}
            splitter = PatientSplit(ratios=(0.7, 0.1, 0.2), seed=self.seed)
            partitions = splitter.split_indices(roster)
            actual = {normalize_patient_id(pid): indices
                      for pid, indices in patient_to_index.items()}
            return [np.asarray(sorted(index for i in part
                                      for index in actual.get(ids[int(i)], [])),
                               dtype=np.int64)
                    for part in partitions]

        hist_train, hist_val, _ = cohort_partitions(self.historical_cohort)
        curr_train, curr_val, curr_test = cohort_partitions(self.current_cohort)
        combined = np.sort(np.concatenate([hist_train, curr_train]))
        return [combined, hist_train, hist_val, curr_train, curr_val, curr_test]

    def to_dict(self):
        return {
            "kind": "fixed_roster_temporal_cohort_patient_split",
            "ratios": [0.7, 0.1, 0.2],
            "historical_cohort": self.historical_cohort,
            "current_cohort": self.current_cohort,
            "seed": self.seed,
            "cohort_hash": self.cohort_hash,
        }


# ---------------------------------------------------------------------------
# Model training and evaluation
# ---------------------------------------------------------------------------

def train_cohort_model(
    model_dataset,
    train_dataset,
    validation_dataset,
):
    """Train one logistic-regression model on one cohort's training patients."""
    if len(train_dataset) == 0:
        raise ValueError("A cohort training partition contains no task samples.")
    if len(validation_dataset) == 0:
        raise ValueError("The validation partition is empty.")

    train_loader = get_dataloader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
    )
    validation_loader = get_dataloader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    model = LogisticRegression(
        dataset=model_dataset,
        embedding_dim=128,
    )
    for partition in (train_dataset, validation_dataset):
        labels = {int(torch.as_tensor(partition[i]["label"]).item()) for i in range(len(partition))}
        if labels != {0, 1}:
            raise ValueError("Training and validation each require both outcome classes.")

    trainer = Trainer(
        model=model,
        metrics=["roc_auc", "pr_auc", "f1", "precision", "recall"],
        device=DEVICE,
    )
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=validation_loader,
        epochs=EPOCHS,
        monitor="roc_auc",
        monitor_criterion="max",
        patience=EARLY_STOPPING_PATIENCE,
        optimizer_params={"lr": LEARNING_RATE},
    )

    return trainer


def predict(trainer, sample_dataset) -> Tuple[np.ndarray, np.ndarray]:
    """Return labels and positive-class probabilities in dataset order."""
    loader = get_dataloader(
        sample_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    y_true, y_prob, _ = trainer.inference(loader)
    return np.asarray(y_true).reshape(-1).astype(int), np.asarray(y_prob).reshape(-1)


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> Dict[str, float]:
    """Calculate binary metrics, returning NaN when a metric is undefined."""
    if len(y_true) == 0:
        return {"log_loss": np.nan, "AUROC": np.nan, "AUPRC": np.nan}

    clipped_probabilities = np.clip(probabilities, 1e-7, 1 - 1e-7)

    result = {
        "log_loss": log_loss(
            y_true,
            clipped_probabilities,
            labels=[0, 1],
        ),
        "AUROC": np.nan,
        "AUPRC": np.nan,
    }

    if len(np.unique(y_true)) == 2:
        scores = binary_metrics_fn(
            y_true, probabilities, metrics=["roc_auc", "pr_auc"]
        )
        result["AUROC"] = scores["roc_auc"]
        result["AUPRC"] = scores["pr_auc"]

    return result


def compare_predictions(frame, seed=RANDOM_SEED):
    """Compare paired predictions; swap entire patient clusters under the null."""
    y = frame["label"].to_numpy(dtype=int)
    old = frame["old_prob"].to_numpy()
    new = frame["new_prob"].to_numpy()
    historical = calculate_metrics(y, old)
    current = calculate_metrics(y, new)
    result = {
        "samples": len(y),
        "patients": frame["patient_id"].nunique(),
        "positive_cases": int(y.sum()),
        "negative_cases": int(len(y) - y.sum()),
        "positive_rate": y.mean() if len(y) else np.nan,
    }
    for metric in historical:
        result[f"historical_{metric}"] = historical[metric]
        result[f"current_{metric}"] = current[metric]
        result[f"{metric}_difference"] = current[metric] - historical[metric]
    result["permutation_p_value"] = np.nan
    if N_PERMUTATIONS == 0 or min(y.sum(), len(y) - y.sum()) < 25:
        return result
    # Require adequate numbers of distinct positive and negative patients too.
    if min(frame.loc[frame.label == k, "patient_id"].nunique() for k in (0, 1)) < 25:
        return result
    _, inverse = np.unique(frame["patient_id"].to_numpy(), return_inverse=True)
    rng = np.random.default_rng(seed)
    observed = result["AUROC_difference"]
    extreme = 0
    for _ in range(N_PERMUTATIONS):
        swap = (rng.random(inverse.max() + 1) < 0.5)[inverse]
        perm_old = np.where(swap, new, old)
        perm_new = np.where(swap, old, new)
        delta = (
            binary_metrics_fn(y, perm_new, metrics=["roc_auc"])["roc_auc"]
            - binary_metrics_fn(y, perm_old, metrics=["roc_auc"])["roc_auc"]
        )
        extreme += delta >= observed
    result["permutation_p_value"] = (extreme + 1) / (N_PERMUTATIONS + 1)
    return result


def subgroup_analysis(frame, demographics, outcome_code):
    """Evaluate demographic subgroups only.

    Anchor age is not necessarily age at the prediction date.
    """
    frame = frame.merge(demographics, on="patient_id", how="left", validate="many_to_one")
    frame["anchor_age_group"] = pd.cut(
        frame["anchor_age"], bins=[17, 39, 59, 79, np.inf],
        labels=["18-39", "40-59", "60-79", "80+"],
    )
    groups = {"gender": ["M", "F"], "anchor_age_group": ["18-39", "40-59", "60-79", "80+"]}
    rows = []
    for variable, values in groups.items():
        for value in values:
            subset = frame.loc[frame[variable] == value]
            rows.append({"outcome_code": outcome_code, "subgroup_variable": variable,
                         "subgroup": str(value), **compare_predictions(subset)})
    return rows


def adjust_p_values(frame):
    """Benjamini-Hochberg adjustment over all available tests in a table."""
    p = frame["permutation_p_value"].dropna().sort_values()
    frame["adjusted_p_value"] = np.nan
    if len(p):
        adjusted = np.minimum.accumulate((p.to_numpy() * len(p) / np.arange(1, len(p)+1))[::-1])[::-1]
        frame.loc[p.index, "adjusted_p_value"] = np.minimum(adjusted, 1.0)
    return frame


# ---------------------------------------------------------------------------
# Run the five outcome analyses
# ---------------------------------------------------------------------------

def run_outcome_analysis(
    dataset: MIMIC4Dataset,
    patient_cohorts: Dict[str, str],
    outcome_code: str,
    outcome_name: str,
    prediction_days: int = PREDICTION_DAYS,
):
    print("\n" + "=" * 78)
    print(f"Outcome: {outcome_code} - {outcome_name}")
    print(f"Prediction horizon: {prediction_days} days")
    print(f"Historical cohort: {HISTORICAL_COHORT}")
    print(f"Current cohort:    {CURRENT_COHORT}")
    print("=" * 78)

    task = TemporalClinicalOutcomePredictionMIMIC4(
        outcome_code=outcome_code,
        icd_version=ICD_VERSION,
        lookback_days=LOOKBACK_DAYS,
        prediction_days=prediction_days,
        feature_set=FEATURE_SET,
        exclude_prior_outcome=True,
        require_followup=True,
        exclude_death_during_followup=True,
    )

    split = TemporalCohortSplit(
        patient_cohorts=patient_cohorts,
        historical_cohort=HISTORICAL_COHORT,
        current_cohort=CURRENT_COHORT,
        seed=RANDOM_SEED,
    )

    (
        model_dataset,
        historical_train,
        historical_validation,
        current_train,
        current_validation,
        current_test,
    ) = dataset.set_task(
        task,
        num_workers=1,
        split=split,
    )

    partition_sizes = {
        "historical_train": len(historical_train),
        "historical_validation": len(historical_validation),
        "current_train": len(current_train),
        "current_validation": len(current_validation),
        "current_test": len(current_test),
    }
    print("Task sample counts:", partition_sizes)

    if not len(historical_train):
        raise ValueError(
            f"{outcome_code}: no historical training samples. "
            "The outcome cannot be compared for these cohorts."
        )
    if not len(current_train) or not len(current_test):
        raise ValueError(
            f"{outcome_code}: current-cohort training or test partition is empty."
        )

    # Reset initialization for each model. Shared vocabulary is fitted on both
    # training cohorts, not on validation or test patients.
    set_random_seeds()
    # Train one model using only historical-cohort training patients.
    historical_trainer = train_cohort_model(
        model_dataset,
        historical_train,
        historical_validation,
    )

    set_random_seeds()
    # Train a separate model using only current-cohort training patients.
    current_trainer = train_cohort_model(
        model_dataset,
        current_train,
        current_validation,
    )

    # Evaluate both models on exactly the same held-out current-cohort samples.
    y_historical, historical_probabilities = predict(
        historical_trainer,
        current_test,
    )
    y_current, current_probabilities = predict(
        current_trainer,
        current_test,
    )

    if not np.array_equal(y_historical, y_current):
        raise RuntimeError(
            "Prediction labels are not aligned between the two models."
        )

    y_true = y_current
    # The non-shuffled loader and indexed dataset must have the same order.
    test_samples = [current_test[i] for i in range(len(current_test))]
    sample_labels = np.asarray([int(torch.as_tensor(row["label"]).item()) for row in test_samples])
    if not np.array_equal(sample_labels, y_true):
        raise RuntimeError("Test sample labels and predictions are not aligned.")
    frame = pd.DataFrame({
        "patient_id": [normalize_patient_id(row["patient_id"]) for row in test_samples],
        "label": y_true, "old_prob": historical_probabilities,
        "new_prob": current_probabilities,
    })
    result = {
        "outcome_code": outcome_code, "outcome_name": outcome_name,
        "prediction_days": prediction_days, "lookback_days": LOOKBACK_DAYS,
        "feature_set": FEATURE_SET,
        "historical_cohort": HISTORICAL_COHORT, "current_cohort": CURRENT_COHORT,
        **partition_sizes, **compare_predictions(frame),
    }
    print(result)
    return result, frame



def run_experiment(extension_only: bool = False) -> None:
    set_random_seeds()

    logging.getLogger("pyhealth").setLevel(logging.WARNING)
    logging.getLogger("pyhealth.trainer").setLevel(logging.INFO)

    patients_path = MIMIC_IV_ROOT / "hosp" / "patients.csv"
    if not patients_path.exists():
        patients_path = MIMIC_IV_ROOT / "hosp" / "patients.csv.gz"
    if not patients_path.exists():
        raise FileNotFoundError(
            f"Could not find {patients_path}. Set MIMIC_IV_ROOT to the "
            "directory containing the MIMIC-IV hosp/ and icu/ folders."
        )

    if not MIMIC_IV_ROOT.exists():
        raise FileNotFoundError(
            f"MIMIC-IV root directory does not exist: {MIMIC_IV_ROOT}"
        )

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    patient_cohorts = load_patient_cohorts(patients_path)

    eligible_cohort_counts = (
        pd.Series(patient_cohorts)
        .value_counts()
        .reindex([HISTORICAL_COHORT, CURRENT_COHORT])
        .fillna(0)
        .astype(int)
    )
    print("Patients in selected anchor-year groups:")
    print(eligible_cohort_counts)

    if (eligible_cohort_counts == 0).any():
        raise ValueError(
            "One or both requested anchor_year_group cohorts are absent "
            "from the patients table."
        )

    dataset = MIMIC4Dataset(
        ehr_root=str(MIMIC_IV_ROOT),
        ehr_tables=EHR_TABLES,
        dev=False,
        cache_dir=str(CACHE_DIR),
        num_workers=1,
    )

    print("\nPyHealth MIMIC-IV dataset loaded.")
    print("Total patients in dataset:", len(dataset.unique_patient_ids))
    print("Device:", DEVICE)

    demographics = pd.read_csv(patients_path, usecols=["subject_id", "gender", "anchor_age"])
    demographics = demographics.rename(columns={"subject_id": "patient_id"})
    demographics["patient_id"] = demographics["patient_id"].map(normalize_patient_id)
    results = []
    subgroup_results = []
    failures = []

    for outcome_code, outcome_name in ({} if extension_only else OUTCOMES).items():
        try:
            result, frame = run_outcome_analysis(
                dataset=dataset,
                patient_cohorts=patient_cohorts,
                outcome_code=outcome_code,
                outcome_name=outcome_name,
            )
            results.append(result)
            # Persist successful population results before subgroup processing.
            adjust_p_values(pd.DataFrame(results)).to_csv(
                OUTPUT_DIR / "temporal_drift_results.csv", index=False
            )
            subgroup_results.extend(subgroup_analysis(frame, demographics, outcome_code))
            adjust_p_values(pd.DataFrame(subgroup_results)).to_csv(
                OUTPUT_DIR / "subgroup_drift_results.csv", index=False
            )
        except Exception as error:
            # Preserve the other outcome analyses if one code has insufficient
            # samples or encounters a task/model-specific error.
            print(f"\nERROR while processing {outcome_code}: {error}")
            failures.append(
                {
                    "outcome_code": outcome_code,
                    "outcome_name": outcome_name,
                    "prediction_days": PREDICTION_DAYS,
                    "error": str(error),
                }
            )

    if results:
        results_df = adjust_p_values(pd.DataFrame(results))
        if subgroup_results:
            subgroup_df = adjust_p_values(pd.DataFrame(subgroup_results))
            subgroup_df.to_csv(
                OUTPUT_DIR / "subgroup_drift_results.csv", index=False
            )
            print("\nDEMOGRAPHIC SUBGROUP RESULTS")
            print(subgroup_df.to_string(index=False))
        results_path = OUTPUT_DIR / "temporal_drift_results.csv"
        results_df.to_csv(results_path, index=False)

        print("\n" + "=" * 78)
        print("TEMPORAL DRIFT RESULTS")
        print("=" * 78)
        print(results_df.to_string(index=False))
        print(f"\nSaved results to: {results_path}")

    # Reuse the main 90-day AKI result when available.
    extension_results = []
    for horizon in EXTENSION_HORIZONS:
        baseline = next((row for row in results
                         if row["outcome_code"] == "N179"
                         and row["prediction_days"] == horizon), None)
        try:
            if baseline is None:
                baseline, _ = run_outcome_analysis(
                    dataset, patient_cohorts, "N179", OUTCOMES["N179"],
                    prediction_days=horizon,
                )
            extension_results.append(baseline.copy())
            adjust_p_values(pd.DataFrame(extension_results)).to_csv(
                OUTPUT_DIR / "prediction_horizon_results.csv", index=False
            )
        except Exception as error:
            print(f"Extension failed at {horizon} days: {error}")
            failures.append({"outcome_code": "N179",
                             "prediction_days": horizon,
                             "error": str(error)})
    if extension_results:
        extension_df = adjust_p_values(pd.DataFrame(extension_results))
        print("\nAKI PREDICTION-HORIZON SENSITIVITY ANALYSIS")
        print(extension_df.to_string(index=False))

    if failures:
        failures_df = pd.DataFrame(failures)
        failures_path = OUTPUT_DIR / "temporal_drift_failures.csv"
        failures_df.to_csv(failures_path, index=False)
        print("\nSome outcomes could not be analyzed:")
        print(failures_df.to_string(index=False))
        print(f"Saved failure details to: {failures_path}")

    if failures:
        raise RuntimeError("One or more outcomes failed. Review the failure CSV.")


def write_synthetic_mimic(root: Path) -> None:
    """Create fictional MIMIC-style CSVs with both labels per patient.

    Each cohort has 20 patients. Each patient has a negative anchor at day
    zero and a positive anchor at day 120, followed by AKI at day 140.
    The later admission establishes follow-up for the negative anchor.
    """
    (root / "hosp").mkdir(parents=True)
    (root / "icu").mkdir()
    patients, admissions, diagnoses, procedures, stays = [], [], [], [], []
    base = datetime(2150, 1, 1)
    for i in range(40):
        pid = 10000000 + i
        patients.append(dict(subject_id=pid, gender="M" if i % 2 else "F",
                             anchor_age=25 + (i % 4) * 20, anchor_year=2150,
                             anchor_year_group=HISTORICAL_COHORT if i < 20
                             else CURRENT_COHORT, dod=None))
        for j, day in enumerate((0, 120, 140)):
            hid = 20000000 + i * 10 + j
            start = base + timedelta(days=day)
            end = start + timedelta(days=2)
            admissions.append(dict(subject_id=pid, hadm_id=hid,
                                   admittime=start, dischtime=end,
                                   deathtime=None, admission_type="URGENT",
                                   hospital_expire_flag=0,
                                   admission_location="EMERGENCY ROOM",
                                   discharge_location="HOME",
                                   insurance="Medicare", language="English",
                                   marital_status="SINGLE", race="UNKNOWN",
                                   edregtime=start, edouttime=start))
            diagnoses.append(dict(subject_id=pid, hadm_id=hid, seq_num=1,
                                  icd_code="N179" if j == 2 else "I10",
                                  icd_version=10))
            procedures.append(dict(subject_id=pid, hadm_id=hid, seq_num=1,
                                   chartdate=start.date(), icd_code="0016070",
                                   icd_version=10))
            stays.append(dict(subject_id=pid, hadm_id=hid,
                              stay_id=30000000 + i * 10 + j,
                              first_careunit="MICU", last_careunit="MICU",
                              intime=start, outtime=end, los=2.0))
    for name, rows in (("patients", patients), ("admissions", admissions),
                       ("diagnoses_icd", diagnoses),
                       ("procedures_icd", procedures)):
        pd.DataFrame(rows).to_csv(root / "hosp" / f"{name}.csv", index=False)
    pd.DataFrame(stays).to_csv(root / "icu" / "icustays.csv", index=False)


def main() -> None:
    """Run the full experiment or a small synthetic integration check."""
    global MIMIC_IV_ROOT, CACHE_DIR, OUTPUT_DIR, OUTCOMES, EPOCHS, N_PERMUTATIONS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-root", type=Path, default=MIMIC_IV_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=CACHE_DIR)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--extension-only", action="store_true",
                        help="Run only the three AKI prediction horizons.")
    args = parser.parse_args()
    if args.smoke_test:
        OUTCOMES = {"N179": OUTCOMES["N179"]}
        EPOCHS = 1
        N_PERMUTATIONS = 0
        OUTPUT_DIR = args.output_dir or Path("./temporal_smoke_results")
        with tempfile.TemporaryDirectory(prefix="pyhealth_temporal_") as tmp:
            MIMIC_IV_ROOT = Path(tmp) / "mimiciv"
            CACHE_DIR = Path(tmp) / "cache"
            write_synthetic_mimic(MIMIC_IV_ROOT)
            run_experiment(extension_only=args.extension_only)
        print("Smoke test passed. Synthetic results are not clinical evidence.")
    else:
        MIMIC_IV_ROOT = args.mimic_root
        CACHE_DIR = args.cache_dir
        OUTPUT_DIR = args.output_dir or OUTPUT_DIR
        run_experiment(extension_only=args.extension_only)


if __name__ == "__main__":
    main()
