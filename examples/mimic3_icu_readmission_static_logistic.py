"""Static-only logistic regression for ICU readmission (BTY-73, partial).

Paper: Benchmarking Deep Learning Architectures for Predicting Readmission
to the ICU and Describing Patients-at-Risk (Scientific Reports, 2020).
https://doi.org/10.1038/s41598-020-58053-z
Reference: https://github.com/sebbarb/time_aware_attention

This is an adapted control, not the paper's full logistic regression: the
existing ICUReadmissionMIMIC3 task supplies 29 static features but no OASIS
vital-sign value categories. The reference also uses the last categorized
vital measurements and urine output. Do not describe these results as a
replication. Patient-level 90/10 split (seed 123), L2-regularized logistic
regression, and a fixed 0.5 F1 threshold avoid fitting on test outcomes.
Default: synthetic MIMIC-style CSVs, no downloads or clinical records.

Usage:
    python examples/mimic3_icu_readmission_static_logistic.py
    python examples/mimic3_icu_readmission_static_logistic.py \
        --data-root /approved/mimic3 --cache-dir /approved/private-cache
"""

from __future__ import annotations

import argparse
import csv
import json
import tempfile
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

FEATURE_COUNT = 29


def extract_static(samples):
    """Extract only the task's documented static covariates and label."""
    features, labels, patients = [], [], set()
    visits = set()
    for sample in samples:
        patient = sample["patient_id"]
        visit = sample["visit_id"]
        if patient is None or visit is None or not str(patient) or not str(visit):
            raise ValueError("Patient and visit IDs must be nonempty")
        key = (str(patient), str(visit))
        if key in visits:
            raise ValueError("Duplicate ICU stay within the split")
        visits.add(key)
        patients.add(key[0])
        x = np.asarray(sample["stat"], dtype=np.float64)
        y = np.asarray(sample["readmission"], dtype=np.float64)
        if x.shape != (FEATURE_COUNT,) or not np.isfinite(x).all():
            raise ValueError("Expected 29 finite static covariates per stay")
        if y.size != 1 or y.item() not in (0, 1):
            raise ValueError("Expected a binary readmission label")
        features.append(x)
        labels.append(int(y.item()))
    if not features:
        raise ValueError("Cannot evaluate an empty split")
    return np.stack(features), np.asarray(labels), patients


def evaluate(train, test, max_iter: int = 2000) -> dict:
    """Fit on training stays and report only aggregate held-out metrics."""
    if max_iter <= 0:
        raise ValueError("max_iter must be positive")
    x_train, y_train, train_patients = extract_static(train)
    x_test, y_test, test_patients = extract_static(test)
    if train_patients & test_patients:
        raise ValueError("Patient overlap between training and test")
    if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
        raise ValueError("Both splits need positive and negative stays")
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=max_iter)
    model.fit(x_train, y_train)
    if np.any(model.n_iter_ >= max_iter):
        raise ValueError("Logistic regression reached its iteration limit")
    probabilities = model.predict_proba(x_test)[:, 1]
    return {
        "model": "static_only_logistic_regression",
        "features": FEATURE_COUNT,
        "train_patients": len(train_patients),
        "test_patients": len(test_patients),
        "train_stays": len(y_train),
        "test_stays": len(y_test),
        "train_positive_stays": int(y_train.sum()),
        "test_positive_stays": int(y_test.sum()),
        "average_precision": float(average_precision_score(y_test, probabilities)),
        "auroc": float(roc_auc_score(y_test, probabilities)),
        "f1_at_0_5": float(f1_score(y_test, probabilities >= 0.5, zero_division=0)),
    }


def write_synthetic_tables(root: Path) -> None:
    """Create a small deterministic, fictional cohort with repeated stays."""
    patients, admissions, stays = [], [], []
    base = datetime(2020, 1, 1)
    for i in range(1, 41):
        patients.append(
            {
                "SUBJECT_ID": i,
                "GENDER": "M" if i % 2 else "F",
                "DOB": f"{1940 + i}-01-01 00:00:00",
                "DOD": "",
                "DOD_HOSP": "",
                "DOD_SSN": "",
                "EXPIRE_FLAG": 0,
            }
        )
        # Some fictional patients are readmitted within 30 days, others
        # return after 60 days. All have two valid stays.
        for j, offset in enumerate((0, 12 if i % 3 else 60)):
            intime = base + timedelta(days=offset)
            outtime = intime + timedelta(days=2 + i % 4)
            admittime = intime - timedelta(days=1)
            dischtime = outtime + timedelta(days=1)
            hadm = i * 10 + j
            admissions.append(
                {
                    "SUBJECT_ID": i,
                    "HADM_ID": hadm,
                    "ADMITTIME": admittime.isoformat(sep=" "),
                    "DISCHTIME": dischtime.isoformat(sep=" "),
                    "DEATHTIME": "",
                    "ADMISSION_TYPE": "EMERGENCY" if i % 2 else "ELECTIVE",
                    "ADMISSION_LOCATION": "EMERGENCY ROOM ADMIT",
                    "DISCHARGE_LOCATION": "HOME",
                    "INSURANCE": "Medicare",
                    "LANGUAGE": "ENGL",
                    "RELIGION": "UNOBTAINABLE",
                    "MARITAL_STATUS": "MARRIED",
                    "ETHNICITY": "WHITE",
                    "EDREGTIME": "",
                    "EDOUTTIME": "",
                    "DIAGNOSIS": "SYNTHETIC",
                    "HOSPITAL_EXPIRE_FLAG": 0,
                }
            )
            stays.append(
                {
                    "SUBJECT_ID": i,
                    "HADM_ID": hadm,
                    "ICUSTAY_ID": hadm + 1000,
                    "INTIME": intime.isoformat(sep=" "),
                    "OUTTIME": outtime.isoformat(sep=" "),
                    "FIRST_CAREUNIT": "MICU",
                    "LAST_CAREUNIT": "MICU",
                    "DBSOURCE": "metavision",
                }
            )
    for name, rows in (
        ("PATIENTS", patients),
        ("ADMISSIONS", admissions),
        ("ICUSTAYS", stays),
    ):
        with (root / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def run(root: Path, cache: Path, *, seed: int = 123, dev: bool = False) -> dict:
    """Build the existing MIMIC-III task and split before fitting processors."""
    from pyhealth.datasets import MIMIC3Dataset, PatientSplit
    from pyhealth.tasks import ICUReadmissionMIMIC3

    # This control only needs patient, admission and ICU-stay tables.
    # No event vocabulary or chart readings are used by the classifier.
    dataset = MIMIC3Dataset(
        root=str(root), tables=[], cache_dir=cache, dev=dev, num_workers=1
    )
    train, test = dataset.set_task(
        ICUReadmissionMIMIC3(include_chartevents=False),
        split=PatientSplit(ratios=(0.9, 0.1), seed=seed),
    )
    result = evaluate(train, test)
    result["seed"] = seed
    result["train_fraction"] = 0.9
    result["dev"] = dev
    return result


def main(argv: Sequence[str] | None = None) -> None:
    """Run a synthetic smoke test, or use local authorized MIMIC-III files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args(argv)
    if args.data_root is not None:
        if args.cache_dir is None:
            parser.error("--data-root requires an approved private --cache-dir")
        result = run(args.data_root, args.cache_dir, seed=args.seed, dev=args.dev)
        result["source"] = "local_mimic3"
    else:
        if args.cache_dir is not None:
            parser.error("--cache-dir is only used with --data-root")
        with tempfile.TemporaryDirectory(prefix="icu_readmission_synthetic_") as path:
            root = Path(path)
            write_synthetic_tables(root)
            result = run(root, root / "cache", seed=args.seed, dev=args.dev)
        result["source"] = "synthetic_smoke_test_not_clinical_performance"
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
