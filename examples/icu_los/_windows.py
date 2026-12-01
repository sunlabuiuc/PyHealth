# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: private LOS example helper; no allocation-method reproduction.
"""Matched-cohort 6/12/24h study using PyHealth LightGBM and training-only CV."""

import csv
import hashlib
from datetime import timedelta

import numpy as np

from ._experiment import _csv as write_csv
from ._experiment import _json as write_json
from ._experiment import _metrics as metrics
from ._features import (
    FEATURE_NAMES,
    TABLE_COLUMNS,
    FeatureEncoder,
    csv_rows,
    extract_features,
    prepare_stays,
    table_path,
    validate_items,
)

WINDOWS = (6, 12, 24)
FIXED_CONFIG = {
    "n_estimators": 100,
    "num_leaves": 3,
    "learning_rate": 0.03,
    "min_data_in_leaf": 10,
    "min_data_per_group": 5,
    "cat_smooth": 5.0,
}


def patient_folds(rows, n_folds=5, seed=44):
    patients = sorted({r["subject_id"] for r in rows})
    if not 2 <= n_folds <= len(patients):
        raise ValueError("Need at least one patient per fold and at least two folds")
    groups = np.array_split(np.random.default_rng(seed).permutation(patients), n_folds)
    return {
        int(patient): fold for fold, group in enumerate(groups) for patient in group
    }


def matched_training(cohort, assignments):
    """Require the complete original eligible cohort; retain only original training."""
    if len({int(r["stay_id"]) for r in assignments}) != len(assignments):
        raise ValueError("Duplicate split assignment")
    if {int(r["stay_id"]) for r in assignments} != set(cohort):
        raise ValueError(
            "Original split assignments do not match the eligible 24h cohort"
        )
    patient_roles = {}
    result = {}
    for assignment in assignments:
        stay = cohort[int(assignment["stay_id"])]
        if any(int(assignment[k]) != stay[k] for k in ("subject_id", "hadm_id")):
            raise ValueError("Split identifiers mismatch")
        role = assignment["split"]
        if role not in ("train", "calibration", "test"):
            raise ValueError("Unknown split")
        patient_roles.setdefault(stay["subject_id"], set()).add(role)
        if role == "train":
            result[stay["stay_id"]] = {**stay, "split": "train"}
    if any(len(roles) != 1 for roles in patient_roles.values()):
        raise ValueError("Patient crosses splits")
    return result


def at_window(cohort, hours):
    return {
        sid: {**row, "prediction_time": row["intime"] + timedelta(hours=hours)}
        for sid, row in cohort.items()
    }


def error_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    return {
        **metrics(y, pred),
        "mean_underprediction_hours": float(np.maximum(y - pred, 0).mean()),
        "mean_overprediction_hours": float(np.maximum(pred - y, 0).mean()),
        "underprediction_fraction": float(np.mean(pred < y)),
    }


def paired_intervals(predictions, repetitions=2000, seed=45):
    """Patient-cluster bootstrap of paired OOF differences, conditional on fits."""
    by_window = {
        h: sorted(
            [r for r in predictions if r["window_hours"] == h],
            key=lambda r: r["stay_id"],
        )
        for h in WINDOWS
    }
    ref = by_window[24]
    patients = sorted({r["subject_id"] for r in ref})
    blocks = {
        p: [i for i, r in enumerate(ref) if r["subject_id"] == p] for p in patients
    }
    y = np.array([r["y_hours"] for r in ref])
    p24 = np.array([r["prediction_hours"] for r in ref])
    result = {}
    for h in (6, 12):
        current = by_window[h]
        if [(r["stay_id"], r["y_hours"]) for r in current] != [
            (r["stay_id"], r["y_hours"]) for r in ref
        ]:
            raise ValueError("Unpaired windows or labels")
        ph = np.array([r["prediction_hours"] for r in current])
        rng = np.random.default_rng(seed)
        samples = []
        for _ in range(repetitions):
            idx = np.concatenate(
                [blocks[p] for p in rng.choice(patients, len(patients), replace=True)]
            )
            a, b = metrics(y[idx], ph[idx]), metrics(y[idx], p24[idx])
            samples.append([a[k] - b[k] for k in ("mae_hours", "rmse_hours")])
        a, b = metrics(y, ph), metrics(y, p24)
        result[f"{h}h_minus_24h"] = {
            k: {
                "difference": a[k] - b[k],
                "patient_bootstrap_95_percentile_interval": np.quantile(
                    np.array(samples)[:, j], [0.025, 0.975]
                ).tolist(),
            }
            for j, k in enumerate(("mae_hours", "rmse_hours"))
        }
    return result


def run(root, assignments_path, output, n_folds=5, seed=44, bootstrap=2000):
    # Use the actual PyHealth class, never a standalone estimator fallback.
    from importlib.metadata import version

    import torch

    from pyhealth.datasets import create_sample_dataset
    from pyhealth.models import LightGBMModel

    if bootstrap < 1:
        raise ValueError("bootstrap must be positive")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new or empty")
    paths = {name: table_path(root, name) for name in TABLE_COLUMNS}

    def read(name):
        return csv_rows(paths[name], TABLE_COLUMNS[name])

    validate_items(read("icu/d_items"))
    cohort, exclusions = prepare_stays(
        list(read("icu/icustays")), read("hosp/patients"), 24
    )
    with assignments_path.open(newline="") as handle:
        assignments = list(csv.DictReader(handle))
    train = matched_training(cohort, assignments)
    folds = patient_folds(list(train.values()), n_folds, seed)
    output.mkdir(parents=True, exist_ok=True)
    write_json(
        output / "protocol.json",
        {
            "windows_hours": WINDOWS,
            "fixed_configuration": FIXED_CONFIG,
            "fold_seed": seed,
            "model_seed": 42,
            "bootstrap_seed": 45,
            "n_folds": n_folds,
            "bootstrap_repetitions": bootstrap,
            "target": "Total ICU LOS in hours; never remaining LOS",
            "cohort": "Adult stays still in ICU after 24h, identical across windows",
            "restriction": "Only patients in the previously saved outer training split",
            "calibration_evaluated": False,
            "test_evaluated": False,
            "exploratory": True,
            "versions": {
                p: version(p) for p in ("pyhealth", "lightgbm", "numpy", "torch")
            },
            "assignment_sha256": hashlib.sha256(
                assignments_path.read_bytes()
            ).hexdigest(),
            "source_files": {k: str(v.resolve()) for k, v in paths.items()},
            "feature_names": FEATURE_NAMES,
        },
    )
    write_csv(
        output / "fold_assignments.csv",
        [
            {k: r[k] for k in ("subject_id", "hadm_id", "stay_id")}
            | {"fold": folds[r["subject_id"]]}
            for r in sorted(train.values(), key=lambda r: r["stay_id"])
        ],
    )
    predictions, fold_metrics, missingness, audits = [], [], [], {}
    for h in WINDOWS:
        rows, audits[str(h)] = extract_features(
            at_window(train, h), read("icu/chartevents")
        )
        rows.sort(key=lambda r: r["stay_id"])
        if [r["stay_id"] for r in rows] != sorted(train):
            raise ValueError("Window extraction changed matched cohort")
        for name in FEATURE_NAMES:
            if name not in ("gender", "first_careunit"):
                missingness.append(
                    {
                        "window_hours": h,
                        "feature": name,
                        "missing_stays": sum(not np.isfinite(r[name]) for r in rows),
                        "total_stays": len(rows),
                    }
                )
        for fold in range(n_folds):
            fit = [r for r in rows if folds[r["subject_id"]] != fold]
            val = [r for r in rows if folds[r["subject_id"]] == fold]
            encoder = FeatureEncoder().fit(fit)
            Xfit, Xval = encoder.transform(fit), encoder.transform(val)
            samples = [
                {
                    "patient_id": str(r["subject_id"]),
                    "x": x.tolist(),
                    "los": r["icu_los_hours"],
                }
                for r, x in zip(fit, Xfit)
            ]
            dataset = create_sample_dataset(
                samples, {"x": "tensor"}, {"los": "regression"}
            )
            model = LightGBMModel(
                dataset,
                **FIXED_CONFIG,
                random_state=42,
                n_jobs=1,
                categorical_feature=[1, 2],
                feature_names={"x": FEATURE_NAMES},
                deterministic=True,
                force_col_wise=True,
            ).fit(dataset)
            pred = np.maximum(
                0, model.predict_numpy(Xval.astype(np.float32))[1].reshape(-1)
            )
            y = np.array([r["icu_los_hours"] for r in val])
            baseline = float(np.mean([r["icu_los_hours"] for r in fit]))
            prefix = f"{h}h_fold{fold}"
            torch.save(model.state_dict(), output / f"{prefix}.ckpt")
            write_json(output / f"{prefix}_encoder.json", encoder.metadata())
            fold_metrics.append(
                dict(
                    window_hours=h,
                    fold=fold,
                    fit_stays=len(fit),
                    validation_stays=len(val),
                    fit_patients=len({r["subject_id"] for r in fit}),
                    validation_patients=len({r["subject_id"] for r in val}),
                    **error_metrics(y, pred),
                )
            )
            for r, estimate in zip(val, pred):
                predictions.append(
                    {
                        "window_hours": h,
                        "fold": fold,
                        "subject_id": r["subject_id"],
                        "hadm_id": r["hadm_id"],
                        "stay_id": r["stay_id"],
                        "y_hours": r["icu_los_hours"],
                        "prediction_hours": float(estimate),
                        "baseline_hours": baseline,
                    }
                )
    summary = []
    for h in WINDOWS:
        part = [r for r in predictions if r["window_hours"] == h]
        y = [r["y_hours"] for r in part]
        summary.append(
            dict(
                window_hours=h,
                stays=len(part),
                patients=len(folds),
                **error_metrics(y, [r["prediction_hours"] for r in part]),
            )
        )
    part = [r for r in predictions if r["window_hours"] == 24]
    result = {
        "oof_metrics": summary,
        "fold_training_mean_baseline": error_metrics(
            [r["y_hours"] for r in part], [r["baseline_hours"] for r in part]
        ),
        "paired_differences": paired_intervals(predictions, bootstrap),
        "limitation": (
            "Conditional on stays exceeding 24h; exploratory OOF estimates "
            "on previously used training data. Bootstrap holds fitted models fixed."
        ),
        "calibration_evaluated": False,
        "test_evaluated": False,
    }
    for name, data in [
        ("oof_predictions.csv", predictions),
        ("fold_metrics.csv", fold_metrics),
        ("missingness.csv", missingness),
        ("summary.csv", summary),
    ]:
        write_csv(output / name, data)
    write_json(output / "extraction_audits.json", audits)
    write_json(output / "cohort_exclusions.json", exclusions)
    write_json(output / "results.json", result)
    return result
