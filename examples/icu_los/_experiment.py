# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Scope: private LOS example helper; no allocation-method reproduction.
"""Private three-configuration runner for mimic4_icu_los_lightgbm.py."""

import csv
import hashlib
import json

import numpy as np

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import LightGBMModel
from pyhealth.trainer import Trainer

CATEGORIES = ("gender", "first_careunit")
FEATURES = ["age_at_icu", *CATEGORIES] + [
    f"{vital}_{stat}"
    for vital in ("heart_rate", "respiratory_rate", "spo2")
    for stat in ("mean", "min", "max", "last")
]
CONFIGURATIONS = [
    {
        "name": "small",
        "num_leaves": 3,
        "min_data_in_leaf": 10,
        "n_estimators": 100,
        "learning_rate": 0.03,
    },
    {
        "name": "medium",
        "num_leaves": 7,
        "min_data_in_leaf": 8,
        "n_estimators": 150,
        "learning_rate": 0.05,
    },
    {
        "name": "larger",
        "num_leaves": 15,
        "min_data_in_leaf": 5,
        "n_estimators": 200,
        "learning_rate": 0.05,
    },
]


def _read_rows(path):
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        required = set(FEATURES) | {"subject_id", "hadm_id", "stay_id", "icu_los_hours"}
        if required - set(reader.fieldnames or []):
            raise ValueError(
                f"Missing columns: {sorted(required - set(reader.fieldnames or []))}"
            )
        rows = []
        for source in reader:
            row = {
                key: int(source[key]) for key in ("subject_id", "hadm_id", "stay_id")
            }
            row["icu_los_hours"] = float(source["icu_los_hours"])
            if not np.isfinite(row["icu_los_hours"]) or row["icu_los_hours"] <= 24:
                raise ValueError(
                    "This 24-hour landmark example requires total LOS >24h"
                )
            for name in FEATURES:
                value = source[name].strip()
                row[name] = (
                    (value or None) if name in CATEGORIES else float(value or "nan")
                )
                if name not in CATEGORIES and np.isinf(row[name]):
                    raise ValueError(f"Infinite feature: {name}")
            rows.append(row)
    if len({r["stay_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate stay_id would duplicate samples")
    summary_path = path.parent / "summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text())
        if summary.get("eligible_stays_before_split", len(rows)) != len(rows):
            raise ValueError(
                "Earlier splitting removed eligible stays; "
                "regenerate patient-random preprocessing"
            )
    return rows


def _split(rows, seed=42, validation_seed=43):
    patients = np.random.default_rng(seed).permutation(
        sorted({r["subject_id"] for r in rows})
    )
    if len(patients) < 5:
        raise ValueError("At least five patients required")
    train_end, cal_count = int(0.7 * len(patients)), max(1, int(0.15 * len(patients)))
    train, cal = (
        set(patients[:train_end]),
        set(patients[train_end : train_end + cal_count]),
    )
    shuffled = np.random.default_rng(validation_seed).permutation(sorted(train))
    val = set(shuffled[: max(1, int(np.ceil(0.2 * len(train))))])
    output = []
    for row in sorted(rows, key=lambda r: r["stay_id"]):
        p = row["subject_id"]
        split = "train" if p in train else "calibration" if p in cal else "test"
        role = ("validation" if p in val else "fit") if p in train else "reserved"
        output.append({**row, "split": split, "selection_role": role})
    return output


def _mapping(rows):
    if any(r["split"] != "train" for r in rows):
        raise ValueError("Category mapping requires training rows")
    return {
        key: {
            value: i for i, value in enumerate(sorted({r[key] for r in rows if r[key]}))
        }
        for key in CATEGORIES
    }


def _dataset(rows, mapping, template=None):
    samples = [
        {
            "patient_id": str(r["subject_id"]),
            "visit_id": str(r["stay_id"]),
            "x": [
                mapping[name].get(r[name], -1) if name in CATEGORIES else r[name]
                for name in FEATURES
            ],
            "los": r["icu_los_hours"],
        }
        for r in rows
    ]
    return create_sample_dataset(
        samples,
        {"x": "tensor"},
        {"los": "regression"},
        input_processors=None if template is None else template.input_processors,
        output_processors=None if template is None else template.output_processors,
    )


def _model(ds, config, seed):
    return LightGBMModel(
        ds,
        categorical_feature=[1, 2],
        feature_names={"x": FEATURES},
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_col_wise=True,
        min_data_per_group=5,
        cat_smooth=5.0,
        **{k: v for k, v in config.items() if k != "name"},
    )


def _predictions(model, ds):
    truth, prediction, _ = Trainer(
        model=model, device="cpu", enable_logging=False
    ).inference(get_dataloader(ds, batch_size=64, shuffle=False))
    # Explicit task-level policy, not a transformation in the general model.
    return np.asarray(truth).reshape(-1), np.maximum(
        0.0, np.asarray(prediction).reshape(-1)
    )


def _metrics(y, prediction):
    error = np.asarray(y, dtype=float) - np.asarray(prediction, dtype=float)
    return {
        "mae_hours": float(np.abs(error).mean()),
        "rmse_hours": float(np.sqrt((error**2).mean())),
    }


def _json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def _csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(output_dir, cohort_csv, seed=42, validation_seed=43):
    """Select on training patients, refit and evaluate the frozen test once.

    Example:
        >>> results = run(Path('/tmp/los_example'))  # doctest: +SKIP
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Output directory must be new or empty")
    rows = _split(
        _read_rows(cohort_csv),
        seed,
        validation_seed,
    )
    parts = {
        s: [r for r in rows if r["split"] == s]
        for s in ("train", "calibration", "test")
    }
    fit = [r for r in parts["train"] if r["selection_role"] == "fit"]
    val = [r for r in parts["train"] if r["selection_role"] == "validation"]
    output_dir.mkdir(parents=True, exist_ok=True)
    mapping = _mapping(fit)
    fit_ds = _dataset(fit, mapping)
    val_ds = _dataset(val, mapping, fit_ds)
    trials = []
    for config in CONFIGURATIONS:
        candidate = _model(fit_ds, config, seed).fit(fit_ds)
        y, pred = _predictions(candidate, val_ds)
        trials.append({"configuration": config, "validation": _metrics(y, pred)})
    selected = min(trials, key=lambda t: t["validation"]["mae_hours"])["configuration"]
    _json(
        output_dir / "selection.json",
        {"trials": trials, "selected": selected, "inner_category_mappings": mapping},
    )
    mapping = _mapping(parts["train"])
    train_ds = _dataset(parts["train"], mapping)
    final = _model(train_ds, selected, seed).fit(train_ds)
    trainer = Trainer(model=final, device="cpu", enable_logging=False)
    trainer.save_ckpt(str(output_dir / "lightgbm.ckpt"))
    final.estimators_[0]["booster"].save_model(str(output_dir / "model.txt"))
    restored = _model(train_ds, selected, seed)
    Trainer(model=restored, device="cpu", enable_logging=False).load_ckpt(
        str(output_dir / "lightgbm.ckpt")
    )
    # Reload verification on training rows only.
    np.testing.assert_array_equal(
        _predictions(final, train_ds)[1], _predictions(restored, train_ds)[1]
    )
    y, pred = _predictions(final, _dataset(parts["test"], mapping, train_ds))
    mean = float(np.mean([r["icu_los_hours"] for r in parts["train"]]))
    counts = {
        name: {"stays": len(part), "patients": len({r["subject_id"] for r in part})}
        for name, part in {**parts, "inner_fit": fit, "inner_validation": val}.items()
    }
    results = {
        "selected_configuration": selected,
        "counts": counts,
        "test_lightgbm": _metrics(y, pred),
        "test_training_mean_baseline": _metrics(y, np.full(len(y), mean)),
        "baseline_training_mean_hours": mean,
        "synthetic": cohort_csv is None,
        "calibration_evaluated": False,
        "test_used_for_selection": False,
        "checkpoint_reload_verified": True,
        "full_dataset_validated": False,
    }
    _json(output_dir / "results.json", results)
    _json(
        output_dir / "configuration.json",
        {
            "seed": seed,
            "validation_seed": validation_seed,
            "feature_names": FEATURES,
            "categorical_indices": [1, 2],
            "category_mappings": mapping,
            "target": "total ICU LOS hours at ICU admission +24h",
            "normalization": None,
            "prediction_postprocessing": "clip negative LOS predictions to zero",
            "split": "patient random 70/15/remainder, 20% inner validation",
            "model_params": final.lgb_params,
            "cohort_sha256": None
            if cohort_csv is None
            else hashlib.sha256(cohort_csv.read_bytes()).hexdigest(),
        },
    )
    _csv(
        output_dir / "split_assignments.csv",
        [
            {
                k: r[k]
                for k in ("subject_id", "hadm_id", "stay_id", "split", "selection_role")
            }
            for r in rows
        ],
    )
    _csv(
        output_dir / "test_predictions.csv",
        [
            {
                "subject_id": r["subject_id"],
                "hadm_id": r["hadm_id"],
                "stay_id": r["stay_id"],
                "y_hours": float(t),
                "lightgbm_hours": float(p),
                "baseline_hours": mean,
            }
            for r, t, p in zip(parts["test"], y, pred)
        ],
    )
    return results
