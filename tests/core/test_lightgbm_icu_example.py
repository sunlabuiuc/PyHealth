# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
"""Fabricated matched cohorts, timing, grouped folds and PyHealth execution."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "examples"))
import csv
import json

import numpy as np
import pytest
from icu_los._features import extract_features, prepare_stays
from icu_los._synthetic import fixture_tables, write_fixtures
from icu_los._windows import (
    at_window,
    matched_training,
    paired_intervals,
    patient_folds,
    run,
)


def cohort_and_assignments():
    tables = fixture_tables()
    cohort, _ = prepare_stays(tables["icu/icustays"], tables["hosp/patients"], 24)
    assignments = [
        {k: r[k] for k in ("subject_id", "hadm_id", "stay_id")}
        | {
            "split": "calibration"
            if r["subject_id"] == 3
            else "test"
            if r["subject_id"] == 4
            else "train"
        }
        for r in cohort.values()
    ]
    return tables, cohort, assignments


def test_reserved_patients_excluded_and_cohort_must_match():
    _, cohort, assignments = cohort_and_assignments()
    train = matched_training(cohort, assignments)
    assert {r["subject_id"] for r in train.values()} == {1, 2, 5}
    with pytest.raises(ValueError, match="match"):
        matched_training(cohort, assignments[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        matched_training(cohort, assignments + [assignments[0]])
    changed = [dict(r) for r in assignments]
    changed[0]["split"] = "test"
    with pytest.raises(ValueError, match="crosses"):
        matched_training(cohort, changed)


def test_grouped_folds_reproducible_and_no_patient_crosses():
    _, cohort, assignments = cohort_and_assignments()
    rows = list(matched_training(cohort, assignments).values())
    a = patient_folds(rows, 3)
    assert a == patient_folds(list(reversed(rows)), 3)
    assert set(a.values()) == {0, 1, 2}
    for fold in range(3):
        fit = {r["subject_id"] for r in rows if a[r["subject_id"]] != fold}
        val = {r["subject_id"] for r in rows if a[r["subject_id"]] == fold}
        assert not fit & val


def test_window_timing_and_labels_identical():
    tables, cohort, assignments = cohort_and_assignments()
    train = matched_training(cohort, assignments)
    event = dict(
        tables["icu/chartevents"][0],
        itemid=220045,
        valuenum=290,
        charttime="2150-01-01 15:00:00",
        storetime="2150-01-01 16:00:00",
    )
    events = tables["icu/chartevents"] + [event]
    early, _ = extract_features(at_window(train, 6), events)
    later, _ = extract_features(at_window(train, 12), events)
    early = {r["stay_id"]: r for r in early}
    later = {r["stay_id"]: r for r in later}
    assert early.keys() == later.keys() == train.keys()
    assert early[1001]["heart_rate_max"] < 290
    assert later[1001]["heart_rate_max"] == 290
    event["charttime"] = "2150-01-01 12:00:00"  # measured before 6h, stored after it
    filtered, _ = extract_features(at_window(train, 6), events)
    assert next(r for r in filtered if r["stay_id"] == 1001)["heart_rate_max"] < 290
    assert all(
        early[s]["icu_los_hours"]
        == later[s]["icu_los_hours"]
        == train[s]["icu_los_hours"]
        for s in train
    )


def test_paired_bootstrap_zero_for_identical_predictions():
    rows = [
        {
            "window_hours": h,
            "stay_id": i,
            "subject_id": i // 2,
            "y_hours": 30 + i,
            "prediction_hours": 32 + i,
        }
        for h in (6, 12, 24)
        for i in range(8)
    ]
    result = paired_intervals(rows, 50)
    assert result["6h_minus_24h"]["mae_hours"]["difference"] == 0
    assert result["12h_minus_24h"]["rmse_hours"][
        "patient_bootstrap_95_percentile_interval"
    ] == [0, 0]


def test_end_to_end_synthetic(tmp_path):
    pytest.importorskip("pyhealth")
    _, _, assignments = cohort_and_assignments()
    root = tmp_path / "raw"
    write_fixtures(root)
    split = tmp_path / "split.csv"
    with split.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(assignments[0]))
        writer.writeheader()
        writer.writerows(assignments)
    result = run(root, split, tmp_path / "result", n_folds=3, bootstrap=20)
    assert not result["test_evaluated"] and not result["calibration_evaluated"]
    assert [r["stays"] for r in result["oof_metrics"]] == [5, 5, 5]
    with (tmp_path / "result/oof_predictions.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert {r["subject_id"] for r in rows} == {"1", "2", "5"}
    assert len(rows) == 15
    assert np.isfinite([r["mae_hours"] for r in result["oof_metrics"]]).all()
    assert len(list((tmp_path / "result").glob("*.ckpt"))) == 9
    assert (
        json.loads((tmp_path / "result/protocol.json").read_text())[
            "fixed_configuration"
        ]["num_leaves"]
        == 3
    )


def test_root_example_runs_both_studies(tmp_path):
    pytest.importorskip("lightgbm")
    from mimic4_icu_los_lightgbm import run_example

    result = run_example(tmp_path / "example", bootstrap=20)
    assert result["synthetic"]
    assert result["configurations"]["checkpoint_reload_verified"]
    assert not result["windows"]["test_evaluated"]
    assert len(result["windows"]["oof_metrics"]) == 3
    selected = json.loads(
        (tmp_path / "example/configurations/selection.json").read_text()
    )
    assert len(selected["trials"]) == 3
