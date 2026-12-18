"""Tests for the MIMIC-III CaliForest preprocessing example."""

import importlib.util
import sys
from pathlib import Path

import pandas as pd
import pytest


def test_mimic3_califorest_preprocessing(tmp_path, monkeypatch):
    """Test cohort selection, lab aggregation, and missing counts."""

    raw_dir = tmp_path / "raw"
    output_dir = tmp_path / "processed"
    raw_dir.mkdir()

    start = pd.Timestamp("2020-01-01 00:00:00")

    # Synthetic patients only.
    patients = pd.DataFrame(
        [
            (1, "M", "1980-01-01"),
            (2, "F", "1970-01-01"),
            (3, "M", "2005-01-01"),
            (4, "F", "1960-01-01"),
            (5, "M", "1950-01-01"),
        ],
        columns=["SUBJECT_ID", "GENDER", "DOB"],
    )

    patients.to_csv(raw_dir / "PATIENTS.csv.gz", index=False)

    # Patient 1 has two admissions.
    # Patient 5 is discharged before 24 hours.
    admissions = pd.DataFrame(
        [
            (1, 101, 0, start + pd.Timedelta(hours=72)),
            (1, 102, 1, start + pd.Timedelta(hours=150)),
            (2, 201, 1, start + pd.Timedelta(hours=72)),
            (3, 301, 0, start + pd.Timedelta(hours=72)),
            (4, 401, 0, start + pd.Timedelta(hours=72)),
            (5, 501, 0, start + pd.Timedelta(hours=20)),
        ],
        columns=[
            "SUBJECT_ID",
            "HADM_ID",
            "HOSPITAL_EXPIRE_FLAG",
            "DISCHTIME",
        ],
    )

    admissions.to_csv(raw_dir / "ADMISSIONS.csv.gz", index=False)

    # Patient 3 is exactly 15 years old.
    # Patient 4 has an ICU stay shorter than 30 hours.
    icustays = pd.DataFrame(
        [
            (
                1,
                102,
                1002,
                start + pd.Timedelta(hours=96),
                start + pd.Timedelta(hours=144),
            ),
            (1, 101, 1001, start, start + pd.Timedelta(hours=48)),
            (2, 201, 2001, start, start + pd.Timedelta(hours=30)),
            (3, 301, 3001, start, start + pd.Timedelta(hours=48)),
            (4, 401, 4001, start, start + pd.Timedelta(hours=29)),
            (5, 501, 5001, start, start + pd.Timedelta(hours=48)),
        ],
        columns=[
            "SUBJECT_ID",
            "HADM_ID",
            "ICUSTAY_ID",
            "INTIME",
            "OUTTIME",
        ],
    )

    icustays.to_csv(raw_dir / "ICUSTAYS.csv.gz", index=False)

    # Creatinine: ITEMID 50912
    # Potassium: ITEMID 50971
    labs = pd.DataFrame(
        [
            (1, 101, 50912, start, 1.0),
            (1, 101, 50912, start + pd.Timedelta(hours=12), 3.0),
            # Outside the first 24-hour window.
            (1, 101, 50912, start - pd.Timedelta(hours=1), 99.0),
            (1, 101, 50912, start + pd.Timedelta(hours=24), 99.0),
            (1, 101, 50912, start + pd.Timedelta(hours=25), 99.0),
            # Second ICU admission must be excluded.
            (1, 102, 50912, start + pd.Timedelta(hours=97), 99.0),
            # Patient 2 has potassium but no creatinine.
            (2, 201, 50971, start + pd.Timedelta(hours=2), 4.0),
            # Ineligible patients.
            (3, 301, 50912, start, 99.0),
            (4, 401, 50912, start, 99.0),
            (5, 501, 50912, start, 99.0),
        ],
        columns=[
            "SUBJECT_ID",
            "HADM_ID",
            "ITEMID",
            "CHARTTIME",
            "VALUENUM",
        ],
    )

    labs.to_csv(raw_dir / "LABEVENTS.csv.gz", index=False)

    # Load the preprocessing example.
    script_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "preprocess_mimic3_califorest.py"
    )

    spec = importlib.util.spec_from_file_location(
        "preprocess_mimic3_califorest", script_path
    )
    assert spec is not None
    assert spec.loader is not None

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    monkeypatch.setattr(
        sys,
        "argv",
        [
            str(script_path),
            "--mimic-root",
            str(raw_dir),
            "--output-dir",
            str(output_dir),
        ],
    )

    module.main()

    # Verify the generated CSV.
    output_file = output_dir / "mortality_features.csv"
    assert output_file.exists()

    result = pd.read_csv(output_file)

    # Only patients 1 and 2 should remain.
    assert len(result) == 2
    assert set(result["age"]) == {40.0, 50.0}
    assert result["mortality"].sum() == 1

    # Verify all expected output columns.
    expected_columns = {"age", "gender", "mortality"}

    for lab in ["creatinine", "potassium"]:
        for stat in ["mean", "min", "max", "count"]:
            expected_columns.add(f"{lab}_{stat}")

    assert set(result.columns) == expected_columns

    patient1 = result.loc[result["age"] == 40.0].iloc[0]
    patient2 = result.loc[result["age"] == 50.0].iloc[0]

    # Verify demographics and mortality labels.
    assert patient1["gender"] == 1
    assert patient1["mortality"] == 0
    assert patient2["gender"] == 0
    assert patient2["mortality"] == 1

    # Verify creatinine aggregation and time-window filtering.
    assert patient1["creatinine_mean"] == pytest.approx(2.0)
    assert patient1["creatinine_min"] == pytest.approx(1.0)
    assert patient1["creatinine_max"] == pytest.approx(3.0)
    assert patient1["creatinine_count"] == 2

    # Verify potassium aggregation.
    assert patient2["potassium_mean"] == pytest.approx(4.0)
    assert patient2["potassium_min"] == pytest.approx(4.0)
    assert patient2["potassium_max"] == pytest.approx(4.0)
    assert patient2["potassium_count"] == 1

    # Missing counts must be zero.
    assert patient1["potassium_count"] == 0
    assert patient2["creatinine_count"] == 0

    # Other missing statistics must remain missing.
    for stat in ["mean", "min", "max"]:
        assert pd.isna(patient1[f"potassium_{stat}"])
        assert pd.isna(patient2[f"creatinine_{stat}"])
