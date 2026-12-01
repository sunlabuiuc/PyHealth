# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
"""Label-only tests: fictional records; no feature extraction or model training."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "examples"))
import gzip
from dataclasses import asdict
from datetime import UTC, datetime

import pytest
from icu_los._labels import (
    LABEL_COLUMNS,
    PREDICTOR_COLUMNS,
    build_icu_labels,
    calculate_icu_los_hours,
    read_icustays,
)


def stay(**changes):
    """A made-up record using documented column names."""
    row = {
        "subject_id": 1,
        "hadm_id": 101,
        "stay_id": 1001,
        "intime": "2150-01-01 08:00:00",
        "outtime": "2150-01-02 20:00:00",
        "first_careunit": "synthetic unit",
        "last_careunit": "synthetic unit",
        "los": 1.5,
    }
    return row | changes


@pytest.mark.parametrize(
    "start,end,hours",
    [
        ("2150-01-01 08:00:00", "2150-01-02 20:00:00", 36),
        ("2150-01-01 08:00:00", "2150-01-01 09:30:00", 1.5),
        ("2150-01-01 23:45:00", "2150-01-02 00:15:30", 1830 / 3600),
        ("2152-02-28 12:00:00", "2152-03-01 12:00:00", 48),
        ("2150-01-01 08:00:00.000000", "2150-01-01 08:00:00.500000", 0.5 / 3600),
    ],
)
def test_total_icu_los_in_fractional_hours(start, end, hours):
    assert calculate_icu_los_hours(start, end) == pytest.approx(hours)


@pytest.mark.parametrize(
    "changes,reason",
    [
        ({"intime": ""}, "missing_intime"),
        ({"outtime": None}, "missing_outtime"),
        ({"outtime": "2150-02-30 00:00:00"}, "invalid_outtime"),
        ({"outtime": "2150-01-01 08:00:00"}, "nonpositive_icu_los"),
        ({"outtime": "2149-12-31 08:00:00"}, "nonpositive_icu_los"),
        (
            {"outtime": datetime(2150, 1, 2, tzinfo=UTC)},
            "timezone_aware_outtime",
        ),
        ({"subject_id": ""}, "invalid_identifier"),
        ({"hadm_id": 101.5}, "invalid_identifier"),
        ({"stay_id": True}, "invalid_stay_id"),
    ],
)
def test_invalid_records_are_audited_not_imputed(changes, reason):
    result = build_icu_labels([stay(**changes)])
    assert not result.labels
    assert result.issues[0].reason == reason
    assert result.summary()["discarded_rows"] == 1


def test_distinct_stays_of_same_patient_and_admission_are_not_merged():
    rows = [
        stay(),
        stay(stay_id=1002, intime="2150-01-04 10:00:00", outtime="2150-01-04 11:30:00"),
        stay(subject_id=2, hadm_id=102, stay_id=1003),
    ]
    result = build_icu_labels(rows)
    assert [
        (r.subject_id, r.hadm_id, r.stay_id, r.icu_los_hours) for r in result.labels
    ] == [(1, 101, 1001, 36), (1, 101, 1002, 1.5), (2, 102, 1003, 36)]
    assert not result.issues


def test_identical_label_source_duplicates_are_collapsed():
    result = build_icu_labels([stay(), stay()])
    assert len(result.labels) == 1
    assert result.issues[0].reason == "duplicate_label_source"
    assert result.issues[0].row_number == 2
    assert result.input_rows == len(result.labels) + len(result.issues)


def test_conflicting_stay_records_quarantine_entire_group():
    result = build_icu_labels([stay(), stay(outtime="2150-01-03 08:00:00")])
    assert not result.labels
    assert [issue.reason for issue in result.issues] == ["conflicting_stay_records"] * 2


def test_bad_duplicate_is_not_resolved_by_picking_valid_copy():
    result = build_icu_labels([stay(), stay(outtime="")])
    assert not result.labels
    assert {issue.reason for issue in result.issues} == {
        "missing_outtime",
        "invalid_duplicate_group",
    }


def test_hospital_admission_cannot_belong_to_two_patients():
    result = build_icu_labels([stay(), stay(subject_id=2, stay_id=1002)])
    assert not result.labels
    assert {issue.reason for issue in result.issues} == {
        "conflicting_admission_subject"
    }


def test_labels_ignore_reported_los_and_unused_columns():
    original = build_icu_labels([stay()])
    changed = build_icu_labels([stay(los=999, last_careunit="different")])
    assert original.labels == changed.labels
    # The existing los column is not a fallback for a missing timestamp.
    assert not build_icu_labels([stay(outtime="", los=1.5)]).labels


def test_output_has_no_timestamps_or_predictors():
    row = asdict(build_icu_labels([stay()]).labels[0])
    assert tuple(row) == LABEL_COLUMNS
    assert set(row) == {"subject_id", "hadm_id", "stay_id", "icu_los_hours"}
    assert PREDICTOR_COLUMNS == ()
    assert "outtime" not in row and "los" not in row and "last_careunit" not in row


def test_missing_column_is_schema_error():
    row = stay()
    del row["outtime"]
    with pytest.raises(ValueError, match="missing columns"):
        build_icu_labels([row])


@pytest.mark.parametrize("compressed", [False, True])
def test_csv_reader_and_round_trip(tmp_path, compressed):
    text = (
        "subject_id,hadm_id,stay_id,intime,outtime\n"
        "1,101,1001,2150-01-01 08:00:00,2150-01-02 20:00:00\n"
    )
    path = tmp_path / ("icustays.csv.gz" if compressed else "icustays.csv")
    if compressed:
        with gzip.open(path, "wt") as handle:
            handle.write(text)
    else:
        path.write_text(text)
    result = build_icu_labels(read_icustays(path))
    assert result.labels[0].icu_los_hours == 36
    assert result.labels[0].subject_id == 1


def test_empty_data_is_explicit():
    result = build_icu_labels([])
    assert result.input_rows == 0 and result.labels == []
    assert result.summary()["split_policy"] is None


def test_missing_header_fails_even_for_empty_file(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("subject_id,stay_id\n")
    with pytest.raises(ValueError, match="Missing required CSV columns"):
        read_icustays(path)
