"""Tests for the BTY-73 static-only comparison arm."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

PATH = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "mimic3_icu_readmission_static_logistic.py"
)
SPEC = importlib.util.spec_from_file_location("static_logistic", PATH)
baseline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(baseline)


def row(patient, visit, label):
    stat = np.zeros(29)
    stat[0] = 33 + 20 * label
    return {
        "patient_id": patient,
        "visit_id": visit,
        "stat": stat,
        "readmission": label,
        "dp": ([0.0], ["not_a_predictor"]),
        "cp": ([0.0], ["not_a_predictor"]),
    }


def test_static_only_uses_heldout_patients():
    train = [row("a", 1, 0), row("a", 2, 1), row("b", 3, 1)]
    test = [row("c", 4, 0), row("d", 5, 1)]
    result = baseline.evaluate(train, test)
    assert result["features"] == 29
    assert result["train_patients"] == 2
    assert result["test_patients"] == 2
    assert result["train_stays"] == 3
    assert result["auroc"] == 1.0
    assert result["average_precision"] == 1.0
    for sample in test:
        sample["dp"] = None
        sample["cp"] = None
    assert baseline.evaluate(train, test) == result


def test_reject_patient_overlap():
    train = [row("a", 1, 0), row("b", 2, 1)]
    test = [row("a", 3, 0), row("c", 4, 1)]
    with pytest.raises(ValueError, match="Patient overlap"):
        baseline.evaluate(train, test)


@pytest.mark.parametrize("label", [-1, 0.5, 2, np.nan])
def test_invalid_labels(label):
    with pytest.raises(ValueError, match="binary"):
        sample = row("a", 1, 0)
        sample["readmission"] = label
        baseline.extract_static([sample])


@pytest.mark.parametrize("bad_stat", [[0.0] * 28, [float("inf")] * 29])
def test_invalid_features(bad_stat):
    sample = row("a", 1, 0)
    sample["stat"] = bad_stat
    with pytest.raises(ValueError, match="29 finite"):
        baseline.extract_static([sample])


def test_empty_duplicate_and_single_class():
    with pytest.raises(ValueError, match="empty"):
        baseline.extract_static([])
    with pytest.raises(ValueError, match="Duplicate"):
        baseline.extract_static([row("a", 1, 0), row("a", 1, 1)])
    with pytest.raises(ValueError, match="positive and negative"):
        baseline.evaluate([row("a", 1, 0)], [row("b", 2, 1)])


def test_synthetic_mimic3_integration(tmp_path):
    baseline.write_synthetic_tables(tmp_path)
    result = baseline.run(tmp_path, tmp_path / "cache")
    assert result["train_patients"] == 36
    assert result["test_patients"] == 4
    assert result["train_stays"] == 72
    assert result["test_stays"] == 8
    assert 0 < result["test_positive_stays"] < 8
    for metric in ("average_precision", "auroc", "f1_at_0_5"):
        assert 0 <= result[metric] <= 1
