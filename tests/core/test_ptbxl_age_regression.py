"""PTBXLAgeRegression: age in years from the ECG, records with censored or missing ages left out."""

import types

import pyhealth.datasets.ptbxl as ptbxl_module
from pyhealth.tasks import PTBXLAgeRegression


def _event(**kw):
    base = dict(record_id="1", signal_file="x", sex="1", age="63", age_is_missing="False", age_is_censored="False")
    base.update(kw)
    return types.SimpleNamespace(**base)


def _patient(*events):
    return types.SimpleNamespace(patient_id="p", get_events=lambda event_type=None: list(events))


def _run(monkeypatch, *events):
    monkeypatch.setattr(ptbxl_module, "load_ptbxl_record", lambda path: [[0.0] * 4] * 12)
    return PTBXLAgeRegression()(_patient(*events))


def test_one_sample_per_record_with_the_age_in_years(monkeypatch):
    out = _run(monkeypatch, _event(), _event(record_id="2", age="40.0", sex="0"))
    assert [(s["record_id"], s["age"], s["sex"]) for s in out] == [("1", 63.0, 1), ("2", 40.0, 0)]
    assert len(out[0]["signal"]) == 12 and out[0]["patient_id"] == "p"


def test_censored_missing_and_implausible_ages_are_left_out(monkeypatch):
    out = _run(monkeypatch, _event(age_is_censored="True", age="300"), _event(age_is_missing="True", age=""), _event(age="0"), _event(age="x"),
               _event(age="300"), _event(record_id="9"))
    assert [s["record_id"] for s in out] == ["9"]


def test_schema_is_a_zscored_regression_label():
    assert PTBXLAgeRegression.output_schema == {"age": ("regression", {"normalization": "zscore"})}
    assert PTBXLAgeRegression.input_schema == {"signal": "tensor"}
    assert PTBXLAgeRegression.task_name == "PTBXLAgeRegression"
