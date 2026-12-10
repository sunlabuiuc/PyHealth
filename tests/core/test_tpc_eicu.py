"""
Contributors: Manling Tan, Yining Jin, Xiao Luo
NetID: manling4, yining34, xiaoluo6

Paper Title:
Temporal Pointwise Convolutional Networks for
Length of Stay Prediction in the Intensive Care Unit

Paper Authors:
Emma Rocheteau, Pietro Liò, and Stephanie Hyland (2021)

Paper URL:
https://arxiv.org/abs/2007.09483

Synthetic cohort, hourly-label, and preprocessing regression tests.

Tests for the TPCLengthOfStayEICU task using synthetic patient data.
No real clinical records are used.

Coverage includes cohort eligibility, hourly LOS labels, truncation,
missingness, decay, temporal leakage prevention, and stay isolation.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from examples.eicu_hourly_los_lstm import (
    compute_constant_baselines,
    compute_los_metrics,
    train_and_evaluate,
)
from pyhealth.tasks import TPCLengthOfStayEICU
from pyhealth.tasks.tpc_eicu import select_tpc_eicu_labs
from tests.core.tpc_fixtures import _event, _frame, _lab, _labels, _patient, _stay_rows


@pytest.mark.parametrize(
    "hours,age,eligible",
    [
        (4.99, "60", False),
        (5, "18", True),
        (5.5, "60", True),
        (12, "17", False),
        (12, None, False),
        (12, "> 89", True),
        (12, "invalid", False),
        (-1, "60", False),
    ],
)
def test_cohort(hours, age, eligible):
    """Check adult cohort and minimum ICU stay requirements."""
    samples = TPCLengthOfStayEICU()(_patient(hours=hours, age=age, hr_hours=[]))
    assert bool(samples) == eligible


def test_static_features():
    """Verify static features and invalid-value handling."""
    sample = TPCLengthOfStayEICU()(_patient(hours=5, age="> 89", gender="Female"))[0]

    assert sample["static"]["values"] == [[90, 0, 180, 80]]

    missing = TPCLengthOfStayEICU()(
        _patient(
            hours=5,
            gender="Unknown",
            height=-1,
            weight=999,
        )
    )[0]

    assert np.isnan(missing["static"]["values"][0][1:]).all()


def test_labels_and_horizon():
    """Verify hourly remaining LOS and 14-day truncation."""
    task = TPCLengthOfStayEICU()

    sample = task(_patient(hours=400.5, hr_hours=[0, 1]))[0]

    assert sample["los"]["time"] == list(range(5, 337))
    assert _labels(sample["los"])[0] == 395.5
    assert _labels(sample["los"])[-1] == 64.5
    assert sample["dynamic"]["values"].shape == (336, 48)

    short_sample = task(_patient(hours=5, hr_hours=[]))[0]

    assert _labels(short_sample["los"]) == [0.5]


def test_fractional_remaining_hours():
    """Check remaining LOS for fractional stay durations."""
    sample = TPCLengthOfStayEICU()(_patient(hours=6.5, hr_hours=[]))[0]

    assert sample["los"]["time"] == [5, 6]
    assert _labels(sample["los"]) == [1.5, 0.5]


def test_minimum_remaining_los():
    """Ensure remaining LOS labels are at least 0.5 hours."""
    sample = TPCLengthOfStayEICU()(_patient(hours=6.25, hr_hours=[]))[0]

    assert sample["los"]["time"] == [5, 6]
    assert _labels(sample["los"]) == [1.25, 0.5]


def test_optional_label_normalization():
    """Verify optional LOS normalization and schema isolation."""
    from pyhealth.processors import TimeseriesRegressionLabelProcessor

    normalized = TPCLengthOfStayEICU()
    raw = TPCLengthOfStayEICU(normalize_labels=False)

    assert normalized.output_schema["los"][1]["normalization"] == "minmax"
    assert raw.output_schema["los"][1]["normalization"] is None

    default_task = TPCLengthOfStayEICU()
    assert default_task.output_schema["los"][1]["normalization"] == "minmax"

    sample = raw(_patient(hours=6.25, hr_hours=[]))[0]

    processor = TimeseriesRegressionLabelProcessor(**raw.output_schema["los"][1])
    processor.fit([sample], "los")

    values, times = processor.process(sample["los"])

    np.testing.assert_allclose(
        values.reshape(-1).numpy(),
        [1.25, 0.5],
    )


def test_missingness_count_repeatability_no_mutation():
    """Verify masking fraction, reproducibility, and input safety."""
    values = np.arange(20, dtype=float).reshape(5, 4)
    values[0, 0] = np.nan

    original = values.copy()

    for rate in [0, 0.1, 0.2, 1]:
        task = TPCLengthOfStayEICU(missing_rate=rate)

        result = task._apply_missingness(values, 10)

        assert np.isnan(result).sum() == (1 + round(19 * rate))

        np.testing.assert_equal(
            result,
            task._apply_missingness(values, 10),
        )

        np.testing.assert_equal(values, original)

        assert not np.shares_memory(values, result)

    np.testing.assert_equal(
        TPCLengthOfStayEICU()._apply_missingness(values, 10),
        values,
    )


@pytest.mark.parametrize(
    "rate",
    [-0.1, 1.1, float("nan")],
)
def test_invalid_rate(rate):
    """Reject missingness rates outside the valid interval."""
    with pytest.raises(ValueError):
        TPCLengthOfStayEICU(missing_rate=rate)


def test_hourly_measurements_and_missing_data():
    """Check hourly lab aggregation and masking."""
    task = TPCLengthOfStayEICU()

    patient = _patient(
        hours=6,
        hr_hours=[],
        extra=[
            _lab(60, "potassium", 4),
            _lab(90, "potassium", 6),
        ],
    )

    sample = task(patient)[0]
    k = task.DYNAMIC_FEATURES.index("k")

    assert sample["dynamic"]["values"][1, k] == 5
    assert np.isnan(sample["dynamic"]["values"][0, k])
    assert np.isnan(sample["dynamic"]["values"][2, k])

    masked = TPCLengthOfStayEICU(missing_rate=1)(patient)[0]

    assert np.isnan(masked["dynamic"]["values"]).all()

    assert masked["los"] == sample["los"]
    assert masked["static"] == sample["static"]


def test_forward_fill_after_removal():
    """Check forward-fill behavior after missingness removal."""
    from pyhealth.processors import JaggedFeatureProcessor

    values = {
        "time": [0.0, 1.0, 2.0, 3.0],
        "values": [
            [80.0],
            [np.nan],
            [100.0],
            [np.nan],
        ],
    }

    proc = JaggedFeatureProcessor(
        levels=[
            {
                "ordering": "series",
                "values": [1],
                "impute": [
                    {"method": "forward_fill"},
                    {"method": "zero"},
                ],
            }
        ]
    )

    proc.fit([{"x": values}], "x")

    result = proc.process(values)

    np.testing.assert_allclose(
        result[0].reshape(-1).numpy(),
        [80, 80, 100, 100],
    )

    removed = {
        "time": values["time"],
        "values": [
            [80.0],
            [np.nan],
            [np.nan],
            [np.nan],
        ],
    }

    np.testing.assert_allclose(
        proc.process(removed)[0].reshape(-1).numpy(),
        [80] * 4,
    )


def test_decay_oracle_and_full_removal():
    """Verify exponential decay and fully missing features."""
    raw = np.array(
        [
            [np.nan, 80],
            [4, np.nan],
            [np.nan, 100],
            [np.nan, np.nan],
            [3, np.nan],
        ],
        dtype=float,
    )

    expected = [
        [0, 1],
        [1, 0.75],
        [0.75, 1],
        [0.5625, 0.75],
        [1, 0.5625],
    ]

    np.testing.assert_allclose(
        TPCLengthOfStayEICU._decay(raw),
        expected,
    )

    removed = TPCLengthOfStayEICU(missing_rate=1)._apply_missingness(raw, 10)

    assert not TPCLengthOfStayEICU._decay(removed).any()


def test_decay_optional_schema_does_not_mutate_other_instances():
    """Ensure optional decay does not modify the class schema."""
    assert "decay" in TPCLengthOfStayEICU(include_decay=True).input_schema

    assert "decay" not in TPCLengthOfStayEICU().input_schema


def test_future_observations_do_not_change_earlier_hours():
    """Ensure future observations do not leak into earlier bins."""
    task = TPCLengthOfStayEICU()

    first = task(_patient(hours=12, hr_hours=[0, 2]))[0]

    future = task(_patient(hours=12, hr_hours=[0, 2, 10]))[0]

    np.testing.assert_equal(
        first["dynamic"]["values"][:10],
        future["dynamic"]["values"][:10],
    )


def test_stays_are_isolated():
    """Ensure measurements cannot leak between ICU stays."""
    from pyhealth.data import Patient
    from tests.core.tpc_fixtures import _frame, _stay_rows

    task = TPCLengthOfStayEICU()

    rows = _stay_rows(10, 8, hr_hours=[0]) + _stay_rows(11, 8, hr_hours=[])

    samples = {
        sample["stay_id"]: sample
        for sample in task(
            Patient(
                patient_id="same-patient",
                data_source=_frame(rows),
            )
        )
    }

    assert np.isfinite(samples[10]["dynamic"]["values"]).any()

    assert np.isnan(samples[11]["dynamic"]["values"]).all()


def test_empty_patient():
    """Return no samples for a patient without admission records."""
    from pyhealth.data import Patient
    from tests.core.tpc_fixtures import _event, _frame

    patient = Patient(
        patient_id="empty",
        data_source=_frame([_event("lab")]),
    )

    assert TPCLengthOfStayEICU()(patient) == []


@pytest.mark.parametrize(
    "rate",
    [0, 0.1, 0.2, 1],
)
def test_combined_mask_fill_and_decay(rate):
    """Check masking, forward-fill, and decay together."""
    from pyhealth.processors import JaggedFeatureProcessor

    patient = _patient(
        hours=8,
        hr_hours=[0, 2, 4, 6],
    )

    task = TPCLengthOfStayEICU(
        missing_rate=rate,
        include_decay=True,
    )

    sample = task(patient)[0]

    original = TPCLengthOfStayEICU()(patient)[0]["dynamic"]["values"]

    raw = sample["dynamic"]["values"]

    assert np.isfinite(original).sum() - np.isfinite(raw).sum() == round(4 * rate)

    np.testing.assert_equal(
        raw,
        task(patient)[0]["dynamic"]["values"],
    )

    proc = JaggedFeatureProcessor(
        levels=[
            {
                "ordering": "series",
                "values": [48],
                "impute": [
                    {"method": "forward_fill"},
                    {"method": "zero"},
                ],
            }
        ]
    )

    proc.fit(
        [{"x": sample["dynamic"]}],
        "x",
    )

    filled = proc.process(sample["dynamic"])[0].numpy()

    hr = task.DYNAMIC_FEATURES.index("hr")

    retained = np.flatnonzero(np.isfinite(raw[:, hr]))

    if len(retained):
        assert not filled[: retained[0], hr].any()

        assert not sample["decay"]["values"][: retained[0], hr].any()

        for start, end in zip(
            retained,
            [*retained[1:], len(raw)],
        ):
            np.testing.assert_allclose(
                filled[start:end, hr],
                raw[start, hr],
            )

            assert sample["decay"]["values"][start, hr] == 1

    else:
        assert not filled.any()
        assert not sample["decay"]["values"].any()


def test_incomplete_hour_cannot_enter_prediction():
    """Prevent measurements from unfinished bins entering predictions."""
    task = TPCLengthOfStayEICU()

    baseline = task(_patient(hours=8, hr_hours=[]))[0]

    changed = task(
        _patient(
            hours=8,
            hr_hours=[],
            extra=[_lab(359, "potassium", 5)],
        )
    )[0]

    for sample in [baseline, changed]:
        assert sample["dynamic"]["time"] == list(range(1, 9))

    times = np.asarray(changed["dynamic"]["time"])

    np.testing.assert_equal(
        baseline["dynamic"]["values"][times <= 5],
        changed["dynamic"]["values"][times <= 5],
    )

    k = task.DYNAMIC_FEATURES.index("k")

    assert changed["dynamic"]["values"][5, k] == 5

    assert changed["dynamic"]["time"][5] == 6


def test_zero_removal_baseline_and_completed_extensions():
    """Verify implemented missingness and decay functionality."""
    raw = np.array([[80.0, np.nan]])

    result = TPCLengthOfStayEICU(missing_rate=0)._apply_missingness(raw, 10)

    np.testing.assert_equal(
        raw,
        result,
    )

    assert not np.shares_memory(
        raw,
        result,
    )

    masked = TPCLengthOfStayEICU(missing_rate=1.0)._apply_missingness(raw, 10)

    assert np.isnan(masked).all()

    decay = TPCLengthOfStayEICU._decay(raw)

    np.testing.assert_allclose(
        decay,
        [[1.0, 0.0]],
    )


def test_output_timeline_with_optional_decay():
    """Ensure temporal features use the correct prediction timeline."""
    with_decay = TPCLengthOfStayEICU(include_decay=True)
    without_decay = TPCLengthOfStayEICU(include_decay=False)

    assert with_decay.output_schema["los"][1]["timeline"] == [
        "dynamic",
        "decay",
    ]
    assert without_decay.output_schema["los"][1]["timeline"] == ["dynamic"]


def test_compute_los_metrics_conventions():
    """Verify day conversion, 4h MAPE floor, MSLE clipping, R^2, and Kappa."""
    # Targets: [0h, 24h, 48h] -> [0, 1, 2] days;
    # Preds:   [2h, 24h, 72h] -> [1/12, 1, 3] days.
    metrics = compute_los_metrics(
        np.array([0.0, 24.0, 48.0]),
        np.array([2.0, 24.0, 72.0]),
    )

    expected_mad = (2.0 / 24.0 + 0.0 + 1.0) / 3.0
    expected_mape = ((2.0 / 24.0) / (4.0 / 24.0) + 0.0 + 1.0 / 2.0) / 3.0 * 100.0
    expected_mse = ((2.0 / 24.0) ** 2 + 0.0 + 1.0) / 3.0
    expected_msle = (
        (math.log(2.0 / 24.0) - math.log(1.0 / 48.0)) ** 2
        + 0.0
        + (math.log(3.0) - math.log(2.0)) ** 2
    ) / 3.0

    assert math.isclose(metrics["mad"], expected_mad, rel_tol=1e-9)
    assert math.isclose(metrics["mape"], expected_mape, rel_tol=1e-9)
    assert math.isclose(metrics["mse"], expected_mse, rel_tol=1e-9)
    assert math.isclose(metrics["msle"], expected_msle, rel_tol=1e-9)
    assert math.isclose(metrics["r2"], 1.0 - (3.0 * expected_mse) / 2.0, rel_tol=1e-9)
    assert 0.0 <= metrics["kappa"] <= 1.0

    # Negative predictions must be safely clipped for MSLE without NaNs.
    neg_metrics = compute_los_metrics(
        np.array([24.0, 48.0]),
        np.array([-5.0, 48.0]),
    )
    assert np.isfinite(neg_metrics["msle"])


def test_compute_los_metrics_single_bin_and_validation():
    """Verify degenerate single-bin Kappa fallback and input validation."""
    single_bin = compute_los_metrics(
        np.array([1.0, 2.0, 3.0]),
        np.array([4.0, 5.0, 6.0]),
    )
    assert single_bin["kappa"] == 0.0

    with pytest.raises(ValueError):
        compute_los_metrics(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError):
        compute_los_metrics(np.array([]), np.array([]))


def test_compute_constant_baselines():
    """Verify training-set mean and median baselines score test targets."""
    baselines = compute_constant_baselines(
        np.array([24.0, 24.0, 72.0]),
        np.array([24.0, 72.0]),
    )
    # Train mean = 40h (5/3 days), train median = 24h (1 day).
    assert math.isclose(baselines["mean_baseline"]["mad"], 1.0, rel_tol=1e-9)
    assert math.isclose(baselines["median_baseline"]["mad"], 1.0, rel_tol=1e-9)
    assert baselines["mean_baseline"]["mse"] < baselines["median_baseline"]["mse"]


def test_train_and_evaluate_synthetic_smoke():
    """Verify synthetic training and baselines without a zero test rate."""
    rows = train_and_evaluate(
        synthetic=True,
        epochs=1,
        test_rates=(0.1, 0.2),
        batch_size=2,
        embedding_dim=8,
        hidden_dim=16,
        num_layers=1,
        device="cpu",
    )

    assert len(rows) == 6
    labels = [row["label"] for row in rows]
    assert labels.count("Mean Baseline") == 1
    assert labels.count("Median Baseline") == 1
    assert labels.count("LSTM (Train 0% drop)") == 2
    assert labels.count("LSTM (Train 10% drop)") == 2

    for row in rows:
        if row["label"] in ("Mean Baseline", "Median Baseline"):
            assert row["train_missing_rate"] == 0.0
            assert row["test_missing_rate"] == 0.1

    metric_names = ("mad", "mape", "mse", "msle", "r2", "kappa")
    for row in rows:
        assert row["n_test_hours"] > 0
        for name in metric_names:
            assert math.isfinite(row["metrics"][name])


def _exam(minute, path, text=None, value=None, stay_id=10):
    return _event(
        "physicalexam",
        patientunitstayid=stay_id,
        physicalexamoffset=minute,
        physicalexampath=path,
        physicalexamtext=text,
        physicalexamvalue=value,
    )


def test_select_tpc_eicu_labs_prevalence_and_frequency():
    """Verify paper-style lab prevalence selection, ranking, and split isolation."""
    import polars as pl

    rows_p1 = _stay_rows(stay_id=1, hours=24.5, age="50", hr_hours=[]) + [
        _lab(m * 60, "creatinine", 1.1, stay_id=1) for m in range(5)
    ] + [
        _lab(m * 60, "potassium", 4.1, stay_id=1) for m in range(4)
    ] + [
        _lab(m * 60, "lactate", 2.0, stay_id=1) for m in range(2)
    ] + [
        # Out-of-window labs (<0 or >= completed floor(hours)*60 = 24*60) must not count
        _lab(-30, "glucose", 100.0, stay_id=1),
        _lab(24 * 60 + 10, "glucose", 100.0, stay_id=1),
    ]
    rows_p2 = _stay_rows(stay_id=2, hours=24, age="> 89", hr_hours=[]) + [
        _lab(m * 60, "creatinine", 1.2, stay_id=2) for m in range(4)
    ] + [
        _lab(m * 60, "potassium", 4.2, stay_id=2) for m in range(3)
    ] + [
        # Unstripped labname should be preserved verbatim without stripping
        _lab(m * 60, " bicarbonate ", 24.0, stay_id=2) for m in range(7)
    ]
    # Pediatric / short stays should be excluded from the denominator
    rows_ped = _stay_rows(stay_id=3, hours=24, age="16", hr_hours=[]) + [
        _lab(m * 60, "lactate", 2.5, stay_id=3) for m in range(10)
    ]
    rows_short = _stay_rows(stay_id=4, hours=4.0, age="45", hr_hours=[])
    # Test patient with high-count rare lab must be ignored when filtering train_patient_ids
    rows_test = _stay_rows(stay_id=5, hours=24, age="60", hr_hours=[]) + [
        _lab(m * 30, "troponin", 0.5, stay_id=5) for m in range(12)
    ]

    df = pl.concat(
        [
            _frame(rows_p1, "p1"),
            _frame(rows_p2, "p2"),
            _frame(rows_ped, "p3"),
            _frame(rows_short, "p4"),
            _frame(rows_test, "p5"),
        ],
        how="diagonal_relaxed",
    ).lazy()
    ds = SimpleNamespace(global_event_df=df)

    # Across p1 + p2 (2 eligible adult stays):
    # - creatinine: 2/2 prev=1.0, avg=4.5 -> qualifies
    # - potassium: 2/2 prev=1.0, avg=3.5 -> qualifies
    # - lactate: 1/2 prev=0.5, avg=1.0 (<=3.0) -> excluded
    selected = select_tpc_eicu_labs(ds, train_patient_ids={"p1", "p2"})
    assert selected == ["creatinine", "potassium", " bicarbonate "]
    assert select_tpc_eicu_labs(ds, train_patient_ids={"p1", "p2"}, max_labs=1) == [
        "creatinine"
    ]
    assert select_tpc_eicu_labs(ds, train_patient_ids=set()) == []
    assert select_tpc_eicu_labs(ds, train_patient_ids={"p4"}) == []

    # Without train_patient_ids, p5 is included -> total 3 stays, troponin has 1/3 >= 0.25 and 12/3 > 3.0
    with_all = select_tpc_eicu_labs(ds, min_avg_obs=1.5)
    assert "troponin" in with_all

    # Validation errors
    for invoke in (
        lambda: select_tpc_eicu_labs(ds, min_prevalence=1.5),
        lambda: select_tpc_eicu_labs(ds, min_avg_obs=-1.0),
        lambda: select_tpc_eicu_labs(ds, max_labs=0),
        lambda: select_tpc_eicu_labs(ds, min_stay_hours=-1.0),
        lambda: select_tpc_eicu_labs(ds, min_stay_hours=10.0, max_stay_hours=5),
        lambda: select_tpc_eicu_labs(SimpleNamespace(global_event_df=None)),
        lambda: select_tpc_eicu_labs(
            SimpleNamespace(global_event_df=pl.DataFrame({"patient_id": ["p1"]}))
        ),
    ):
        with pytest.raises(ValueError):
            invoke()


def test_selected_labs_option_schema_prefilter_and_values():
    """Verify selected_labs updates schemas, pre_filter, dynamic, and decay."""
    task = TPCLengthOfStayEICU(
        selected_labs=["creatinine", "potassium", "creatinine"],
        include_decay=True,
    )
    assert task.selected_labs == ("creatinine", "potassium")
    assert len(task.DYNAMIC_FEATURES) == 11  # 9 non-lab-only + 2 selected labs
    assert task.input_schema["dynamic"][1]["levels"][0]["values"] == [11]
    assert task.input_schema["decay"][1]["levels"][0]["values"] == [11]
    assert len(TPCLengthOfStayEICU().DYNAMIC_FEATURES) == 48

    patient = _patient(
        hours=8,
        extra=(
            _lab(60, "creatinine", 1.4),
            _lab(120, "potassium", 4.3),
            _lab(120, "lactate", 3.1),
            # Lab items from YAIB mixed features (fio2, o2sat) must be dropped
            _lab(60, "FiO2", 50.0),
            _lab(60, "O2 Sat (%)", 95.0),
        ),
    )
    sample = task(patient)[0]
    assert sample["dynamic"]["values"].shape == (8, 11)
    assert sample["decay"]["values"].shape == (8, 11)

    crea_idx = task.DYNAMIC_FEATURES.index("lab:creatinine")
    k_idx = task.DYNAMIC_FEATURES.index("lab:potassium")
    fio2_idx = task.DYNAMIC_FEATURES.index("fio2")
    o2sat_idx = task.DYNAMIC_FEATURES.index("o2sat")
    assert sample["dynamic"]["values"][1, crea_idx] == pytest.approx(1.4)
    assert sample["dynamic"]["values"][2, k_idx] == pytest.approx(4.3)
    assert np.isnan(sample["dynamic"]["values"][1, fio2_idx])
    assert np.isnan(sample["dynamic"]["values"][1, o2sat_idx])
    assert sample["decay"]["values"][1, crea_idx] == pytest.approx(1.0)
    assert sample["decay"]["values"][2, crea_idx] == pytest.approx(0.75)

    # pre_filter drops unselected lab rows (including FiO2 / O2 Sat (%))
    filtered = task.pre_filter(patient.data_source.lazy()).collect()
    lab_names = set(
        filtered.filter(filtered["event_type"] == "lab")["lab/labname"].to_list()
    )
    assert lab_names == {"creatinine", "potassium"}

    # Unstripped labname with surrounding whitespace is preserved verbatim
    ws_task = TPCLengthOfStayEICU(selected_labs=[" bicarbonate "])
    assert ws_task.selected_labs == (" bicarbonate ",)
    ws_patient = _patient(hours=6, extra=(_lab(60, " bicarbonate ", 23.5),))
    ws_sample = ws_task(ws_patient)[0]
    bicar_idx = ws_task.DYNAMIC_FEATURES.index("lab: bicarbonate ")
    assert ws_sample["dynamic"]["values"][1, bicar_idx] == pytest.approx(23.5)

    for bad in ([], [""], [123]):
        with pytest.raises(ValueError):
            TPCLengthOfStayEICU(selected_labs=bad)


def test_physical_exam_statics_option():
    """Verify admission-window GCS statics from physicalexam table and pre_filter."""
    task = TPCLengthOfStayEICU(
        selected_labs=["creatinine"],
        include_physical_exam_statics=True,
        include_decay=True,
        normalize_labels=False,
    )
    assert len(task.STATIC_FEATURES) == 7
    assert task.STATIC_FEATURES[-3:] == ["gcs_eyes", "gcs_motor", "gcs_verbal"]
    assert task.input_schema["static"][1]["levels"][0]["values"] == [7]

    patient = _patient(
        hours=8,
        extra=(
            _lab(60, "creatinine", 1.2),
            # Closest to admission (offset=-5) beats offset=60; out-of-window 300 & -1441 ignored
            _exam(-1441, "notes/GCS/Eyes Score", text="1"),
            _exam(60, "notes/GCS/Eyes Score", text="2"),
            _exam(-5, "notes/GCS/Eyes Score", text="4"),
            _exam(300, "notes/GCS/Eyes Score", text="1"),
            # Exact boundary offset=300 belongs to hour [5, 6), so excluded from hour 5 statics
            _exam(300, "notes/GCS/Motor Score", text="3"),
            # Falls back to physicalexamvalue when physicalexamtext is non-numeric/None
            _exam(15, "notes/GCS/Motor Score", text=None, value="6"),
            # Out-of-bounds Verbal Score (9 > 5) is rejected -> NaN
            _exam(10, "notes/GCS/Verbal Score", text="9"),
            # Unrelated physicalexam row should be dropped by pre_filter
            _exam(10, "notes/Other/Heart", text="normal"),
        ),
    )
    sample = task(patient)[0]
    static_vals = sample["static"]["values"][0]
    assert len(static_vals) == 7
    assert static_vals[:4] == [60.0, 1.0, 180.0, 80.0]
    assert static_vals[4] == pytest.approx(4.0)
    assert static_vals[5] == pytest.approx(6.0)
    assert np.isnan(static_vals[6])

    # pre_filter retains GCS rows and drops unrelated physicalexam rows
    filtered = task.pre_filter(patient.data_source.lazy()).collect()
    pe_paths = filtered.filter(filtered["event_type"] == "physicalexam")[
        "physicalexam/physicalexampath"
    ].to_list()
    assert "notes/Other/Heart" not in pe_paths
    assert len(pe_paths) == 7

    # Missing physicalexam columns trigger clear ValueError in pre_filter
    no_pe_df = patient.data_source.drop(
        [c for c in patient.data_source.columns if c.startswith("physicalexam/")]
    ).lazy()
    with pytest.raises(ValueError, match="physicalexam"):
        task.pre_filter(no_pe_df)

    # Empty physicalexam events still yield 7 static features (GCS filled with NaN)
    empty_pe_patient = _patient(hours=8)
    empty_sample = task(empty_pe_patient)[0]
    assert len(empty_sample["static"]["values"][0]) == 7
    assert np.isnan(empty_sample["static"]["values"][0][4:]).all()
