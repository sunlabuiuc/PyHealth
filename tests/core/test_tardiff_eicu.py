# Authors: Shahmeerdv
# Paper: TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
#   Health Record Time Series Generation (Deng et al., KDD 2025)
# Paper link: https://arxiv.org/abs/2504.17613
# Description: Synthetic-data tests for the TarDiff eICU tasks.

"""Tests for the TarDiff eICU tasks. All data is synthetic."""

import unittest

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks import TarDiffICUStayEICU, TarDiffMortalityEICU
from pyhealth.tasks.tardiff_eicu import VITAL_COLUMNS, binned_vitals, fill_gaps

NAN = float("nan")


def _stay(stay_id=1, age="63", los_hours=48, status="Alive"):
    """An eICU ``patient`` row; ``los_hours`` is the ICU stay length."""
    return {
        "event_type": "patient",
        "patient/patientunitstayid": str(stay_id),
        "patient/age": age,
        "patient/unitdischargeoffset": str(round(los_hours * 60)),
        "patient/hospitaldischargestatus": status,
    }


def _vital(stay_id, minute, **values):
    """A ``vitalperiodic`` row; unnamed vitals are not charted."""
    names = ("heartrate", "respiration", "sao2")
    return {
        "event_type": "vitalperiodic",
        "vitalperiodic/patientunitstayid": str(stay_id),
        "vitalperiodic/observationoffset": str(minute),
        **{
            f"vitalperiodic/{name}": str(values[name]) if name in values else None
            for name in names
        },
    }


def _complete(stay_id=1, minute=0):
    return _vital(stay_id, minute, heartrate=80, respiration=18, sao2=97)


def _run(rows, task=None):
    frame = pl.from_dicts(rows, infer_schema_length=None).with_columns(
        pl.lit(None, dtype=pl.Datetime("ms")).alias("timestamp"),
        pl.col("^.+/.+$").cast(pl.String),  # as the dataset gives them
    )
    return (task or TarDiffMortalityEICU())(Patient("p1", frame))


class TestBinnedVitals(unittest.TestCase):
    def test_bins_by_step_and_averages_within_a_step(self):
        out = binned_vitals(
            np.array([0.0, 2.0, 5.0, 12.0]),
            {"heart_rate": np.array([60.0, 80.0, 90.0, 100.0])},
            step_minutes=5,
            time_len=3,
        )
        self.assertEqual(out[0].tolist(), [70.0, 90.0, 100.0])

    def test_fills_gaps_forward_and_leading_steps_backward(self):
        out = binned_vitals(
            np.array([12.0, 22.0]),
            {"heart_rate": np.array([90.0, 70.0])},
            step_minutes=5,
            time_len=6,
        )
        self.assertEqual(out[0].tolist(), [90.0, 90.0, 90.0, 90.0, 70.0, 70.0])

    def test_drops_out_of_range_and_missing_readings(self):
        offsets = np.array([0.0, 5.0, 10.0])
        out = binned_vitals(
            offsets,
            {"spo2": np.array([250.0, NAN, 95.0])},
            step_minutes=5,
            time_len=3,
        )
        self.assertEqual(out[0].tolist(), [95.0, 95.0, 95.0])
        self.assertIsNone(
            binned_vitals(
                offsets[:2],
                {"spo2": np.array([250.0, NAN])},
                step_minutes=5,
                time_len=3,
            )
        )

    def test_ignores_readings_before_admission_and_after_the_window(self):
        out = binned_vitals(
            np.array([-30.0, 0.0, 15.0]),
            {"heart_rate": np.array([10.0, 80.0, 10.0])},
            step_minutes=5,
            time_len=3,
        )
        self.assertEqual(out[0].tolist(), [80.0, 80.0, 80.0])

    def test_returns_none_when_a_vital_is_never_measured(self):
        out = binned_vitals(
            np.array([0.0]),
            {"heart_rate": np.array([80.0]), "spo2": np.array([NAN])},
            step_minutes=5,
            time_len=2,
        )
        self.assertIsNone(out)

    def test_shared_gap_filler_is_the_mimic_one(self):
        self.assertEqual(fill_gaps(np.array([NAN, 1.0, NAN])).tolist(), [1.0, 1.0, 1.0])


class TestTarDiffEICU(unittest.TestCase):
    def test_schemas_and_channel_order(self):
        for task in (TarDiffMortalityEICU(), TarDiffICUStayEICU()):
            self.assertEqual(task.input_schema, {"signal": "tensor"})
            self.assertEqual(task.output_schema, {"label": "binary"})
        self.assertEqual(
            list(VITAL_COLUMNS), ["heart_rate", "respiratory_rate", "spo2"]
        )

    def test_sample_has_three_channels_of_288_steps(self):
        samples = _run([_stay(), _complete()])
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(np.asarray(sample["signal"]).shape, (3, 288))
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["icustay_id"], "1")
        self.assertEqual(np.asarray(sample["signal"])[:, 0].tolist(), [80, 18, 97])

    def test_mortality_label_follows_the_hospital_discharge_status(self):
        self.assertEqual(_run([_stay(status="Expired"), _complete()])[0]["label"], 1)
        self.assertEqual(_run([_stay(status="Alive"), _complete()])[0]["label"], 0)

    def test_skips_stays_with_an_unknown_discharge_status(self):
        self.assertEqual(_run([_stay(status=""), _complete()]), [])

    def test_icu_stay_label_is_one_only_beyond_three_days(self):
        task = TarDiffICUStayEICU()
        labels = {
            hours: _run([_stay(los_hours=hours), _complete()], task)[0]["label"]
            for hours in (48, 72, 100)
        }
        self.assertEqual(labels, {48: 0, 72: 0, 100: 1})

    def test_icu_stay_task_keeps_stays_with_unknown_status(self):
        task = TarDiffICUStayEICU()
        self.assertEqual(len(_run([_stay(status=""), _complete()], task)), 1)

    def test_excludes_minors_and_counts_over_89_as_adult(self):
        self.assertEqual(_run([_stay(age="12"), _complete()]), [])
        self.assertEqual(len(_run([_stay(age="> 89"), _complete()])), 1)
        self.assertEqual(len(_run([_stay(age=""), _complete()])), 0)
        self.assertEqual(
            len(_run([_stay(age="12"), _complete()], TarDiffMortalityEICU(min_age=5))),
            1,
        )

    def test_excludes_stays_shorter_than_the_window(self):
        self.assertEqual(_run([_stay(los_hours=20), _complete()]), [])

    def test_excludes_stays_missing_a_vital(self):
        rows = [_stay(), _vital(1, 0, heartrate=80, respiration=18)]
        self.assertEqual(_run(rows), [])

    def test_ignores_readings_after_the_window_and_before_admission(self):
        rows = [
            _stay(),
            _vital(1, 24 * 60, heartrate=80, respiration=18, sao2=97),
            _vital(1, -30, heartrate=80, respiration=18, sao2=97),
        ]
        self.assertEqual(_run(rows), [])

    def test_one_sample_per_stay_with_its_own_readings(self):
        rows = [
            _stay(1),
            _stay(2, status="Expired"),
            _complete(1),
            _vital(2, 0, heartrate=100, respiration=30, sao2=90),
        ]
        samples = {s["icustay_id"]: s for s in _run(rows)}
        self.assertEqual(sorted(samples), ["1", "2"])
        self.assertEqual(
            np.asarray(samples["2"]["signal"])[:, 0].tolist(), [100, 30, 90]
        )
        self.assertEqual(samples["2"]["label"], 1)

    def test_no_samples_without_vitals_or_stays(self):
        self.assertEqual(_run([_stay()]), [])

    def test_custom_window(self):
        task = TarDiffMortalityEICU(time_len=12, step_minutes=60)
        sample = _run([_stay(), _complete()], task)[0]
        self.assertEqual(np.asarray(sample["signal"]).shape, (3, 12))

    def test_rejects_an_empty_window(self):
        with self.assertRaises(ValueError):
            TarDiffMortalityEICU(time_len=0)
        with self.assertRaises(ValueError):
            TarDiffMortalityEICU(step_minutes=0)


if __name__ == "__main__":
    unittest.main()
