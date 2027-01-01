# Authors: Shahmeerdv
# Paper: TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
#   Health Record Time Series Generation (Deng et al., KDD 2025)
# Paper link: https://arxiv.org/abs/2504.17613
# Description: Synthetic-data tests for the TarDiff MIMIC-III tasks.

"""Tests for the TarDiff MIMIC-III tasks. All data is synthetic."""

import unittest
from datetime import datetime, timedelta
from typing import ClassVar

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.tasks import TarDiffICUStayMIMIC3, TarDiffMortalityMIMIC3
from pyhealth.tasks.tardiff_mimic3 import DEFAULT_ITEMIDS, VITALS, hourly_vitals

T0 = datetime(2150, 1, 1, 8, 0, 0)

# One preferred item of each vital, in the order of VITALS.
HR, SBP, DBP, MBP, RR, TEMP_C, SPO2 = (211, 455, 8441, 456, 618, 676, 646)
TEMP_F = 678
ALL_VITAL_ITEMS = (HR, SBP, DBP, MBP, RR, TEMP_C, SPO2)
# A plausible reading of each item, so nothing is dropped as an error.
NORMAL = {HR: 70, SBP: 120, DBP: 60, MBP: 80, RR: 18, TEMP_C: 37, SPO2: 97}


def _row(table, hours=None, **attrs):
    """One synthetic event row in PyHealth's ``table/attribute`` layout."""
    row = {
        "event_type": table,
        "timestamp": None if hours is None else T0 + timedelta(hours=hours),
    }
    row.update({f"{table}/{key}": str(value) for key, value in attrs.items()})
    return row


def _patient(
    patient_id="p1",
    los_hours=48,
    dob="2090-01-01 00:00:00",
    expired=0,
    items=ALL_VITAL_ITEMS,
    outtime=True,
    extra=(),
):
    """A synthetic patient with one ICU stay at ``T0`` and the given vitals.

    Each item in ``items`` is charted once, 30 minutes into the stay, at its
    value in ``NORMAL``.
    """
    out = (T0 + timedelta(hours=los_hours)).strftime("%Y-%m-%d %H:%M:%S")
    rows = [
        _row("patients", gender="F", dob=dob),
        _row("admissions", 0, hadm_id=10, hospital_expire_flag=expired),
        _row(
            "icustays",
            0,
            hadm_id=10,
            icustay_id=100,
            outtime=out if outtime else "",
        ),
    ]
    rows += [
        _row("chartevents", 0.5, itemid=item, valuenum=NORMAL[item], icustay_id=100)
        for item in items
    ]
    rows += list(extra)
    frame = pl.from_dicts(
        [{"patient_id": patient_id, **row} for row in rows],
        infer_schema_length=None,
    )
    return Patient(patient_id=patient_id, data_source=frame)


class TestHourlyVitals(unittest.TestCase):
    IDS: ClassVar[dict] = {
        "heart_rate": ((211,), ()),
        "systolic_bp": ((455,), (51,)),
    }

    def _at(self, hours, itemid, value):
        return (T0 + timedelta(hours=hours), itemid, value)

    def test_bins_by_hour_and_averages_within_an_hour(self):
        readings = [
            self._at(0.2, 211, 60.0),
            self._at(0.7, 211, 80.0),
            self._at(1.0, 211, 100.0),
            self._at(0.0, 455, 120.0),
        ]
        out = hourly_vitals(readings, T0, self.IDS, time_len=3)
        self.assertEqual(out.shape, (2, 3))
        self.assertEqual(out[0].tolist(), [70.0, 100.0, 100.0])

    def test_fills_gaps_forward_and_leading_hours_backward(self):
        readings = [self._at(2.5, 211, 90.0), self._at(4.5, 211, 70.0)]
        ids = {"heart_rate": ((211,), ())}
        out = hourly_vitals(readings, T0, ids, time_len=6)
        self.assertEqual(out[0].tolist(), [90.0, 90.0, 90.0, 90.0, 70.0, 70.0])

    def test_converts_fahrenheit_to_celsius(self):
        ids = {"temperature": ((676, 678), ())}
        out = hourly_vitals([self._at(0.5, 678, 98.6)], T0, ids, time_len=1)
        self.assertAlmostEqual(out[0, 0], 37.0, places=5)

    def test_drops_out_of_range_readings(self):
        ids = {"heart_rate": ((211,), ())}
        readings = [self._at(0.5, 211, 500.0), self._at(1.5, 211, 80.0)]
        out = hourly_vitals(readings, T0, ids, time_len=2)
        self.assertEqual(out[0].tolist(), [80.0, 80.0])
        self.assertIsNone(hourly_vitals([readings[0]], T0, ids, time_len=2))

    def test_prefers_the_first_tier_and_falls_back_hour_by_hour(self):
        readings = [
            self._at(0.5, 455, 110.0),
            self._at(0.6, 51, 150.0),  # arterial, ignored: the cuff is there
            self._at(1.5, 51, 130.0),  # no cuff reading this hour: arterial
        ]
        ids = {"systolic_bp": ((455,), (51,))}
        out = hourly_vitals(readings, T0, ids, time_len=2)
        self.assertEqual(out[0].tolist(), [110.0, 130.0])

    def test_returns_none_when_a_vital_is_never_measured(self):
        readings = [self._at(0.5, 211, 80.0)]
        self.assertIsNone(hourly_vitals(readings, T0, self.IDS, time_len=2))

    def test_ignores_readings_outside_the_window_and_other_items(self):
        ids = {"heart_rate": ((211,), ())}
        readings = [
            self._at(-1.0, 211, 10.0),
            self._at(3.0, 211, 10.0),
            self._at(0.5, 999, 10.0),
            self._at(0.5, 211, 80.0),
        ]
        out = hourly_vitals(readings, T0, ids, time_len=3)
        self.assertEqual(out[0].tolist(), [80.0, 80.0, 80.0])


class TestTarDiffTasks(unittest.TestCase):
    def test_schemas_and_channel_order(self):
        for task in (TarDiffMortalityMIMIC3(), TarDiffICUStayMIMIC3()):
            self.assertEqual(task.input_schema, {"signal": "tensor"})
            self.assertEqual(task.output_schema, {"label": "binary"})
        self.assertEqual(len(VITALS), 7)
        self.assertEqual(list(DEFAULT_ITEMIDS), list(VITALS))

    def test_sample_has_seven_channels_of_24_hours(self):
        samples = TarDiffMortalityMIMIC3()(_patient())
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(np.asarray(sample["signal"]).shape, (7, 24))
        self.assertEqual(sample["patient_id"], "p1")
        self.assertEqual(sample["icustay_id"], "100")
        self.assertEqual(sample["label"], 0)

    def test_mortality_label_follows_the_hospital_expire_flag(self):
        task = TarDiffMortalityMIMIC3()
        self.assertEqual(task(_patient(expired=1))[0]["label"], 1)
        self.assertEqual(task(_patient(expired=0))[0]["label"], 0)

    def test_icu_stay_label_is_one_only_beyond_three_days(self):
        task = TarDiffICUStayMIMIC3()
        self.assertEqual(task(_patient(los_hours=100))[0]["label"], 1)
        self.assertEqual(task(_patient(los_hours=72))[0]["label"], 0)
        self.assertEqual(task(_patient(los_hours=48))[0]["label"], 0)

    def test_excludes_minors(self):
        task = TarDiffMortalityMIMIC3()
        self.assertEqual(task(_patient(dob="2140-06-01 00:00:00")), [])
        self.assertEqual(
            len(TarDiffMortalityMIMIC3(min_age=5)(_patient(dob="2140-06-01 00:00:00"))),
            1,
        )

    def test_excludes_stays_shorter_than_the_window(self):
        self.assertEqual(TarDiffMortalityMIMIC3()(_patient(los_hours=20)), [])

    def test_excludes_stays_without_a_discharge_time(self):
        self.assertEqual(TarDiffMortalityMIMIC3()(_patient(outtime=False)), [])

    def test_excludes_stays_missing_a_vital(self):
        incomplete = tuple(i for i in ALL_VITAL_ITEMS if i != SPO2)
        self.assertEqual(TarDiffMortalityMIMIC3()(_patient(items=incomplete)), [])

    def test_ignores_readings_after_the_window(self):
        late = [_row("chartevents", 30, itemid=SPO2, valuenum=97, icustay_id=100)]
        incomplete = tuple(i for i in ALL_VITAL_ITEMS if i != SPO2)
        patient = _patient(items=incomplete, extra=late)
        self.assertEqual(TarDiffMortalityMIMIC3()(patient), [])

    def test_ignores_readings_charted_for_another_stay(self):
        other = [_row("chartevents", 0.6, itemid=HR, valuenum=200, icustay_id=999)]
        sample = TarDiffMortalityMIMIC3()(_patient(extra=other))[0]
        self.assertEqual(np.asarray(sample["signal"])[0, 0], 70.0)

    def test_one_sample_per_eligible_stay(self):
        second = [
            _row(
                "icustays",
                200,
                hadm_id=10,
                icustay_id=101,
                outtime=(T0 + timedelta(hours=260)).strftime("%Y-%m-%d %H:%M:%S"),
            ),
        ] + [
            _row(
                "chartevents", 200.5, itemid=item, valuenum=NORMAL[item], icustay_id=101
            )
            for item in ALL_VITAL_ITEMS
        ]
        samples = TarDiffICUStayMIMIC3()(_patient(extra=second))
        self.assertEqual(sorted(s["icustay_id"] for s in samples), ["100", "101"])

    def test_converts_a_fahrenheit_reading(self):
        items = tuple(i for i in ALL_VITAL_ITEMS if i != TEMP_C)
        extra = [_row("chartevents", 0.5, itemid=TEMP_F, valuenum=98.6, icustay_id=100)]
        sample = TarDiffMortalityMIMIC3()(_patient(items=items, extra=extra))[0]
        self.assertAlmostEqual(np.asarray(sample["signal"])[5, 0], 37.0, places=5)

    def test_custom_window_and_itemids(self):
        task = TarDiffMortalityMIMIC3(time_len=6, itemids={"heart_rate": ((HR,), ())})
        sample = task(_patient(items=(HR,)))[0]
        self.assertEqual(np.asarray(sample["signal"]).shape, (1, 6))

    def test_rejects_a_window_shorter_than_one_hour(self):
        with self.assertRaises(ValueError):
            TarDiffMortalityMIMIC3(time_len=0)

    def test_pre_filter_keeps_only_the_items_it_reads(self):
        frame = pl.LazyFrame(
            {
                "event_type": ["chartevents", "chartevents", "icustays"],
                "chartevents/itemid": ["211", "999", None],
            }
        )
        kept = TarDiffMortalityMIMIC3().pre_filter(frame).collect()
        self.assertEqual(kept["event_type"].to_list(), ["chartevents", "icustays"])


if __name__ == "__main__":
    unittest.main()
