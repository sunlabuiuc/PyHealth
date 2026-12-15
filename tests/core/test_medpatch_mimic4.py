"""Tests for the MedPatch MIMIC-IV tasks."""

import unittest
from datetime import timedelta

import numpy as np

from pyhealth.tasks import (
    EHRCXRMortalityMIMIC4,
    MedPatchMortalityMIMIC4,
    MedPatchPhenotypingMIMIC4,
)
from tests.core.test_ehr_cxr_mimic4 import (
    T0,
    _cxr,
    _diagnosis,
    _event,
    _hr,
    _patient,
    _stay,
)

# Every note table exists in every patient, as in the global event frame.
_NOTE_TABLES = [
    _event("radiology", None, note_id=None, hadm_id=None, storetime=None, text=None),
    _event("discharge", None, note_id=None, hadm_id=None, storetime=None, text=None),
]


def _note(table, hours, text, hadm_id=10, stored_after=0.0):
    stored = T0 + timedelta(hours=hours + stored_after)
    return _event(
        table, T0 + timedelta(hours=hours), note_id=f"{table}-{hours}",
        hadm_id=hadm_id, storetime=stored.strftime("%Y-%m-%d %H:%M:%S"), text=text,
    )


def _samples(task, *events, **kwargs):
    return task(_patient(_hr(1), *_NOTE_TABLES, *events, **kwargs))


class TestMedPatchMortality(unittest.TestCase):
    def setUp(self):
        self.task = MedPatchMortalityMIMIC4()

    def _sample(self, *events, **kwargs):
        samples = _samples(self.task, *events, **kwargs)
        self.assertEqual(len(samples), 1)
        return samples[0]

    def test_extends_the_medfuse_sample(self):
        sample = self._sample(_cxr(10, "a.jpg"), expire=1)
        base = EHRCXRMortalityMIMIC4(bin_hours=1)(
            _patient(_hr(1), *_NOTE_TABLES, _cxr(10, "a.jpg"), expire=1)
        )[0]
        for key, value in base.items():
            if key == "ehr":
                self.assertTrue(np.array_equal(sample[key], value, equal_nan=True))
            else:
                self.assertEqual(sample[key], value)
        self.assertEqual(sample["ehr"].shape[0], 48)  # hourly bins
        self.assertEqual(sample["radiology"], "")

    def test_reports_in_the_window_are_concatenated_in_time_order(self):
        sample = self._sample(
            _note("radiology", 30, "second"),
            _note("radiology", 2, "first"),
            _note("radiology", 48, "at prediction time"),
        )
        self.assertEqual(sample["radiology"], "first\n\nsecond\n\nat prediction time")

    def test_reports_outside_the_window_are_ignored(self):
        sample = self._sample(
            _note("radiology", -1, "before admission"),
            _note("radiology", 49, "after prediction time"),
        )
        self.assertEqual(sample["radiology"], "")

    def test_reports_stored_after_prediction_time_are_ignored(self):
        sample = self._sample(
            _note("radiology", 47, "written late", stored_after=2),
            _note("radiology", 46, "written in time", stored_after=1),
        )
        self.assertEqual(sample["radiology"], "written in time")

    def test_discharge_notes_are_not_inputs(self):
        sample = self._sample(_note("discharge", 60, "died"))
        self.assertNotIn("discharge", sample)
        self.assertNotIn("discharge", self.task.input_schema)

    def test_requires_the_radiology_table(self):
        import polars as pl

        df = pl.LazyFrame({"event_type": ["chartevents"], "chartevents/itemid": ["1"],
                           "labevents/itemid": ["1"], "metadata/image_path": ["a"]})
        with self.assertRaisesRegex(ValueError, "radiology"):
            self.task.pre_filter(df)


class TestMedPatchPhenotyping(unittest.TestCase):
    def setUp(self):
        self.task = MedPatchPhenotypingMIMIC4(discharge_note=True)

    def test_notes_of_the_stay_and_admission(self):
        samples = _samples(
            self.task,
            _diagnosis("9", "0389"),
            _note("radiology", 10, "during stay"),
            _note("radiology", 70, "stored after the stay", stored_after=3),
            _note("radiology", 80, "after stay"),
            _note("discharge", 90, "summary"),
            _note("discharge", 90, "other admission", hadm_id=11),
            stays=[_stay(hours=72)],
        )
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["radiology"], "during stay")
        self.assertEqual(sample["discharge"], "summary")
        self.assertEqual(sample["phenotypes"], ["Septicemia (except in labor)"])
        self.assertEqual(sample["ehr"].shape[0], 72)

    def test_discharge_note_is_off_by_default(self):
        task = MedPatchPhenotypingMIMIC4()
        self.assertNotIn("discharge", task.input_schema)
        sample = _samples(
            task, _note("radiology", 10, "during stay"), _note("discharge", 90, "summary"),
        )[0]
        self.assertNotIn("discharge", sample)
        self.assertEqual(sample["radiology"], "during stay")

    def test_input_schema(self):
        self.assertEqual(self.task.input_schema["radiology"], "text")
        self.assertEqual(self.task.input_schema["discharge"], "text")


if __name__ == "__main__":
    unittest.main()
