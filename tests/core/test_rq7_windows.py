# Contributor: KrysT4L75
"""Synthetic checks for incident labels, availability and patient-level splits."""

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import PatientSplit, create_sample_dataset
from pyhealth.tasks import (
    BaseTask,
    DKAPredictionMIMIC4,
    InHospitalCardiacArrestMIMIC4,
    PredictionWindow,
    UnplannedIntubationMIMIC4,
    WindowedDKAPredictionMIMIC4,
)

T = datetime(2000, 1, 1)
H = timedelta(hours=1)


def event(table, hour, **fields):
    return {
        "timestamp": T + hour * H,
        "event_type": table,
        **{f"{table}/{key}": value for key, value in fields.items()},
    }


def patient(*rows, key="p"):
    return Patient(key, pl.DataFrame(list(rows), infer_schema_length=None))


def admit(hadm, start, end, died=0):
    return event(
        "admissions",
        start,
        hadm_id=hadm,
        dischtime=str(T + end * H),
        hospital_expire_flag=died,
    )


def dx(hadm, at, code="E11.10", version=10):
    return event("diagnoses_icd", at, hadm_id=hadm, icd_code=code, icd_version=version)


def lab(hour=1, value=110, stored=2, hadm=1):
    return event(
        "labevents",
        hour,
        itemid=50931,
        hadm_id=hadm,
        valuenum=value,
        storetime=str(T + stored * H) if stored is not None else None,
    )


def stay(end=20, start=0, key=1):
    return event("icustays", start, hadm_id=key, stay_id=key, outtime=T + end * H)


def procedure(at, item=225466, intent=None, status="FinishedRunning", key=1):
    return event(
        "procedureevents",
        at,
        itemid=item,
        statusdescription=status,
        intent=intent,
        hadm_id=key,
        stay_id=key,
    )


class TestWindow(unittest.TestCase):
    def test_boundaries(self):
        w = PredictionWindow(6 * H, 6 * H, lead=2 * H)
        for h in (-20, 0, 1, 2):
            self.assertIsNone(w.label(T, T + h * H, T + 9 * H))
        self.assertEqual(w.label(T, T + 8 * H, T + 8 * H), 1)
        self.assertEqual(w.label(T, T + 4 * H, T + 5 * H), 1)
        self.assertEqual(w.label(T, T + 9 * H, T + 8 * H), 0)
        self.assertIsNone(w.label(T, None, T + 7 * H))
        self.assertIsNone(w.label(T, T + 7 * H, T + 4 * H))
        self.assertTrue(w.observes(T, T - 6 * H, T - H))
        self.assertFalse(w.observes(T, T - 7 * H, T - H))
        self.assertFalse(w.observes(T, T, T - H))
        self.assertFalse(w.observes(T, T - H, T))

    def test_invalid_window(self):
        for args in ((0, 1, 0), (1, 0, 0), (1, 1, -1)):
            with self.assertRaises(ValueError):
                PredictionWindow(*(h * H for h in args))
        with self.assertRaises(ValueError):
            WindowedDKAPredictionMIMIC4(bins=0)


class TestDKA(unittest.TestCase):
    def setUp(self):
        self.task = DKAPredictionMIMIC4.windowed(
            window=PredictionWindow(6 * H, 12 * H), bins=3
        )
        self.index = [admit(1, 0, 6), lab()]

    def test_same_landmark_different_futures(self):
        samples = []
        for code, version in (("E11.10", 10), ("250.12", 9), ("I10", 10)):
            p = patient(
                *self.index,
                admit(2, 18, 30),
                dx(2, 30, code, version),
                lab(2, 999, 6),
                lab(3, 999, None),
                lab(6, 999, 6),
                lab(1, 999, 2, hadm=2),
                lab(19, 999, 20, hadm=2),
            )
            samples.append(self.task(p)[0])
        self.assertEqual([s["label"] for s in samples], [1, 1, 0])
        for sample in samples:
            self.assertEqual(sample["index_time"], (T + 6 * H).isoformat())
            values = sample["dynamic"]["values"]
            np.testing.assert_equal(values[np.isfinite(values)], [110])
            np.testing.assert_equal(values, samples[0]["dynamic"]["values"])

    def test_prevalent_censored_and_dead(self):
        self.assertEqual(self.task(patient(*self.index, dx(1, 6))), [])
        self.assertEqual(self.task(patient(*self.index, dx(1, 6, "I10"))), [])
        self.assertEqual(
            self.task(patient(admit(1, 0, 6, 1), lab(), admit(2, 8, 9), dx(2, 9))),
            [],
        )
        with self.assertRaisesRegex(ValueError, "diagnoses_icd"):
            self.task(patient(*self.index))

    def test_repeated_landmarks_stay_together(self):
        groups = {}
        for n in range(5):
            p = patient(
                *self.index,
                admit(2, 12, 16),
                lab(13, 80, 13, 2),
                admit(3, 23, 32),
                dx(3, 32),
                key=str(n),
            )
            rows = self.task(p)
            self.assertEqual([s["label"] for s in rows], [0, 1])
            for j, sample in enumerate(rows):
                groups.setdefault(sample["patient_id"], []).append(2 * n + j)
        for seed in (42, 1337, 2024):
            parts = PatientSplit((0.6, 0.2, 0.2), seed=seed).split_indices(groups)
            for pair in groups.values():
                self.assertEqual(sum(set(pair) <= set(part) for part in parts), 1)


class TestICUEvents(unittest.TestCase):
    def test_prior_lead_and_censoring(self):
        task = InHospitalCardiacArrestMIMIC4()
        for h in (-50, 6, 7, 8):
            self.assertEqual(task(patient(stay(), lab(), procedure(h))), [])
        self.assertEqual(task(patient(stay(13), lab(), procedure(17))), [])
        self.assertEqual(task(patient(stay(), lab(), procedure(11, key=2))), [])
        self.assertEqual(task(patient(stay(), lab(), procedure(14)))[0]["label"], 1)
        for p in (procedure(15), procedure(11, status="Rewritten")):
            self.assertEqual(task(patient(stay(), lab(), p))[0]["label"], 0)
        with self.assertRaisesRegex(ValueError, "procedureevents"):
            task(patient(stay(), lab()))

    def test_intent_and_competing_procedures(self):
        task = UnplannedIntubationMIMIC4()
        yes = procedure(10, 224385, "unplanned")
        unreviewed = yes.copy()
        del unreviewed["procedureevents/intent"]
        with self.assertRaisesRegex(ValueError, "procedureevents/intent"):
            task(patient(stay(), lab(), unreviewed))
        for intent in (None, "unknown", "planned"):
            other = procedure(10, 224385, intent)
            self.assertEqual(task(patient(stay(), lab(), other)), [])
            self.assertEqual(task(patient(stay(), lab(), yes, other)), [])
        self.assertEqual(task(patient(stay(), lab(), yes))[0]["label"], 1)
        self.assertEqual(task(patient(stay(), lab(), yes, procedure(1, 224385))), [])
        for item in (225468, 225477, 225466):
            sample = task(patient(stay(), lab(), procedure(10, item)))[0]
            self.assertEqual(sample["label"], 0)

    def test_history_survives_filtering_across_stays(self):
        task = InHospitalCardiacArrestMIMIC4()
        p = patient(
            stay(start=-40, end=-20, key=2),
            procedure(-39, key=2),
            stay(),
            lab(),
            procedure(11),
            event("chartevents", 1, itemid=9999),
            event("discharge", 18, text="irrelevant"),
        )
        filtered = task.pre_filter(p.data_source.lazy()).collect()
        self.assertEqual(filtered.height, 5)
        self.assertEqual(task(Patient("p", filtered)), [])

    def test_missing_chart_availability_is_an_error(self):
        task = InHospitalCardiacArrestMIMIC4()
        chart = event(
            "chartevents", 1, itemid=220045, hadm_id=1, stay_id=1, valuenum=70
        )
        with self.assertRaisesRegex(ValueError, "storetime"):
            task(patient(stay(), chart, procedure(11)))

    def test_available_data_only(self):
        task = InHospitalCardiacArrestMIMIC4()
        chart = {"hadm_id": 1, "itemid": 220045, "valuenum": 72}
        p = patient(
            stay(),
            procedure(9),
            event("chartevents", 0, **chart, stay_id=1, storetime=T + H),
            event("chartevents", 1, **chart, stay_id=2, storetime=T + H),
            event("chartevents", 3, **chart, stay_id=1, storetime=T + 7 * H),
            lab(1, 990, 2, hadm=2),
            lab(3, 100, 4),
            lab(3, 200, 4),
            event("radiology", 3, hadm_id=1, text="Edema", storetime=T + 4 * H),
            event("radiology", 4, hadm_id=1, text="effusion", storetime=T + 8 * H),
            event("discharge", 4, hadm_id=1, text="arrest", storetime=T + 4 * H),
        )
        sample = task(p)[0]
        values = sample["dynamic"]["values"]
        self.assertEqual(values[0, task.features.index("heart_rate")], 72)
        self.assertEqual(values[3, task.features.index("glucose")], 150)
        self.assertEqual(values[3, task.features.index("edema")], 1)
        self.assertEqual(np.isfinite(values).sum(), 5)
        self.assertNotIn("text", sample)
        self.assertEqual(task(patient(stay(), procedure(9), lab(5, 110, 7))), [])

    def test_views_share_samples(self):
        for factory in (
            WindowedDKAPredictionMIMIC4,
            InHospitalCardiacArrestMIMIC4,
            UnplannedIntubationMIMIC4,
        ):
            rows = [
                patient(
                    stay(),
                    lab(),
                    admit(1, 0, 6),
                    admit(2, 15, 20),
                    dx(2, 20),
                    procedure(12),
                    procedure(10, 224385, "unplanned"),
                    key="case",
                ),
                patient(
                    stay(),
                    lab(value=80),
                    admit(1, 0, 6),
                    admit(2, 3000, 3010),
                    dx(2, 3010, "I10"),
                    procedure(16),
                    key="control",
                ),
            ]
            views = factory.views if hasattr(BaseTask, "views") else ["jagged"]
            if hasattr(BaseTask, "views"):
                from pyhealth.models import CLMBR, RNN, RNN_V2, XGBoostModel

                for model, expected in (
                    (RNN_V2, "jagged"),
                    (RNN, "dense"),
                    (XGBoostModel, "tabular"),
                    (CLMBR, "events"),
                ):
                    self.assertEqual(factory(model=model).view, expected)
            else:
                with self.assertRaisesRegex(ValueError, "jagged"):
                    factory(view="tabular")
            for view in views:
                with self.subTest(task=factory.__name__, view=view):
                    task = factory(view=view)
                    samples = [s for p in rows for s in task(p)]
                    self.assertEqual([s["label"] for s in samples], [1, 0])
                    for p, s in zip(rows, samples):
                        np.testing.assert_equal(
                            s["dynamic"], factory()(p)[0]["dynamic"]
                        )
                    dataset = create_sample_dataset(
                        samples, task.input_schema, task.output_schema
                    )
                    self.assertEqual(len(dataset), 2)
                    self.assertIn("label", dataset[0])
                    if view == "events":
                        self.check_numeric_tokens(dataset[0]["dynamic"], task.features)

    def check_numeric_tokens(self, events, features):
        """A code-only vocabulary silently drops numeric observations."""
        from pyhealth.models import CLMBRTokenizer

        vocab = [
            {
                "type": "numeric",
                "code_string": f"RQ7/{name}",
                "val_start": -np.inf,
                "val_end": np.inf,
            }
            for name in features
        ]
        ids, _, _, unknown = CLMBRTokenizer({"vocab": vocab}).encode(events)
        self.assertTrue(ids)
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
