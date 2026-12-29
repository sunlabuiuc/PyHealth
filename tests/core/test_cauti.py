"""Deterministic synthetic CAUTI task tests. No patient data."""

import inspect
import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from pyhealth.data import Event, Patient
from pyhealth.tasks import CAUTIPredictionMIMIC4
from pyhealth.tasks.base_task import BaseTask

T0 = datetime(2020, 1, 1, 8)
HOUR = timedelta(hours=1)


def _event(table, hour, **attributes):
    return Event(table, None if hour is None else T0 + hour * HOUR, **attributes)


def _culture(hour, organism="ESCHERICHIA COLI", specimen=1, **fields):
    values = {
        "hadm_id": "a1",
        "micro_specimen_id": specimen,
        "charttime": T0 + hour * HOUR,
        "spec_type_desc": "URINE",
        "test_name": "URINE CULTURE",
        "org_name": organism,
    }
    values.update(fields)
    return _event("microbiologyevents", hour, **values)


def _lab(hour, value=1.0, available=None, **fields):
    values = {
        "hadm_id": "a1",
        "itemid": 50912,
        "valueuom": "mg/dL",
        "valuenum": value,
        "storetime": T0 + (hour if available is None else available) * HOUR,
    }
    values.update(fields)
    return _event("labevents", hour, **values)


def _diagnosis(code="T83511A", version=10, **fields):
    values = {"hadm_id": "a1", "icd_code": code, "icd_version": version}
    values.update(fields)
    return _event("diagnoses_icd", 120, **values)


def _procedure(hour=0, end=96, **fields):
    values = {
        "hadm_id": "a1",
        "stay_id": "s1",
        "itemid": "229351",
        "endtime": T0 + end * HOUR,
        "statusdescription": "FinishedRunning",
    }
    values.update(fields)
    return _event("procedureevents", hour, **values)


def _patient(
    extra=(),
    *,
    pid="p1",
    age=60,
    discharge=120,
    outtime=100,
    procedures=None,
    labs=None,
):
    events = [
        _event("patients", None, anchor_age=age, anchor_year=2020, gender="F"),
        _event("admissions", 0, hadm_id="a1", dischtime=T0 + discharge * HOUR),
        _event("icustays", 0, hadm_id="a1", stay_id="s1", outtime=T0 + outtime * HOUR),
    ]
    events += [_procedure()] if procedures is None else list(procedures)
    events += [_lab(1)] if labs is None else list(labs)
    events += list(extra)
    rows = [
        {
            "patient_id": pid,
            "timestamp": e.timestamp,
            "event_type": e.event_type,
            **{e.event_type + "/" + k: v for k, v in e.attr_dict.items()},
        }
        for e in events
    ]
    return Patient(pid, pl.from_dicts(rows, infer_schema_length=None))


class TestCAUTIPredictionMIMIC4(unittest.TestCase):
    def setUp(self):
        self.task = CAUTIPredictionMIMIC4()

    def assert_label(self, patient, label):
        rows = self.task(patient)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["label"], label)
        return rows[0]

    def test_positive_documented_proxy(self):
        s = self.assert_label(_patient([_culture(48), _diagnosis()]), 1)
        self.assertEqual(s["stay_id"], "s1")
        self.assertEqual(s["visit_id"], "a1")
        self.assertEqual(len(s["dynamic"]["values"]), 24)

    def test_legacy_code_and_deduplicated_susceptibilities(self):
        self.assert_label(
            _patient(
                [
                    _culture(50),
                    _culture(50),
                    _diagnosis("99664", 9),
                ]
            ),
            1,
        )

    def test_no_documented_event_negative(self):
        self.assert_label(_patient(), 0)
        self.assert_label(_patient([_culture(49, None)]), 0)
        self.assert_label(_patient([_culture(80), _diagnosis()]), 0)

    def test_horizon_and_index_boundaries(self):
        self.assert_label(_patient([_culture(72), _diagnosis()]), 1)
        self.assert_label(_patient([_culture(72.0001), _diagnosis()]), 0)
        for hour in (1, 24, 47.9999):
            self.assertEqual(self.task(_patient([_culture(hour), _diagnosis()])), [])

    def test_uncorroborated_and_code_only_are_not_negatives(self):
        self.assertEqual(self.task(_patient([_diagnosis()])), [])
        self.assertEqual(self.task(_patient([_culture(52)])), [])
        self.assertEqual(
            self.task(
                _patient(
                    [
                        _culture(52),
                        _diagnosis("T83511D"),
                    ]
                )
            ),
            [],
        )
        self.assertEqual(
            self.task(
                _patient(
                    [
                        _culture(52),
                        _diagnosis("T83510A"),
                    ]
                )
            ),
            [],
        )

    def test_culture_specimen_group_ambiguity(self):
        cases = [
            [_culture(52, charttime=None)],
            [_culture(52, "MIXED FLORA")],
            [_culture(52, "CANDIDA ALBICANS")],
            [
                _culture(52, "E COLI"),
                _culture(52, "KLEBSIELLA"),
                _culture(52, "PROTEUS"),
            ],
            [_culture(52, micro_specimen_id=None)],
        ]
        for rows in cases:
            with self.subTest(rows=rows):
                self.assertEqual(self.task(_patient(rows + [_diagnosis()])), [])

    def test_non_urine_and_wrong_admission_are_ignored(self):
        self.assert_label(
            _patient(
                [
                    _culture(50, spec_type_desc="BLOOD"),
                    _culture(51, hadm_id="a2"),
                    _diagnosis(hadm_id="a2"),
                ]
            ),
            0,
        )

    def test_followup_and_age(self):
        for kwargs in [
            {"age": 17},
            {"age": None},
            {"outtime": 71},
            {"discharge": 71},
            {"procedures": [_procedure(end=24)]},
            {"procedures": [_procedure(statusdescription="Rewritten")]},
            {"procedures": [_procedure(itemid=226559)]},
        ]:
            with self.subTest(kwargs=kwargs):
                self.assertEqual(self.task(_patient(**kwargs)), [])
        self.assert_label(_patient(outtime=72, discharge=72), 0)

    def test_elapsed_dwell_and_device_removal(self):
        # Removed at 50h; culture after removal the same/next calendar day.
        self.assert_label(
            _patient([_culture(70), _diagnosis()], procedures=[_procedure(end=50)]), 1
        )
        # Removed before 48 elapsed hours, not qualifying.
        self.assertEqual(
            self.task(
                _patient(
                    [_culture(50), _diagnosis()], procedures=[_procedure(end=47.99)]
                )
            ),
            [],
        )
        # Adjacent fragments form one continuous documented episode.
        self.assert_label(
            _patient(
                [_culture(50), _diagnosis()],
                procedures=[_procedure(0, 20), _procedure(20, 60)],
            ),
            1,
        )
        # A gap must not merge two fragments into a continuous episode.
        self.assertEqual(
            self.task(
                _patient(
                    [_culture(50), _diagnosis()],
                    procedures=[_procedure(0, 30), _procedure(31, 60)],
                )
            ),
            [],
        )

    def test_leakage_and_fixed_hour_bins(self):
        s = self.assert_label(
            _patient(
                [_culture(52), _diagnosis()],
                labs=[
                    _lab(1, 2),
                    _lab(1.5, 4),
                    _lab(23.99, 7),
                    _lab(24, 800),
                    _lab(30, 900),
                    _lab(2, 700, available=24),
                    _lab(3, 600, available=22, hadm_id="a2"),
                    _lab(4, 500, storetime=None),
                    _lab(5, 400, valueuom="other"),
                    _lab(-1, 300),
                    _lab(6, 200, available=5),
                ],
            ),
            1,
        )
        x = np.asarray(s["dynamic"]["values"])
        self.assertEqual(x[1, 0], 3)
        self.assertEqual(x[23, 0], 7)
        self.assertEqual(np.count_nonzero(~np.isnan(x)), 2)
        self.assertEqual(
            set(s), {"patient_id", "visit_id", "stay_id", "dynamic", "static", "label"}
        )

    def test_declared_view_schemas(self):
        task = CAUTIPredictionMIMIC4
        self.assertEqual(task.default_view, "jagged")
        self.assertEqual(set(task.views), {"jagged", "dense", "events", "tabular"})
        for schema in task.views.values():
            self.assertEqual(set(schema), {"dynamic", "static"})

    @unittest.skipUnless(
        "view" in inspect.signature(BaseTask.__init__).parameters,
        "requires upstream task-views API (PR #1590); cohort tests still run",
    )
    def test_views_agree_on_samples(self):
        p = _patient([_culture(52), _diagnosis()])
        reference = self.task(p)[0]
        for view in ("jagged", "dense", "events", "tabular"):
            task = CAUTIPredictionMIMIC4(view=view)
            s = task(p)[0]
            self.assertEqual(task.view, view)
            self.assertEqual(set(task.input_schema), {"dynamic", "static"})
            self.assertEqual(s["label"], reference["label"])
            np.testing.assert_equal(
                s["dynamic"]["values"], reference["dynamic"]["values"]
            )
            self.assertEqual(s["static"], reference["static"])

    def test_missing_measured_features_excludes(self):
        self.assertEqual(self.task(_patient(labs=[])), [])
        self.assertEqual(self.task(_patient(labs=[_lab(30)])), [])


if __name__ == "__main__":
    unittest.main()
