"""Synthetic MIMIC-IV event fixtures only."""

import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

from pyhealth.tasks.asthma import AsthmaExacerbationMIMIC4


class Patient:
    patient_id = "synthetic"
    index = datetime(2020, 1, 1)

    def __init__(self):
        self.tables = {}
        self.visit(-1, 0, "J45.909")

    def add(self, table, day, **fields):
        event = SimpleNamespace(timestamp=self.index + timedelta(days=day), **fields)
        self.tables.setdefault(table, []).append(event)

    def visit(self, start, end, code, ed=False):
        table, dx, key = (
            ("edstays", "diagnosis", "stay_id") if ed
            else ("admissions", "diagnoses_icd", "hadm_id")
        )
        fields = {key: len(self.tables.get(table, [])) + 1}
        self.add(table, start, **fields)
        self.add(dx, end, icd_code=code, icd_version=9 if code[0] == "4" else 10,
                 **fields)

    def get_events(self, event_type):
        return self.tables.get(event_type, [])


class TestAsthma(unittest.TestCase):
    def setUp(self):
        self.patient = Patient()
        self.task = AsthmaExacerbationMIMIC4()

    def test_horizon_by_arrival(self):
        for day, label in [(1, 1), (90, 1), (90.001, 0)]:
            p = Patient()
            p.visit(day, day + 1, "J45.41", ed=True)
            self.assertEqual(self.task(p)[0]["label"], label)

    def test_history_or_index_event_excluded(self):
        for day in (-20, 0):
            p = Patient()
            p.visit(day, day + 1, "49392")
            self.assertEqual(self.task(p), [])

    def test_stable_only_and_unrelated(self):
        self.patient.visit(15, 16, "J45.990")
        self.patient.visit(20, 21, "J44.1")
        self.assertEqual(self.task(self.patient)[0]["label"], 0)

    def test_no_index(self):
        self.patient.tables.clear()
        self.patient.visit(1, 3, "J45902")
        self.assertEqual(self.task(self.patient), [])

    def test_features_unchanged_by_future(self):
        p = self.patient
        p.add("prescriptions", -1, drug="Budesonide")
        p.add("prescriptions", -182, drug="albuterol")
        before = self.task(p)[0]
        self.assertEqual(before["dynamic"]["values"][-1], [1, 0, 1, 0])
        self.assertEqual(sum(map(sum, before["dynamic"]["values"])), 2)
        p.add("prescriptions", 0, drug="salbutamol")
        p.add("prescriptions", 2, drug="albuterol")
        p.visit(2, 5, "493.91")
        after = self.task(p)[0]
        self.assertEqual(after["label"], 1)
        self.assertEqual(before["dynamic"], after["dynamic"])

    def test_single_sample_with_two_encounters(self):
        self.patient.visit(8, 9, "J4522", ed=True)
        self.patient.visit(9, 10, "J45901")
        self.assertEqual([s["label"] for s in self.task(self.patient)], [1])
