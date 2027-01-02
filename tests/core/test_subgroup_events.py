# Zhaojie Chai (ZhaojieC)
"""Small synthetic task-to-score tests, with no dataset access."""

import unittest
from datetime import datetime, timedelta

from pyhealth.benchmarks.subgroup_events import score_task, subgroup_row
from pyhealth.benchmarks.subgroups import subgroup_scores
from pyhealth.data import Event
from pyhealth.tasks import ReadmissionPredictionOMOP

T = datetime(2020, 6, 1)
DAY = timedelta(days=1)
TASK = "ReadmissionPredictionOMOP"


class Visits:
    patient_id = "p"

    def __init__(self, *events):
        self.events = list(events)

    def get_events(self, event_type, filters=()):
        return [
            e
            for e in self.events
            if e.event_type == event_type
            and all(
                op == "==" and e.attr_dict[field] == value
                for field, op, value in filters
            )
        ]


def encounter(i, start, end):
    return Event(
        "visit_occurrence", start, visit_occurrence_id=i, visit_end_datetime=str(end)
    )


def extract(patient, sample, task=TASK, clock=lambda e, k: T, groups=None):
    return subgroup_row(patient, sample, task, available=clock, categories=groups or {})


class TestSubgroupEvents(unittest.TestCase):
    def test_omop_task_to_original_scores(self):
        p = Visits(
            Event(
                "person",
                year_of_birth=1955,
                month_of_birth=6,
                day_of_birth=2,
                race_concept_id=0,
                gender_concept_id=123,
            )
        )
        for i, start in [(9, T), (4, T + 3 * DAY), (7, T + 40 * DAY)]:
            p.events.append(encounter(i, start, start + DAY))
            for stem, suffix in [
                ("condition", "occurrence"),
                ("procedure", "occurrence"),
                ("drug", "exposure"),
            ]:
                p.events.append(
                    Event(
                        f"{stem}_{suffix}",
                        start,
                        visit_occurrence_id=i,
                        **{f"{stem}_concept_id": "1"},
                    )
                )
        raw = ReadmissionPredictionOMOP()(p)
        self.assertEqual([r["readmission"] for r in raw], [1, 0])
        groups = {("person", "gender_concept_id", "123"): "G"}
        p.events.reverse()  # Attribution must not depend on encounter order.
        samples = []
        for r in raw:
            row, mask = extract(p, r, groups=groups)
            self.assertEqual(row["age_group"], "65-89")  # birthday on discharge
            self.assertEqual(
                mask,
                {"age_group": True, "sex": True, "race": False, "ethnicity": False},
            )
            self.assertEqual(
                (row, mask),
                extract(p, dict(r, readmission=1 - r["readmission"]), groups=groups),
            )
            self.assertNotIn("readmission", row)
            samples.append(dict(row, label=r["readmission"]))
        predictions = [
            {
                "patient_id": "p",
                "stay_id": "4",
                "as_of": "2020-06-05T00:00:00.000000",
                "prob": 0.2,
            },
            {
                "patient_id": "p",
                "stay_id": "9",
                "as_of": "2020-06-02T00:00:00.000000",
                "prob": 0.5,
            },
        ]
        result = subgroup_scores(samples, predictions, threshold=0.5)["groups"]
        wired = score_task(
            TASK,
            ((p, r) for r in reversed(raw)),
            predictions,
            threshold=0.5,
            available=lambda pid, e, k: T,
            categories=groups,
        )
        self.assertEqual(wired["groups"], result)
        self.assertEqual(result["sex"]["scores"]["G"]["acc"], 1)
        self.assertIsNone(result["race"]["scores"])
        with self.assertRaises(ValueError):
            subgroup_scores(
                samples,
                [predictions[0], dict(predictions[1], as_of=str(T))],
                threshold=0.5,
            )

    def test_equal_time_and_visibility(self):
        p = Visits(
            encounter(2, T, T + DAY),
            encounter(1, T, T + DAY),
            Event(
                "person",
                year_of_birth=1955,
                race_concept_id=11,
                ethnicity_concept_id=12,
                gender_concept_id=13,
            ),
        )
        mapping = {
            ("person", f + "_concept_id", str(i)): "approved"
            for i, f in enumerate(("race", "ethnicity", "gender"), 11)
        }

        def clock(e, field):
            if field == "race_concept_id":
                return T + DAY + timedelta(microseconds=1)
            if field == "ethnicity_concept_id":
                return None
            return T + DAY

        rows = [
            extract(p, {"patient_id": "p", "visit_id": i}, TASK, clock, mapping)
            for i in (1, 2)
        ]
        self.assertEqual(rows[0][0]["as_of"], rows[1][0]["as_of"])
        self.assertEqual([r["stay_id"] for r, _ in rows], ["1", "2"])
        self.assertEqual(
            rows[0][1],
            {"age_group": False, "sex": True, "race": False, "ethnicity": False},
        )
        p.events.append(p.events[0])
        for pid, i in [("p", 2), ("q", 1), ("p", 99)]:
            with self.assertRaises(ValueError):
                extract(p, {"patient_id": pid, "visit_id": i})

    def test_yaib_encounter_link(self):
        for version, field, attr in [
            (3, "icustay_id", "ethnicity"),
            (4, "stay_id", "race"),
        ]:
            p = Visits(
                Event("patients", dob="1720-01-01", anchor_age=91, anchor_year=2019),
                Event("admissions", T, hadm_id=7, **{attr: "B"}),
                Event("icustays", T, hadm_id=6, **{field: "12"}),
                Event("admissions", T, hadm_id=6, **{attr: "A"}),
            )
            sample = {"patient_id": "p", "stay_id": 12, "mortality": 1}
            task = f"YAIBMortalityMIMIC{version}"
            mapping = {("admissions", attr, k): k for k in ("A", "B")}
            row, mask = extract(p, sample, task, groups=mapping)
            self.assertEqual(row["as_of"], (T + DAY).isoformat(timespec="microseconds"))
            self.assertEqual((row[attr], row["age_group"]), ("A", "90+"))
            self.assertFalse(mask["sex"])
            _, mask = extract(p, sample, task, lambda e, k: T + 2 * DAY, mapping)
            self.assertFalse(any(mask.values()))

    def test_relative_clock(self):
        p = Visits(
            Event("patient", patientunitstayid=8, age="21"),
            Event("patient", patientunitstayid=9, age="> 89", gender="Male"),
        )
        sample = {"patient_id": "p", "stay_id": 9}
        row, mask = extract(
            p,
            sample,
            "YAIBMortalityEICU",
            lambda e, k: DAY if k == "age" else DAY + DAY,
            {("patient", "gender", "Male"): "M"},
        )
        self.assertEqual((row["as_of"], row["age_group"]), ("hour-24", "90+"))
        self.assertFalse(mask["sex"])
