import shutil
import tempfile
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import OMOPDataset
from pyhealth.tasks import CEHRGPTTimelineOMOP, decode_cehrgpt_timeline

OMOP_ROOT = Path(__file__).parent.parent.parent / "test-resources" / "omop"
PROMPT = ["year:2020", "age:40", "8507", "8527"]


def _split(text):
    return text.split()


def _patient(rows, patient_id="p1"):
    """Builds a patient from ``(event_type, timestamp, attributes)`` rows."""
    columns = sorted({f"{kind}/{key}" for kind, _, attrs in rows for key in attrs})
    data = {
        "event_type": [kind for kind, _, _ in rows],
        "timestamp": [time for _, time, _ in rows],
    }
    for column in columns:
        kind, key = column.split("/", 1)
        data[column] = [
            attrs.get(key) if row_kind == kind else None for row_kind, _, attrs in rows
        ]
    schema = {column: pl.String for column in columns}
    schema.update({"event_type": pl.String, "timestamp": pl.Datetime("ms")})
    return Patient(patient_id, pl.DataFrame(data, schema=schema))


def _person(year="1980", gender="8507", race="8527"):
    return (
        "person",
        None,
        {"year_of_birth": year, "gender_concept_id": gender, "race_concept_id": race},
    )


def _visit(visit_id, concept, start, end=None, **extra):
    attrs = {
        "visit_occurrence_id": visit_id,
        "visit_concept_id": concept,
        "visit_end_datetime": (end or start).strftime("%Y-%m-%d %H:%M:%S"),
        **extra,
    }
    return ("visit_occurrence", start, attrs)


def _record(table, visit_id, concept, time):
    column = {
        "condition_occurrence": "condition_concept_id",
        "procedure_occurrence": "procedure_concept_id",
        "drug_exposure": "drug_concept_id",
    }[table]
    return (table, time, {"visit_occurrence_id": visit_id, column: concept})


def _tokens(rows):
    samples = CEHRGPTTimelineOMOP()(_patient(rows))
    return samples[0]["concept_ids"] if samples else None


class TestCEHRGPTTimelineOMOP(unittest.TestCase):
    def test_outpatient_then_inpatient(self):
        rows = [
            _person(),
            _visit("v1", "9202", datetime(2020, 3, 1, 9)),
            _record("condition_occurrence", "v1", "320128", datetime(2020, 3, 1, 9)),
            _record("drug_exposure", "v1", "1112807", datetime(2020, 3, 1, 9)),
            _record("procedure_occurrence", "v1", "2000", datetime(2020, 3, 1, 8)),
            _record("condition_occurrence", "v1", "320128", datetime(2020, 3, 1, 10)),
            _record("condition_occurrence", "v1", "0", datetime(2020, 3, 1, 9)),
            _record("condition_occurrence", "v1", "-5", datetime(2020, 3, 1, 9)),
            _record("condition_occurrence", "v1", "n/a", datetime(2020, 3, 1, 9)),
            _record("condition_occurrence", None, "4000", datetime(2020, 3, 1, 9)),
            _visit("v2", "9201", datetime(2020, 4, 15), datetime(2020, 4, 19, 12)),
            _record("condition_occurrence", "v2", "4329847", datetime(2020, 4, 15)),
            _record("drug_exposure", "v2", "1310149", datetime(2020, 4, 17, 6)),
            _record("drug_exposure", "v2", "1310149", datetime(2020, 4, 17, 9)),
        ]
        expected = (
            "year:2020 age:40 8507 8527 "
            "[VS] 9202 2000 320128 1112807 [VE] D45 "
            "[VS] 9201 4329847 i-D2 1310149 i-D2 [VE] [END]"
        )
        self.assertEqual(_tokens(rows), _split(expected))

    def test_gap_counts_from_inpatient_end(self):
        rows = [
            _person(),
            _visit("v1", "9201", datetime(2020, 1, 1), datetime(2020, 1, 5)),
            _visit("v2", "9202", datetime(2020, 1, 8)),
        ]
        self.assertEqual(
            _tokens(rows)[4:],
            _split("[VS] 9201 i-D4 [VE] D3 [VS] 9202 [VE] [END]"),
        )

    def test_long_gap_and_overlapping_visits(self):
        rows = [
            _person(),
            _visit("v1", "9201", datetime(2020, 1, 1), datetime(2020, 1, 10)),
            _visit("v2", "9202", datetime(2020, 1, 5)),
            _visit("v3", "9202", datetime(2024, 1, 5)),
        ]
        tokens = _tokens(rows)
        self.assertEqual(tokens[tokens.index("[VE]") + 1], "D0")
        self.assertEqual(tokens[-5], "LT")
        last = decode_cehrgpt_timeline(tokens)["visits"][-1]
        # LT decodes as 1095 days, whatever the real gap (1456 days here).
        self.assertEqual(last["start_date"], date(2020, 1, 10) + timedelta(1095))

    def test_overlapping_visits_do_not_shift_later_dates(self):
        rows = [
            _person(),
            _visit("v1", "9201", datetime(2020, 1, 1), datetime(2020, 1, 30)),
            _visit("v2", "9202", datetime(2020, 1, 5)),
            _visit("v3", "9201", datetime(2020, 1, 20), datetime(2020, 2, 10)),
            _record("drug_exposure", "v3", "7", datetime(2020, 1, 25)),
            _visit("v4", "9202", datetime(2020, 3, 1)),
        ]
        person = decode_cehrgpt_timeline(_tokens(rows))
        dates = [(v["start_date"], v["end_date"]) for v in person["visits"]]
        self.assertEqual(
            dates,
            [
                (date(2020, 1, 1), date(2020, 1, 30)),
                (date(2020, 1, 30), date(2020, 1, 30)),
                (date(2020, 1, 30), date(2020, 2, 10)),
                (date(2020, 3, 1), date(2020, 3, 1)),
            ],
        )
        self.assertEqual(person["visits"][2]["events"], [(date(2020, 1, 30), 7)])

    def test_repeated_visit_rows_count_once(self):
        visit = _visit("v1", "9202", datetime(2020, 1, 1))
        self.assertEqual(_tokens([_person(), visit, visit]).count("[VS]"), 1)

    def test_inpatient_records_outside_the_stay_are_clamped(self):
        rows = [
            _person(),
            _visit("v1", "262", datetime(2020, 1, 2), datetime(2020, 1, 4)),
            _record("condition_occurrence", "v1", "11", datetime(2020, 1, 1)),
            _record("condition_occurrence", "v1", "12", datetime(2020, 1, 9)),
        ]
        self.assertEqual(
            _tokens(rows)[4:],
            ["[VS]", "262", "11", "i-D2", "12", "[VE]", "[END]"],
        )

    def test_discharge_token_from_either_cdm_version(self):
        for column in ("discharge_to_concept_id", "discharged_to_concept_id"):
            with self.subTest(column=column):
                rows = [
                    _person(),
                    _visit("v1", "9201", datetime(2020, 1, 1), **{column: "8536"}),
                ]
                self.assertEqual(
                    _tokens(rows)[4:],
                    ["[VS]", "9201", "discharge:8536", "[VE]", "[END]"],
                )

    def test_outpatient_visit_has_no_discharge_token(self):
        rows = [
            _person(),
            _visit("v1", "9202", datetime(2020, 1, 1), discharge_to_concept_id="8536"),
        ]
        self.assertNotIn("discharge:8536", _tokens(rows))

    def test_missing_demographics_and_visit_concept_are_zero(self):
        rows = [
            _person(gender=None, race=""),
            _visit("v1", None, datetime(2020, 1, 1)),
        ]
        self.assertEqual(
            _tokens(rows),
            _split("year:2020 age:40 0 0 [VS] 0 [VE] [END]"),
        )

    def test_patients_without_a_timeline_give_no_sample(self):
        visit = _visit("v1", "9202", datetime(2020, 1, 1))
        self.assertIsNone(_tokens([_person()]))
        self.assertIsNone(_tokens([visit]))
        self.assertIsNone(_tokens([_person(year=None), visit]))
        self.assertIsNone(_tokens([_person(year="0"), visit]))

    def test_timeline_decodes_to_the_visit_dates(self):
        rows = [
            _person(),
            _visit("v1", "9202", datetime(2020, 3, 1)),
            _visit("v2", "9201", datetime(2020, 4, 15), datetime(2020, 4, 19)),
            _record("drug_exposure", "v2", "7", datetime(2020, 4, 17)),
            _visit("v3", "9202", datetime(2020, 5, 2)),
        ]
        person = decode_cehrgpt_timeline(_tokens(rows))
        self.assertEqual(person["year_of_birth"], 1980)
        offsets = [
            (
                (v["start_date"] - date(2020, 1, 1)).days,
                (v["end_date"] - date(2020, 1, 1)).days,
            )
            for v in person["visits"]
        ]
        real = [(60, 60), (105, 109), (122, 122)]
        shift = real[0][0]
        self.assertEqual(offsets, [(s - shift, e - shift) for s, e in real])
        self.assertEqual(person["visits"][1]["events"], [(date(2020, 2, 17), 7)])


class TestDecodeCEHRGPTTimeline(unittest.TestCase):
    def test_decodes_visits_and_discharge(self):
        person = decode_cehrgpt_timeline(
            PROMPT
            + _split("[VS] 9201 11 i-D2 12 discharge:8536 [VE] LT [VS] 9202 [VE]")
        )
        self.assertEqual(
            (person["gender_concept_id"], person["race_concept_id"]), (8507, 8527)
        )
        first, second = person["visits"]
        self.assertEqual(
            first["events"], [(date(2020, 1, 1), 11), (date(2020, 1, 3), 12)]
        )
        self.assertEqual(first["end_date"], date(2020, 1, 3))
        self.assertEqual(first["discharge_concept_id"], 8536)
        self.assertEqual(second["start_date"], date(2023, 1, 2))
        self.assertIsNone(second["discharge_concept_id"])

    def test_rejects_broken_timelines(self):
        visit = ["[VS]", "9202", "11", "[VE]"]
        broken = {
            "short prompt": ["year:2020", "age:40"],
            "no year": ["2020", "age:40", "8507", "8527"] + visit,
            "bad age": ["year:2020", "age:x", "8507", "8527"] + visit,
            "born before year 1": ["year:5", "age:10", "8507", "8527"] + visit,
            "non-decimal digit": ["year:2020", "age:40", "²", "8527"] + visit,
            "no visit": PROMPT,
            "only end": PROMPT + ["[END]"],
            "open visit": PROMPT + ["[VS]", "9202", "11"],
            "visit without concept": PROMPT + ["[VS]", "[VE]"],
            "concept outside visit": PROMPT + ["11"] + visit,
            "time token in visit": PROMPT + ["[VS]", "9202", "D3", "[VE]"],
            "inpatient mark in outpatient": PROMPT + ["[VS]", "9202", "i-D1", "[VE]"],
            "inpatient mark outside visit": PROMPT + ["i-D1"] + visit,
            "outpatient discharge": PROMPT + ["[VS]", "9202", "discharge:1", "[VE]"],
            "record after discharge": PROMPT + _split("[VS] 9201 discharge:1 11 [VE]"),
            "nested visit": PROMPT + ["[VS]", "9202", "[VS]", "9202", "[VE]"],
            "end in the middle": PROMPT + visit + ["[END]"] + visit,
            "unknown token": PROMPT + ["[VS]", "9202", "<unk>", "[VE]"],
            "past the last date": _split(
                "year:9999 age:1 8507 8527 [VS] 9202 [VE] D400 [VS] 9202 [VE]"
            ),
            "huge gap": PROMPT + visit + ["D" + "9" * 30] + visit,
            "gap before first visit": PROMPT + ["D3"] + visit,
            "no gap between visits": PROMPT + visit + visit,
            "two gaps": PROMPT + visit + ["D3", "D4"] + visit,
            "trailing gap": PROMPT + visit + ["D3"],
            "marks in a row": PROMPT + _split("[VS] 9201 i-D1 i-D2 [VE]"),
            "zero-day mark": PROMPT + _split("[VS] 9201 11 i-D0 12 [VE]"),
            "concept zero": PROMPT + _split("[VS] 9202 0 [VE]"),
            "gap over 1080 days": PROMPT + visit + ["D1081"] + visit,
            "mark over 1080 days": PROMPT + _split("[VS] 9201 i-D1081 [VE]"),
        }
        for name, tokens in broken.items():
            with self.subTest(name):
                self.assertIsNone(decode_cehrgpt_timeline(tokens))


class TestCEHRGPTTimelineOMOPDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cache_dir = tempfile.mkdtemp()
        dataset = OMOPDataset(
            root=str(OMOP_ROOT),
            tables=["condition_occurrence", "procedure_occurrence", "drug_exposure"],
            cache_dir=cls.cache_dir,
            num_workers=1,
        )
        cls.dataset = dataset
        cls.samples = dataset.set_task(CEHRGPTTimelineOMOP(), num_workers=1)

    @classmethod
    def tearDownClass(cls):
        cls.samples.close()
        shutil.rmtree(cls.cache_dir, ignore_errors=True)

    def test_every_patient_with_visits_gets_a_decodable_timeline(self):
        task = CEHRGPTTimelineOMOP()
        with_visits = [
            patient_id
            for patient_id in self.dataset.unique_patient_ids
            if self.dataset.get_patient(patient_id).get_events("visit_occurrence")
        ]
        self.assertEqual(len(self.samples), len(with_visits))
        for patient_id in with_visits:
            tokens = task(self.dataset.get_patient(patient_id))[0]["concept_ids"]
            self.assertIsNotNone(decode_cehrgpt_timeline(tokens), patient_id)

    def test_vocabulary_has_the_timeline_tokens(self):
        vocab = self.samples.input_processors["concept_ids"].vocab.token_to_id
        self.assertIn("[VS]", vocab)
        self.assertIn("[END]", vocab)
        self.assertTrue(any(token.startswith("year:") for token in vocab))


if __name__ == "__main__":
    unittest.main()
