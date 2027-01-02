# Authors: Shahmeerdv
# Paper: BEHRT: Transformer for Electronic Health Records (Li et al., 2020)
# Paper link: https://www.nature.com/articles/s41598-020-62922-y
# Description: Synthetic-data tests for the BEHRT next-visit diagnosis tasks.

"""Tests for the BEHRT next-visit diagnosis tasks. All data is synthetic."""

import unittest
from datetime import UTC, datetime

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BEHRT
from pyhealth.tasks import (
    BEHRTNextVisitDiagnosisMIMIC3,
    BEHRTNextVisitDiagnosisMIMIC4,
    NextVisitDiagnosisPredictionMIMIC3,
)
from pyhealth.tasks.behrt_next_visit_diagnosis import behrt_tokens

T1 = datetime(2100, 1, 1, tzinfo=UTC)
T2 = datetime(2100, 6, 1, tzinfo=UTC)
T3 = datetime(2101, 3, 1, tzinfo=UTC)
NAIVE = datetime(2100, 1, 1)


def make_patient(visits, birth=None, anchor=None, mimic4=False):
    """A synthetic Patient; ``visits`` is a list of (hadm_id, time, codes)."""
    rows = []
    if birth is not None:
        rows.append(
            {"event_type": "patients", "timestamp": None, "patients/dob": birth}
        )
    if anchor is not None:
        rows.append(
            {
                "event_type": "patients",
                "timestamp": None,
                "patients/anchor_age": anchor[0],
                "patients/anchor_year": anchor[1],
            }
        )
    for hadm_id, time, codes in visits:
        rows.append(
            {
                "event_type": "admissions",
                "timestamp": time,
                "admissions/hadm_id": hadm_id,
            }
        )
        for code in codes:
            row = {
                "event_type": "diagnoses_icd",
                "timestamp": time,
                "diagnoses_icd/hadm_id": hadm_id,
            }
            if mimic4:
                row["diagnoses_icd/icd_code"] = code
                row["diagnoses_icd/icd_version"] = "9"
            else:
                row["diagnoses_icd/icd9_code"] = code
            rows.append(row)
    frame = pl.DataFrame(rows, infer_schema_length=None)
    return Patient(patient_id="p1", data_source=frame)


VISITS = [
    ("h1", T1, ["4280", "25000"]),
    ("h2", T2, ["4019"]),
    ("h3", T3, ["5849", "4280"]),
]
BORN_1050 = datetime(2050, 1, 1)  # 50 years old at T1


class TestBehrtTokens(unittest.TestCase):
    def test_layout_and_alternating_segments(self):
        tokens, ages, segments = behrt_tokens(
            [(NAIVE, ["a", "b"], 50), (NAIVE, ["c"], 51), (NAIVE, ["d"], 52)]
        )
        self.assertEqual(
            tokens, ["[CLS]", "a", "b", "[SEP]", "c", "[SEP]", "d", "[SEP]"]
        )
        self.assertEqual(ages, [50, 50, 50, 50, 51, 51, 52, 52])
        self.assertEqual(segments, [0, 0, 0, 0, 1, 1, 0, 0])

    def test_oldest_visits_are_dropped_over_the_limit(self):
        history = [(NAIVE, ["a", "b"], 40), (NAIVE, ["c"], 41), (NAIVE, ["d"], 42)]
        tokens, ages, segments = behrt_tokens(history, max_tokens=6)
        self.assertEqual(tokens, ["[CLS]", "c", "[SEP]", "d", "[SEP]"])
        self.assertEqual(ages, [41, 41, 41, 42, 42])
        self.assertEqual(segments, [0, 0, 0, 1, 1])
        self.assertLessEqual(len(tokens), 6)

    def test_an_oversized_last_visit_keeps_its_last_codes_to_fit(self):
        tokens, ages, _ = behrt_tokens([(NAIVE, list("abcdef"), 60)], max_tokens=5)
        self.assertEqual(tokens, ["[CLS]", "d", "e", "f", "[SEP]"])
        self.assertEqual(len(tokens), len(ages))

    def test_rejects_a_limit_too_small_for_any_visit(self):
        with self.assertRaises(ValueError):
            behrt_tokens([(NAIVE, ["a"], 50)], max_tokens=2)


class TestBEHRTNextVisitDiagnosisMIMIC3(unittest.TestCase):
    def test_schemas(self):
        task = BEHRTNextVisitDiagnosisMIMIC3()
        self.assertEqual(
            task.input_schema,
            {"conditions": "sequence", "age": "tensor", "segment": "tensor"},
        )
        self.assertEqual(task.output_schema, {"next_conditions": "multilabel"})

    def test_sample_has_tokens_ages_segments_and_label(self):
        samples = BEHRTNextVisitDiagnosisMIMIC3()(make_patient(VISITS, birth=BORN_1050))
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(
            sample["conditions"],
            ["[CLS]", "4280", "25000", "[SEP]", "4019", "[SEP]"],
        )
        self.assertEqual(sample["age"], [50, 50, 50, 50, 50, 50])
        self.assertEqual(sample["segment"], [0, 0, 0, 0, 1, 1])
        self.assertEqual(sample["next_conditions"], ["5849", "4280"])
        self.assertEqual(sample["patient_id"], "p1")

    def test_age_grows_with_the_visit_date(self):
        late = [("h1", T1, ["a"]), ("h2", T3, ["b"]), ("h3", T3, ["c"])]
        sample = BEHRTNextVisitDiagnosisMIMIC3()(make_patient(late, BORN_1050))[0]
        self.assertEqual(sample["age"], [50, 50, 50, 51, 51])

    def test_same_cohort_and_label_as_the_plain_task(self):
        patient = make_patient(VISITS, birth=BORN_1050)
        plain = NextVisitDiagnosisPredictionMIMIC3()(patient)[0]
        behrt = BEHRTNextVisitDiagnosisMIMIC3()(patient)[0]
        self.assertEqual(behrt["next_conditions"], plain["next_conditions"])
        flat = [c for visit in plain["conditions"] for c in visit]
        self.assertEqual([t for t in behrt["conditions"] if t[0] != "["], flat)

    def test_ages_over_89_are_capped(self):
        sample = BEHRTNextVisitDiagnosisMIMIC3()(
            make_patient(VISITS, birth=datetime(1800, 1, 1))
        )[0]
        self.assertEqual(set(sample["age"]), {90})

    def test_no_birth_date_means_no_samples(self):
        self.assertEqual(BEHRTNextVisitDiagnosisMIMIC3()(make_patient(VISITS)), [])

    def test_all_prefixes_gives_one_sample_per_later_admission(self):
        task = BEHRTNextVisitDiagnosisMIMIC3(sample_mode="all_prefixes")
        samples = task(make_patient(VISITS, birth=BORN_1050))
        self.assertEqual(
            [s["next_conditions"] for s in samples], [["4019"], ["5849", "4280"]]
        )

    def test_min_visits_and_max_visits(self):
        patient = make_patient(VISITS, birth=BORN_1050)
        self.assertEqual(BEHRTNextVisitDiagnosisMIMIC3(min_visits=5)(patient), [])
        sample = BEHRTNextVisitDiagnosisMIMIC3(max_visits=1)(patient)[0]
        self.assertEqual(sample["conditions"], ["[CLS]", "4019", "[SEP]"])

    def test_max_tokens_caps_the_sequence(self):
        sample = BEHRTNextVisitDiagnosisMIMIC3(max_tokens=5)(
            make_patient(VISITS, birth=BORN_1050)
        )[0]
        self.assertLessEqual(len(sample["conditions"]), 5)
        self.assertEqual(
            len({len(sample[k]) for k in ("conditions", "age", "segment")}), 1
        )

    def test_rejects_a_tiny_token_limit(self):
        with self.assertRaises(ValueError):
            BEHRTNextVisitDiagnosisMIMIC3(max_tokens=2)

    def test_timezone_free_admission_times_work(self):
        naive = [("h1", NAIVE, ["a"]), ("h2", datetime(2100, 6, 1), ["b"])]
        sample = BEHRTNextVisitDiagnosisMIMIC3()(make_patient(naive, BORN_1050))[0]
        self.assertEqual(sample["age"], [50, 50, 50])


class TestBEHRTNextVisitDiagnosisMIMIC4(unittest.TestCase):
    def test_age_from_the_anchor_age_and_year(self):
        patient = make_patient(VISITS, anchor=(40, 2100), mimic4=True)
        sample = BEHRTNextVisitDiagnosisMIMIC4()(patient)[0]
        self.assertEqual(sample["age"], [40] * 6)
        late = [("h1", T1, ["a"]), ("h2", T3, ["b"]), ("h3", T3, ["c"])]
        sample = BEHRTNextVisitDiagnosisMIMIC4()(
            make_patient(late, anchor=(40, 2100), mimic4=True)
        )[0]
        self.assertEqual(sample["age"], [40, 40, 40, 41, 41])

    def test_ages_are_capped_and_missing_anchors_skip_the_patient(self):
        old = make_patient(VISITS, anchor=(91, 2100), mimic4=True)
        self.assertEqual(set(BEHRTNextVisitDiagnosisMIMIC4()(old)[0]["age"]), {90})
        self.assertEqual(
            BEHRTNextVisitDiagnosisMIMIC4()(make_patient(VISITS, mimic4=True)), []
        )


class TestWithBEHRTModel(unittest.TestCase):
    def test_samples_train_through_behrt(self):
        task = BEHRTNextVisitDiagnosisMIMIC3()
        samples = []
        for i in range(4):
            patient = make_patient(VISITS, birth=BORN_1050)
            for s in task(patient):
                samples.append({**s, "patient_id": f"p{i}"})
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=task.input_schema,
            output_schema=task.output_schema,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=4)))
        self.assertEqual(batch["conditions"].shape, batch["age"].shape)
        self.assertEqual(batch["conditions"].shape, batch["segment"].shape)
        model = BEHRT(dataset, embedding_dim=16, heads=2, num_layers=1)
        out = model(**batch)
        self.assertTrue(torch.isfinite(out["loss"]))


if __name__ == "__main__":
    unittest.main()
