"""Tests for SleepQADataset using tiny synthetic SleepQA fixtures.

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)
Paper: Bojic et al., "SleepQA: A Health Coaching Dataset on Sleep for
Extractive Question Answering", ML4H 2022 Workshop.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pyhealth.datasets import SleepQADataset
from pyhealth.datasets.sleepqa import (
    METADATA_FILENAME,
    _find_answer_start,
    _normalize_for_match,
    _resolve_data_dir,
    build_sleepqa_metadata,
)
from pyhealth.tasks import SleepQAExtractiveQA
from tests.core.sleepqa_test_utils import LABELS, make_sleepqa_root


class TestSleepQAHelpers(unittest.TestCase):
    def test_find_answer_start_exact_and_count(self):
        self.assertEqual(_find_answer_start("sleep 7 hours, then 7 more", "7"), (6, 2))

    def test_find_answer_start_case_insensitive_fallback(self):
        self.assertEqual(_find_answer_start("Deep Sleep", "deep sleep"), (0, 1))

    def test_find_answer_start_missing_or_empty(self):
        self.assertEqual(_find_answer_start("abc", "xyz"), (-1, 0))
        self.assertEqual(_find_answer_start("abc", ""), (-1, 0))

    def test_normalize_for_match(self):
        self.assertEqual(
            _normalize_for_match("Alzheimer\u2019s  Disease"), "alzheimer's disease"
        )


class TestSleepQADataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root = make_sleepqa_root(cls.tmp)
        cls.dataset = SleepQADataset(root=str(cls.root), cache_dir=cls.tmp / "cache")
        _ = cls.dataset.unique_patient_ids  # build the event cache once, up front

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_metadata_file_written_and_loaded(self):
        self.assertTrue((self.root / METADATA_FILENAME).is_file())
        self.assertEqual(len(self.dataset.unique_patient_ids), len(LABELS))

    def test_unlabeled_passage_is_not_a_patient(self):
        self.assertNotIn("4", self.dataset.unique_patient_ids)

    def test_event_fields(self):
        patient = self.dataset.get_patient("2")
        events = patient.get_events(event_type="sleepqa")
        self.assertEqual(len(events), 1)
        event = events[0]
        self.assertEqual(event.split, "dev")
        self.assertEqual(event.question, "how many hours do teenagers need at minimum?")
        self.assertEqual(event.answer, "7 hours")
        self.assertEqual(event.n_answer_occurrences, "2")

    def test_answer_offsets_point_to_answer(self):
        for pid in self.dataset.unique_patient_ids:
            event = self.dataset.get_patient(pid).get_events(event_type="sleepqa")[0]
            start = int(event.answer_start)
            self.assertEqual(
                event.passage[start : start + len(event.answer)], event.answer
            )

    def test_default_task(self):
        self.assertIsInstance(self.dataset.default_task, SleepQAExtractiveQA)


class TestSleepQAMetadata(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.root = make_sleepqa_root(self.tmp)

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_rows_columns_and_splits(self):
        df = build_sleepqa_metadata(str(self.root))
        self.assertEqual(len(df), len(LABELS))
        self.assertEqual(
            df["split"].tolist(), ["train", "train", "dev", "test", "test"]
        )
        self.assertEqual(df["passage_id"].tolist(), ["0", "1", "2", "3", "5"])

    def test_five_way_references(self):
        df = build_sleepqa_metadata(str(self.root)).set_index("passage_id")
        refs = json.loads(df.loc["1", "reference_answers"])
        self.assertEqual(refs[0], "that it's time to sleep")  # original first
        self.assertIn("a hormone", refs)
        # alternates identical after normalization are dropped
        self.assertEqual(len(refs), len({_normalize_for_match(r) for r in refs}))
        # passages without 5-way annotations only keep the original answer
        self.assertEqual(
            json.loads(df.loc["0", "reference_answers"]), ["seven to nine hours"]
        )

    def test_orphan_agreement_rows_ignored(self):
        df = build_sleepqa_metadata(str(self.root))
        self.assertNotIn("999", df["passage_id"].tolist())

    def test_works_without_agreement_file(self):
        shutil.rmtree(self.root / "agreement")
        df = build_sleepqa_metadata(str(self.root))
        self.assertEqual(len(json.loads(df.iloc[1]["reference_answers"])), 1)

    def test_repository_folder_is_accepted_as_root(self):
        self.assertEqual(_resolve_data_dir(str(self.tmp)), self.root)

    def test_missing_files_raise(self):
        (self.root / "training" / "oracle" / "sleep-test.json").unlink()
        with self.assertRaises(FileNotFoundError):
            build_sleepqa_metadata(str(self.root))
        with self.assertRaises(FileNotFoundError):
            _resolve_data_dir(str(self.tmp / "nowhere"))


if __name__ == "__main__":
    unittest.main()
