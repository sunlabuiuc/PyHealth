# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Tests: MedLingo loading, validation and download, and ClinicalJargonExpansion
#   prompts and labels, all on synthetic items.

"""Fast synthetic tests for MedLingoDataset and ClinicalJargonExpansion."""

import csv
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import MedLingoDataset, medlingo
from pyhealth.tasks import ClinicalJargonExpansion
from pyhealth.tasks.clinical_jargon_expansion import (
    DEMONSTRATION_WITH_CONTEXT,
    accepted_expansions_for,
    build_jargon_prompt,
    strip_demonstration,
)

COLUMNS = ["word1", "word2", "question", "answer"]


def synthetic_question(term: str, sentence: str) -> str:
    target = f"In a note that mentions {sentence}, {term} stands for"
    return f"{DEMONSTRATION_WITH_CONTEXT} {target}"


def synthetic_rows() -> list[dict[str, str]]:
    return [
        {
            "word1": "PRN",
            "word2": "as needed",
            "question": synthetic_question("PRN", "a pain pill given PRN"),
            "answer": "as needed",
        },
        {
            "word1": "HTN",
            "word2": "hypertension",
            "question": synthetic_question("HTN", "a history of HTN"),
            "answer": "hypertension",
        },
        {
            "word1": "EOMI",
            "word2": "extraocular movements intact",
            "question": synthetic_question("EOMI", "an eye exam with EOMI"),
            "answer": "extraocular movements",
        },
    ]


def write_questions_csv(
    folder: Path, rows: list[dict[str, str]], columns: list[str] = COLUMNS
) -> None:
    with (folder / "questions.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def patient_from_row(row: dict[str, str]) -> Patient:
    return Patient(
        "0",
        pl.DataFrame(
            [
                {
                    "patient_id": "0",
                    "event_type": "questions",
                    "timestamp": None,
                    **{f"questions/{name}": value for name, value in row.items()},
                }
            ]
        ),
    )


class TestClinicalJargonPrompts(unittest.TestCase):
    def test_strip_demonstration_removes_only_the_shared_example(self):
        question = synthetic_question("PRN", "a pain pill given PRN")
        self.assertEqual(
            strip_demonstration(question),
            "In a note that mentions a pain pill given PRN, PRN stands for",
        )
        self.assertEqual(strip_demonstration("  HTN stands for "), "HTN stands for")

    def test_four_prompt_variants(self):
        question = synthetic_question("HTN", "a history of HTN")
        one_shot_context = build_jargon_prompt("HTN", question, 1, True)
        zero_shot_context = build_jargon_prompt("HTN", question, 0, True)
        one_shot_term_only = build_jargon_prompt("HTN", question, 1, False)
        zero_shot_term_only = build_jargon_prompt("HTN", question, 0, False)
        self.assertEqual(one_shot_context, question)
        self.assertEqual(
            zero_shot_context,
            "In a note that mentions a history of HTN, HTN stands for",
        )
        self.assertEqual(
            one_shot_term_only,
            "In a clinical note, creat stands for creatine. "
            "In a clinical note, HTN stands for",
        )
        self.assertEqual(zero_shot_term_only, "In a clinical note, HTN stands for")
        for prompt in (one_shot_context, zero_shot_context, one_shot_term_only):
            self.assertTrue(prompt.endswith("HTN stands for"))

    def test_invalid_shots(self):
        with self.assertRaises(ValueError):
            ClinicalJargonExpansion(shots=2)
        with self.assertRaises(ValueError):
            build_jargon_prompt("HTN", "", shots=-1, context=False)

    def test_task_names_differ_per_configuration(self):
        names = {
            ClinicalJargonExpansion(shots=shots, context=context).task_name
            for shots in (0, 1)
            for context in (True, False)
        }
        self.assertEqual(len(names), 4)


class TestClinicalJargonExpansionTask(unittest.TestCase):
    def test_sample_fields_and_accepted_expansions(self):
        row = synthetic_rows()[2]
        samples = ClinicalJargonExpansion(shots=0)(patient_from_row(row))
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["term"], "EOMI")
        self.assertEqual(sample["expansion"], "extraocular movements")
        self.assertEqual(
            sample["accepted_expansions"],
            ["extraocular movements", "extraocular movements intact"],
        )
        self.assertFalse(sample["prompt"].startswith(DEMONSTRATION_WITH_CONTEXT))

    def test_same_answer_and_expansion_are_not_repeated(self):
        samples = ClinicalJargonExpansion()(patient_from_row(synthetic_rows()[0]))
        self.assertEqual(samples[0]["accepted_expansions"], ["as needed"])

    def test_alternatives_joined_by_or_are_accepted_separately(self):
        self.assertEqual(
            accepted_expansions_for("tracheotomy or tracheostomy", "tracheotomy"),
            ["tracheotomy or tracheostomy", "tracheotomy", "tracheostomy"],
        )
        self.assertEqual(
            accepted_expansions_for("drip or drop", "guttae"),
            ["drip or drop", "drip", "drop", "guttae"],
        )
        self.assertEqual(accepted_expansions_for("hypertension", ""), ["hypertension"])

    def test_record_without_answer_is_skipped(self):
        row = dict(synthetic_rows()[0], answer="")
        self.assertEqual(ClinicalJargonExpansion()(patient_from_row(row)), [])


class TestMedLingoDataset(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.cache = self.folder / "cache"

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def load_patients(self, dataset: MedLingoDataset) -> list[Patient]:
        frame = pl.from_pandas(
            dataset.load_table("questions").compute(scheduler="synchronous")
        )
        return [
            Patient(str(key[0]), partition)
            for key, partition in frame.partition_by("patient_id", as_dict=True).items()
        ]

    def test_loads_one_record_per_row(self):
        write_questions_csv(self.folder, synthetic_rows())
        dataset = MedLingoDataset(root=str(self.folder), cache_dir=self.cache)
        self.assertEqual(dataset.dataset_name, "medlingo")
        patients = self.load_patients(dataset)
        self.assertEqual(len(patients), 3)
        terms = set()
        for patient in patients:
            events = patient.get_events("questions")
            self.assertEqual(len(events), 1)
            self.assertIsNone(events[0].timestamp)
            terms.add(events[0].word1)
        self.assertEqual(terms, {"PRN", "HTN", "EOMI"})
        self.assertEqual(dataset.default_task.shots, 1)
        self.assertTrue(dataset.default_task.context)

    def test_dataset_to_task_samples(self):
        write_questions_csv(self.folder, synthetic_rows())
        dataset = MedLingoDataset(root=str(self.folder), cache_dir=self.cache)
        task = ClinicalJargonExpansion(shots=0, context=False)
        samples = [
            sample
            for patient in self.load_patients(dataset)
            for sample in task(patient)
        ]
        by_term = {sample["term"]: sample for sample in samples}
        self.assertEqual(set(by_term), {"PRN", "HTN", "EOMI"})
        self.assertEqual(by_term["HTN"]["prompt"], "In a clinical note, HTN stands for")
        self.assertEqual(by_term["HTN"]["expansion"], "hypertension")
        self.assertEqual(len({sample["patient_id"] for sample in samples}), 3)

    def test_missing_file(self):
        with self.assertRaisesRegex(FileNotFoundError, "questions.csv.*download=True"):
            MedLingoDataset(root=str(self.folder), cache_dir=self.cache)

    def test_missing_column(self):
        write_questions_csv(
            self.folder, synthetic_rows(), columns=["word1", "word2", "question"]
        )
        with self.assertRaisesRegex(ValueError, "missing columns.*answer"):
            MedLingoDataset(root=str(self.folder), cache_dir=self.cache)

    def test_empty_field(self):
        rows = synthetic_rows()
        rows[1]["question"] = "  "
        write_questions_csv(self.folder, rows)
        with self.assertRaisesRegex(ValueError, "line 3 has empty fields.*question"):
            MedLingoDataset(root=str(self.folder), cache_dir=self.cache)

    def test_duplicate_item(self):
        rows = synthetic_rows()
        write_questions_csv(self.folder, [*rows, rows[0]])
        with self.assertRaisesRegex(ValueError, "line 5 duplicates line 2"):
            MedLingoDataset(root=str(self.folder), cache_dir=self.cache)

    def test_empty_file(self):
        write_questions_csv(self.folder, [])
        with self.assertRaisesRegex(ValueError, "no rows"):
            MedLingoDataset(root=str(self.folder), cache_dir=self.cache)


class TestMedLingoDownload(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.root = self.folder / "nested" / "medlingo"
        self.cache = self.folder / "cache"
        source = self.folder / "source"
        source.mkdir()
        write_questions_csv(source, synthetic_rows())
        self.synthetic_bytes = (source / "questions.csv").read_bytes()
        self.synthetic_sha256 = hashlib.sha256(self.synthetic_bytes).hexdigest()

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def fake_download(self, content: bytes):
        def download(url: str, path: str) -> str:
            Path(path).write_bytes(content)
            return path

        return mock.patch.object(medlingo, "download_file", side_effect=download)

    def leftover_files(self) -> list[str]:
        return sorted(path.name for path in self.root.glob("*.download"))

    def test_url_is_pinned_to_a_commit(self):
        self.assertEqual(len(medlingo.MEDLINGO_COMMIT), 40)
        self.assertIn(medlingo.MEDLINGO_COMMIT, medlingo.MEDLINGO_URL)
        self.assertTrue(medlingo.MEDLINGO_URL.endswith("MedLingo/questions.csv"))
        self.assertEqual(len(medlingo.MEDLINGO_SHA256), 64)

    def test_downloads_missing_file_into_root(self):
        with (
            self.fake_download(self.synthetic_bytes) as download_file,
            mock.patch.object(medlingo, "MEDLINGO_SHA256", self.synthetic_sha256),
        ):
            dataset = MedLingoDataset(
                root=str(self.root), cache_dir=self.cache, download=True
            )
        download_file.assert_called_once()
        self.assertEqual(download_file.call_args.args[0], medlingo.MEDLINGO_URL)
        self.assertEqual(
            (self.root / "questions.csv").read_bytes(), self.synthetic_bytes
        )
        self.assertEqual(self.leftover_files(), [])
        self.assertEqual(dataset.dataset_name, "medlingo")

    def test_existing_file_is_not_downloaded_again(self):
        self.root.mkdir(parents=True)
        write_questions_csv(self.root, synthetic_rows())
        with self.fake_download(b"unused") as download_file:
            MedLingoDataset(root=str(self.root), cache_dir=self.cache, download=True)
        download_file.assert_not_called()

    def test_checksum_mismatch_leaves_nothing_behind(self):
        with (
            self.fake_download(b"word1,word2,question,answer\nX,y,z,y\n"),
            self.assertRaisesRegex(ValueError, "SHA-256"),
        ):
            MedLingoDataset(root=str(self.root), cache_dir=self.cache, download=True)
        self.assertFalse((self.root / "questions.csv").exists())
        self.assertEqual(self.leftover_files(), [])


if __name__ == "__main__":
    unittest.main()
