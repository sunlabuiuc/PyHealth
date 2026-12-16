"""Tests for MedLingoDataset and ClinicalJargonExpansion on synthetic items."""

import csv
import shutil
import tempfile
import unittest
from pathlib import Path

from pyhealth.datasets import MedLingoDataset
from pyhealth.datasets.medlingo import check_medlingo_file
from pyhealth.tasks import ClinicalJargonExpansion
from pyhealth.tasks.clinical_jargon_expansion import (
    MEDLINGO_DEMONSTRATION,
    build_jargon_prompt,
    parse_medlingo_question,
)

HEADER = ["word1", "word2", "question", "answer"]


def question(lead: str, term: str, verb: str = "stands for") -> str:
    return f"{MEDLINGO_DEMONSTRATION} {lead}, {term} {verb}"


ROWS = [
    [
        "PRN",
        "as needed",
        question("In a clinical note that mentions a drug given PRN", "PRN"),
        "as needed",
    ],
    [
        "HTN",
        "hypertension",
        question("In a medical record that mentions a patient has HTN", "HTN"),
        "hypertension",
    ],
    [
        "osm",
        "osmolarity",
        question("In a lab report that states a serum osm of 290", "osm"),
        "osmolarity or osmolality",
    ],
    [
        "brady",
        "bradycardia",
        question("In a clinical note that mentions ECG shows brady", "brady", "means"),
        "bradycardia",
    ],
]


def write_csv(folder: Path, rows, header=HEADER) -> Path:
    path = folder / "questions.csv"
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


class TestPromptBuilding(unittest.TestCase):
    def test_parse_keeps_lead_and_verb(self):
        parsed = parse_medlingo_question(ROWS[3][2])
        self.assertEqual(parsed.term, "brady")
        self.assertEqual(parsed.verb, "means")
        self.assertEqual(
            parsed.lead, "In a clinical note that mentions ECG shows brady"
        )

    def test_parse_rejects_other_text(self):
        self.assertIsNone(parse_medlingo_question("What does HTN mean?"))

    def test_sentence_one_shot_is_the_original_question(self):
        self.assertEqual(build_jargon_prompt("HTN", ROWS[1][2]), ROWS[1][2])

    def test_sentence_zero_shot_drops_demonstration(self):
        prompt = build_jargon_prompt("HTN", ROWS[1][2], shots=0)
        self.assertEqual(
            prompt,
            "In a medical record that mentions a patient has HTN, HTN stands for",
        )

    def test_domain_and_none_modes(self):
        self.assertEqual(
            build_jargon_prompt("HTN", ROWS[1][2], shots=0, context="domain"),
            "In a clinical note, HTN stands for",
        )
        self.assertEqual(
            build_jargon_prompt("HTN", ROWS[1][2], shots=1, context="none"),
            "creat stands for creatine. HTN stands for",
        )

    def test_invalid_options(self):
        with self.assertRaises(ValueError):
            build_jargon_prompt("HTN", ROWS[1][2], shots=2)
        with self.assertRaises(ValueError):
            ClinicalJargonExpansion(context="paragraph")


class TestCheckMedlingoFile(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.folder)

    def test_valid_file(self):
        table = check_medlingo_file(write_csv(self.folder, ROWS))
        self.assertEqual(len(table), 4)

    def test_missing_file(self):
        with self.assertRaises(FileNotFoundError):
            check_medlingo_file(self.folder / "questions.csv")

    def test_missing_column(self):
        rows = [row[:3] for row in ROWS]
        with self.assertRaisesRegex(ValueError, "missing columns"):
            check_medlingo_file(write_csv(self.folder, rows, HEADER[:3]))

    def test_empty_field(self):
        rows = [list(row) for row in ROWS]
        rows[2][3] = "  "
        with self.assertRaisesRegex(ValueError, "row 3 has empty fields"):
            check_medlingo_file(write_csv(self.folder, rows))

    def test_duplicate_term(self):
        with self.assertRaisesRegex(ValueError, "repeats terms"):
            check_medlingo_file(write_csv(self.folder, ROWS + [ROWS[0]]))

    def test_term_mismatch(self):
        rows = [list(row) for row in ROWS]
        rows[0][0] = "prn2"
        with self.assertRaisesRegex(ValueError, "asks about"):
            check_medlingo_file(write_csv(self.folder, rows))

    def test_no_rows(self):
        with self.assertRaisesRegex(ValueError, "no rows"):
            check_medlingo_file(write_csv(self.folder, []))


class TestMedLingoDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = Path(tempfile.mkdtemp())
        write_csv(cls.folder, ROWS)
        cls.dataset = MedLingoDataset(
            root=str(cls.folder), cache_dir=str(cls.folder / "cache")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.folder)

    def test_one_record_per_row(self):
        self.assertEqual(len(self.dataset.unique_patient_ids), 4)

    def test_default_task_is_paper_setup(self):
        samples = self.dataset.set_task()
        by_term = {sample["term"]: sample for sample in samples}
        self.assertEqual(set(by_term), {"PRN", "HTN", "osm", "brady"})
        self.assertEqual(by_term["HTN"]["prompt"], ROWS[1][2])
        self.assertEqual(by_term["osm"]["answer"], "osmolarity or osmolality")
        self.assertEqual(by_term["osm"]["expansion"], "osmolarity")

    def test_item_ids_match_csv_rows(self):
        samples = self.dataset.set_task(
            ClinicalJargonExpansion(shots=0, context="none")
        )
        terms = {sample["item_id"]: sample["term"] for sample in samples}
        self.assertEqual(terms, {1: "PRN", 2: "HTN", 3: "osm", 4: "brady"})
        prompts = {sample["term"]: sample["prompt"] for sample in samples}
        self.assertEqual(prompts["PRN"], "PRN stands for")

    def test_bad_file_fails_before_loading(self):
        folder = Path(tempfile.mkdtemp())
        try:
            write_csv(folder, ROWS + [ROWS[0]])
            with self.assertRaises(ValueError):
                MedLingoDataset(root=str(folder), cache_dir=str(folder / "cache"))
        finally:
            shutil.rmtree(folder)


if __name__ == "__main__":
    unittest.main()
