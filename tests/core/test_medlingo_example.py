# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Tests: The MedLingo example: the --adjudication path, the H1 frequency
#   analysis and an offline run of the whole pipeline on synthetic items.

"""Fast tests for the MedLingo example script."""

import argparse
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples.medlingo_clinical_jargon_expansion_jargon_expansion_llm import (
    CONFIGURATIONS,
    SYNTHETIC_ITEMS,
    TINY_RANDOM_MODEL,
    adjudicate,
    frequency_analysis,
    load_adjudication,
    main,
    run_pipeline,
    write_synthetic_files,
)

MODEL = "org/model"
DECISIONS_CSV = (
    "model,item,string_match,adjudicated,reason\n"
    f"{MODEL},2,0,1,Latin form\n"
    f"{MODEL},4,0,1,synonym\n"
    "other/model,1,0,1,synonym\n"
)


def string_match_records(correct: list[int]) -> list[dict[str, int]]:
    return [
        {"item": item, "correct": score} for item, score in enumerate(correct, start=1)
    ]


class TestAdjudication(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.path = Path(self.folder.name) / "adjudication.csv"
        self.path.write_text(DECISIONS_CSV)

    def tearDown(self):
        self.folder.cleanup()

    def test_loads_only_the_requested_model(self):
        self.assertEqual(load_adjudication(self.path, MODEL), {2: (0, 1), 4: (0, 1)})

    def test_decisions_replace_string_match_scores(self):
        records = string_match_records([1, 0, 0, 0])
        summary = adjudicate(records, load_adjudication(self.path, MODEL))
        self.assertEqual(summary["adjudicated_accuracy"], 0.75)
        self.assertEqual(summary["adjudicated_items"], 2)
        self.assertEqual(summary["adjudication_mismatches"], 0)

    def test_warns_when_a_fresh_run_scores_differently(self):
        records = string_match_records([1, 1, 0, 0])
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            summary = adjudicate(records, load_adjudication(self.path, MODEL))
        self.assertEqual(summary["adjudication_mismatches"], 1)
        self.assertIn("items [2]", printed.getvalue())

    def test_missing_item_raises(self):
        records = string_match_records([1, 0, 0])
        with self.assertRaisesRegex(ValueError, r"\[4\] are not in this run"):
            adjudicate(records, load_adjudication(self.path, MODEL))

    def test_unknown_model_raises(self):
        with self.assertRaisesRegex(ValueError, "no rows for this model"):
            adjudicate(string_match_records([1]), load_adjudication(self.path, "x/y"))


class TestFrequencyAnalysis(unittest.TestCase):
    def test_accuracy_by_tercile_and_spearman(self):
        frequencies = {f"T{index}": float(index) for index in range(1, 7)}
        records = [
            {"term": f"t{index}", "correct": int(index > 3)} for index in range(1, 7)
        ]
        analysis = frequency_analysis(records, frequencies)
        self.assertEqual(analysis["accuracy_low_frequency"], 0.0)
        self.assertEqual(analysis["accuracy_mid_frequency"], 0.5)
        self.assertEqual(analysis["accuracy_high_frequency"], 1.0)
        self.assertGreater(analysis["spearman_frequency_correct"], 0.8)
        self.assertEqual(analysis["items_with_frequency"], 6)

    def test_spearman_is_skipped_when_every_answer_is_right(self):
        frequencies = {"A": 1.0, "B": 2.0, "C": 3.0}
        records = [{"term": term, "correct": 1} for term in "abc"]
        analysis = frequency_analysis(records, frequencies)
        self.assertNotIn("spearman_frequency_correct", analysis)
        self.assertEqual(analysis["items_with_frequency"], 3)

    def test_too_few_terms_with_frequency_returns_nothing(self):
        records = [{"term": "A", "correct": 1}, {"term": "B", "correct": 0}]
        self.assertEqual(frequency_analysis(records, {"A": 1.0, "B": 2.0}), {})


class TestSyntheticPipeline(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.root = Path(self.folder.name)

    def tearDown(self):
        self.folder.cleanup()

    def test_run_pipeline_writes_every_configuration(self):
        frequency_path = write_synthetic_files(self.root)
        output_dir = self.root / "results"
        arguments = argparse.Namespace(
            model=TINY_RANDOM_MODEL,
            max_new_tokens=4,
            batch_size=4,
            output_dir=str(output_dir),
            cache_dir=str(self.root / "cache"),
            adjudication=None,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            summaries = run_pipeline(arguments, self.root, frequency_path)
        names = [configuration.name for configuration in CONFIGURATIONS]
        self.assertEqual(list(summaries), names)
        saved = json.loads((output_dir / "summary.json").read_text())
        self.assertEqual(saved["model"], TINY_RANDOM_MODEL)
        self.assertEqual(list(saved["results"]), names)
        for name in names:
            summary = saved["results"][name]
            self.assertEqual(summary["items"], len(SYNTHETIC_ITEMS))
            self.assertEqual(summary["items_with_frequency"], len(SYNTHETIC_ITEMS))
            self.assertGreaterEqual(summary["accuracy"], 0.0)
            self.assertLessEqual(summary["accuracy"], 1.0)
            with (output_dir / f"{name}.csv").open(newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(
                [int(row["item"]) for row in rows],
                list(range(1, len(SYNTHETIC_ITEMS) + 1)),
            )
            self.assertEqual(
                [row["term"] for row in rows],
                [term for term, _, _, _ in SYNTHETIC_ITEMS],
            )

    def test_main_runs_offline_with_synthetic_flag(self):
        output_dir = self.root / "results"
        command = [
            "medlingo_example",
            "--synthetic",
            "--max-new-tokens",
            "4",
            "--output-dir",
            str(output_dir),
        ]
        with (
            mock.patch.object(sys, "argv", command),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            main()
        saved = json.loads((output_dir / "summary.json").read_text())
        self.assertEqual(saved["model"], TINY_RANDOM_MODEL)
        self.assertEqual(len(saved["results"]), len(CONFIGURATIONS))


if __name__ == "__main__":
    unittest.main()
