# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Tests: The --adjudication path of the MedLingo example, which turns
#   string-match records into the adjudicated accuracy.

"""Fast tests for the MedLingo example's adjudication."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from examples.medlingo_clinical_jargon_expansion_jargon_expansion_llm import (
    adjudicate,
    load_adjudication,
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


if __name__ == "__main__":
    unittest.main()
