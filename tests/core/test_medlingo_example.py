"""Runs the MedLingo example pipeline offline on synthetic items."""

import argparse
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

EXAMPLE = (
    Path(__file__).parents[2]
    / "examples"
    / "medlingo_clinical_jargon_expansion_clinical_jargon_llm.py"
)


def load_example():
    spec = importlib.util.spec_from_file_location("medlingo_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMedLingoExample(unittest.TestCase):
    def test_synthetic_pipeline(self):
        module = load_example()
        output = Path(tempfile.mkdtemp())
        try:
            arguments = argparse.Namespace(
                root=None,
                model="unused",
                inventory=None,
                frequency_csv=None,
                adjudication=None,
                judge=None,
                configs=["s1_sentence", "s0_none", "s1_none_retrieval"],
                output_dir=str(output),
                cache_dir=str(output / "cache"),
                batch_size=2,
                max_new_tokens=4,
                max_candidates=3,
                dtype="float32",
                synthetic=True,
            )
            summaries = module.run(arguments)
            self.assertEqual(
                [item["configuration"] for item in summaries],
                ["s1_sentence", "s0_none", "s1_none_retrieval"],
            )
            retrieval = summaries[-1]
            self.assertAlmostEqual(retrieval["retrieval_coverage"], 0.6)
            self.assertAlmostEqual(retrieval["retrieval_recall"], 0.4)
            for item in summaries:
                self.assertEqual(item["n"], 5.0)
                self.assertTrue(0.0 <= item["ece"] <= 1.0)
            saved = json.loads((output / "summary.json").read_text())
            self.assertEqual(len(saved), 3)
            self.assertTrue((output / "s0_none.csv").is_file())
            self.assertIn("| s1_sentence |", (output / "summary.md").read_text())
        finally:
            shutil.rmtree(output)

    def test_frequency_analysis(self):
        module = load_example()
        records = [
            {"term": term, "correct": correct}
            for term, correct in [
                ("a", 0),
                ("b", 0),
                ("c", 1),
                ("d", 1),
                ("e", 1),
                ("f", 0),
            ]
        ]
        frequencies = {"a": 1, "b": 2, "c": 100, "d": 200, "e": 300, "f": 3}
        result = module.frequency_analysis(records, frequencies)
        self.assertGreater(result["spearman_rho"], 0.5)
        self.assertEqual(result["accuracy_high_frequency"], 1.0)
        self.assertEqual(result["accuracy_low_frequency"], 0.0)


if __name__ == "__main__":
    unittest.main()
