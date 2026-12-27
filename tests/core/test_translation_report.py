"""Tests of the RQ7 translation report, on synthetic results."""

import json
import math
import tempfile
import unittest
from pathlib import Path

from pyhealth.benchmarks.translation_report import load_results, ranking_tau


def write_result(root, dataset, task, model, auroc):
    folder = Path(root) / dataset / task / model
    folder.mkdir(parents=True)
    data = {
        "version": "v1",
        "metrics": {"roc_auc": {"mean": auroc, "std": 0.0}},
        "metadata": {"seeds": {"42": {"metrics": {"roc_auc": auroc}}}},
    }
    (folder / "result.json").write_text(json.dumps(data))
    return folder / "result.json"


class TestLoadResults(unittest.TestCase):
    def test_reads_dataset_task_and_model_from_the_path(self):
        with tempfile.TemporaryDirectory() as root:
            write_result(root, "mimic4", "mortality", "rnn", 0.8)
            write_result(root, "mimic4", "dka", "rnn", 0.7)
            results = load_results(root)
        self.assertEqual([r.task for r in results], ["dka", "mortality"])
        self.assertEqual(results[1].dataset, "mimic4")
        self.assertEqual(results[1].seeds["42"]["metrics"]["roc_auc"], 0.8)

    def test_rejects_a_file_without_seeds(self):
        with tempfile.TemporaryDirectory() as root:
            path = write_result(root, "mimic4", "mortality", "rnn", 0.8)
            path.write_text(json.dumps({"metrics": {}, "metadata": {}}))
            with self.assertRaisesRegex(ValueError, "metadata.seeds"):
                load_results(root)


class TestRankingTau(unittest.TestCase):
    def test_same_and_reversed_rankings(self):
        scores = {"a": 0.6, "b": 0.7, "c": 0.8}
        self.assertAlmostEqual(ranking_tau(scores, scores)[0], 1.0)
        flipped = {k: -v for k, v in scores.items()}
        self.assertAlmostEqual(ranking_tau(scores, flipped)[0], -1.0)

    def test_leaves_out_families_missing_on_one_side(self):
        tau, n = ranking_tau({"a": 0.6, "b": 0.7, "c": 0.8}, {"a": 0.5, "b": math.nan})
        self.assertTrue(math.isnan(tau))
        self.assertEqual(n, 1)


if __name__ == "__main__":
    unittest.main()
