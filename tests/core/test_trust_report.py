# Author: SpiliosDimakopoulos
# Description: Unit tests for the RQ4 main analysis (BTY-98), on made-up results.

import json
import tempfile
import unittest
from pathlib import Path

from pyhealth.benchmarks.trust_report import (
    format_trust_report,
    load_results,
    task_trust_report,
    trust_report,
)


def result(seeds=("42", "1337"), **metrics):
    """A result.json; a tuple value gives one score per seed."""
    entries = {}
    for i, seed in enumerate(seeds):
        entries[seed] = {
            "metrics": {
                k: v[i] if isinstance(v, tuple) else v for k, v in metrics.items()
            }
        }
    return {"version": "v", "metrics": {}, "metadata": {"seeds": entries}}


class TestTrustReport(unittest.TestCase):
    def setUp(self):
        self.results = {
            "rnn": result(roc_auc=(0.88, 0.92), ECE=0.30),
            "mlp": result(roc_auc=0.80, ECE=0.20),
            "retain": result(roc_auc=0.70, ECE=0.10),
            "length": result(roc_auc=0.60, ECE=0.90),
            "count": result(roc_auc=0.55, ECE=0.90),
        }
        self.baselines = ["length", "count"]

    def report(self, **kwargs):
        kwargs = {"criteria": ["ECE"], **kwargs}
        return task_trust_report(self.results, self.baselines, **kwargs)

    def test_error_metric_ranks_lowest_first_without_baselines(self):
        report = self.report()
        self.assertEqual(report["ranks"]["roc_auc"], {"rnn": 1, "mlp": 2, "retain": 3})
        self.assertEqual(report["ranks"]["ECE"], {"rnn": 3, "mlp": 2, "retain": 1})
        self.assertEqual(report["kendall_tau_b"], {"ECE": {"tau": -1.0, "n_models": 3}})

    def test_best_model_against_best_baseline(self):
        row = self.report()["baseline"]
        self.assertEqual((row["best_model"], row["best_baseline"]), ("rnn", "length"))
        self.assertAlmostEqual(row["gain"], 0.30)
        self.assertAlmostEqual(row["headroom_share"], 0.25)

    def test_lower_is_better_primary_metric(self):
        row = self.report(metric="ECE", criteria=[])["baseline"]
        self.assertEqual(row["best_model"], "retain")
        self.assertAlmostEqual(row["gain"], 0.80)
        self.assertIsNone(row["headroom_share"])

    def test_score_missing_in_one_seed_is_not_averaged(self):
        self.results["rnn"] = result(roc_auc=(0.99, None), ECE=0.30)
        report = self.report()
        self.assertIsNone(report["scores"]["roc_auc"]["rnn"])
        self.assertIsNone(report["ranks"]["roc_auc"]["rnn"])
        self.assertEqual(report["kendall_tau_b"]["ECE"]["n_models"], 2)
        self.assertEqual(report["baseline"]["best_model"], "mlp")

    def test_different_seeds_are_refused(self):
        self.results["mlp"] = result(seeds=("42",), roc_auc=0.8, ECE=0.2)
        with self.assertRaisesRegex(ValueError, "different seeds"):
            self.report()

    def test_reads_the_leaderboard_layout(self):
        with tempfile.TemporaryDirectory() as tmp:
            for model, data in self.results.items():
                folder = Path(tmp) / "physionet2019" / "sepsis" / model
                folder.mkdir(parents=True)
                (folder / "result.json").write_text(json.dumps(data))
            report = trust_report(load_results(Path(tmp)), self.baselines)
        self.assertEqual(list(report), ["physionet2019/sepsis"])
        # Criteria that no result holds are shown as missing, not guessed.
        self.assertIn(
            "| physionet2019/sepsis | brier | n/a | 0 |", format_trust_report(report)
        )
        with self.assertRaisesRegex(ValueError, "lenght"):
            trust_report({"t": self.results}, ["lenght"])


if __name__ == "__main__":
    unittest.main()
