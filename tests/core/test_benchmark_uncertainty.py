# Author: YuXuan Jiang
# Description: Synthetic-data tests for benchmark uncertainty and calibration helpers.

import doctest
import json
import unittest
from unittest import mock

import numpy as np

from pyhealth.benchmarks import uncertainty as uncertainty_module
from pyhealth.benchmarks.uncertainty import (
    BINARY_CALIBRATION_METRICS,
    evaluate_binary_uncertainty,
    pool_binary_predictions,
)
from pyhealth.metrics.binary import binary_metrics_fn


class TestBenchmarkUncertainty(unittest.TestCase):
    """Unit tests for binary uncertainty and calibration scoring helpers."""

    def setUp(self):
        # Tiny 4-patient synthetic fixture (2 samples per patient).
        self.y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        self.y_prob = np.array([0.10, 0.25, 0.75, 0.90, 0.35, 0.65, 0.20, 0.85])
        self.patient_ids = ["p0", "p0", "p1", "p1", "p2", "p2", "p3", "p3"]

    def test_appends_ece_and_brier_without_duplicates(self):
        scores, cis = evaluate_binary_uncertainty(
            self.y_true,
            self.y_prob,
            metrics=["roc_auc", "pr_auc", "brier"],
            patient_ids=self.patient_ids,
            n_boot=40,
            seed=42,
        )
        self.assertEqual(
            list(scores.keys()), ["roc_auc", "pr_auc", "brier", "ECE"]
        )
        self.assertEqual(list(cis.keys()), list(scores.keys()))

        expected = binary_metrics_fn(
            self.y_true, self.y_prob, metrics=["roc_auc", "pr_auc", "brier", "ECE"]
        )
        for name, val in expected.items():
            self.assertAlmostEqual(scores[name], val, places=10)
            self.assertAlmostEqual(cis[name]["estimate"], val, places=10)

    def test_deterministic_and_strict_json_serializable(self):
        out_a = evaluate_binary_uncertainty(
            self.y_true,
            self.y_prob,
            metrics=["roc_auc"],
            patient_ids=self.patient_ids,
            n_boot=50,
            seed=7,
        )
        out_b = evaluate_binary_uncertainty(
            self.y_true,
            self.y_prob,
            metrics=["roc_auc"],
            patient_ids=self.patient_ids,
            n_boot=50,
            seed=7,
        )
        self.assertEqual(out_a, out_b)

        scores, cis = out_a
        serialized = json.dumps({"metrics": scores, "bootstrap_ci": cis}, allow_nan=False)
        for pid in set(self.patient_ids):
            self.assertNotIn(pid, serialized)
        for name in ("roc_auc", *BINARY_CALIBRATION_METRICS):
            ci = cis[name]
            self.assertEqual(ci["n_boot"] + ci["n_skipped"], 50)
            self.assertEqual(ci["alpha"], 0.05)
            self.assertLessEqual(ci["lower"], ci["estimate"])
            self.assertLessEqual(ci["estimate"], ci["upper"])

    def test_timeseries_pooling_preserves_patient_clusters(self):
        # 4 patients with variable-length hourly sequences.
        y_seq = [
            np.array([0, 0, 0]),
            np.array([1, 1]),
            np.array([0, 1]),
            np.array([0, 1, 1, 0]),
        ]
        # Each patient gets a unique probability signature so we can check
        # that resampling never splits a patient's steps.
        p_seq = [
            np.array([0.11, 0.11, 0.11]),
            np.array([0.82, 0.82]),
            np.array([0.43, 0.43]),
            np.array([0.64, 0.64, 0.64, 0.64]),
        ]
        pids = ["pt_a", "pt_b", "pt_c", "pt_d"]

        flat_t, flat_p, groups = pool_binary_predictions(
            y_seq, p_seq, patient_ids=pids, timeseries=True
        )
        self.assertEqual(flat_t.size, 11)
        self.assertEqual(flat_p.size, 11)
        self.assertEqual(
            groups.tolist(),
            ["pt_a"] * 3 + ["pt_b"] * 2 + ["pt_c"] * 2 + ["pt_d"] * 4,
        )

        expected_step_multiplicity = {0.11: 3, 0.82: 2, 0.43: 2, 0.64: 4}
        real_binary_fn = uncertainty_module.binary_metrics_fn

        def check_whole_patient_steps(yt, yp, metrics=None, threshold=0.5):
            vals, counts = np.unique(yp, return_counts=True)
            for v, c in zip(vals, counts):
                mult = expected_step_multiplicity[round(float(v), 2)]
                self.assertEqual(c % mult, 0)
            return real_binary_fn(yt, yp, metrics=metrics, threshold=threshold)

        with mock.patch.object(
            uncertainty_module,
            "binary_metrics_fn",
            side_effect=check_whole_patient_steps,
        ):
            scores, cis = evaluate_binary_uncertainty(
                y_seq,
                p_seq,
                metrics=["roc_auc"],
                patient_ids=pids,
                timeseries=True,
                n_boot=30,
                seed=1337,
            )

        self.assertIn("ECE", scores)
        self.assertIn("brier", scores)
        self.assertGreater(cis["roc_auc"]["n_boot"], 0)

    def test_nonfinite_bootstrap_bounds_become_none_for_json(self):
        # Single-class draw skipping and non-finite metric values map cleanly to None.
        y = np.array([0, 0, 1, 1])
        p = np.array([0.2, 0.2, 0.8, 0.8])
        scores, cis = evaluate_binary_uncertainty(
            y,
            p,
            metrics=["calibration_slope"],
            calibration_metrics=(),
            n_boot=20,
            seed=0,
        )
        self.assertTrue(np.isnan(scores["calibration_slope"]))
        ci = cis["calibration_slope"]
        self.assertIsNone(ci["estimate"])
        self.assertIsNone(ci["lower"])
        self.assertIsNone(ci["upper"])
        self.assertEqual(ci["n_boot"], 0)
        json.dumps(ci, allow_nan=False)

    def test_input_validation(self):
        with self.assertRaises(ValueError):
            evaluate_binary_uncertainty(
                self.y_true, self.y_prob, ["roc_auc"], n_boot=0
            )
        with self.assertRaises(ValueError):
            evaluate_binary_uncertainty(
                self.y_true, self.y_prob, ["roc_auc"], alpha=1.0
            )
        with self.assertRaises(ValueError):
            evaluate_binary_uncertainty(
                self.y_true, self.y_prob, [], calibration_metrics=()
            )
        with self.assertRaises(ValueError):
            pool_binary_predictions(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            pool_binary_predictions(self.y_true, self.y_prob[:-1])
        with self.assertRaises(ValueError):
            pool_binary_predictions(
                self.y_true, self.y_prob, patient_ids=["p0", "p1"]
            )
        with self.assertRaises(ValueError):
            pool_binary_predictions(
                [np.array([0, 1])],
                [np.array([0.2, 0.8])],
                patient_ids=["p0", "p1"],
                timeseries=True,
            )

    def test_doctests(self):
        result = doctest.testmod(uncertainty_module)
        self.assertEqual(result.failed, 0)


if __name__ == "__main__":
    unittest.main()
