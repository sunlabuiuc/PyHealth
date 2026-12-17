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
    MULTICLASS_CALIBRATION_METRICS,
    evaluate_binary_uncertainty,
    evaluate_prediction_uncertainty,
    pool_binary_predictions,
    summarize_bootstrap_cis,
)
from pyhealth.metrics import bootstrap as bootstrap_module
from pyhealth.metrics.binary import binary_metrics_fn


class TestBenchmarkUncertainty(unittest.TestCase):
    """Unit tests for binary, multiclass and regression uncertainty helpers."""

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

    def test_brier_ece_accuracy_retain_single_class_draws_while_auc_skips(self):
        y = np.array([0, 1])
        p = np.array([0.1, 0.1])
        scores, cis = evaluate_prediction_uncertainty(
            "binary", y, p, ["roc_auc", "accuracy"], ["a", "b"], n_boot=100, seed=0
        )
        draws = np.random.default_rng(0).integers(0, 2, size=(100, 2))
        brier_draws = ((p[draws] - y[draws]) ** 2).mean(axis=1)
        expected_lo, expected_hi = np.quantile(brier_draws, [0.025, 0.975])

        self.assertAlmostEqual(scores["brier"], 0.41, places=10)
        self.assertAlmostEqual(cis["brier"]["lower"], expected_lo, places=10)
        self.assertAlmostEqual(cis["brier"]["upper"], expected_hi, places=10)
        for name in ("accuracy", "ECE", "brier"):
            self.assertEqual(cis[name]["n_boot"], 100)
            self.assertEqual(cis[name]["n_skipped"], 0)
        self.assertEqual(
            cis["roc_auc"]["n_boot"], int(np.count_nonzero(draws[:, 0] != draws[:, 1]))
        )
        self.assertEqual(
            cis["roc_auc"]["n_boot"] + cis["roc_auc"]["n_skipped"], 100
        )

    def test_all_negative_binary_keeps_calibration_and_marks_auc_missing(self):
        scores, cis = evaluate_prediction_uncertainty(
            "binary",
            [0, 0, 0],
            [0.1, 0.5, 0.9],
            ["roc_auc", "pr_auc"],
            ["a", "b", "c"],
            n_boot=25,
            seed=0,
        )
        self.assertTrue(np.isnan(scores["roc_auc"]))
        self.assertTrue(np.isnan(scores["pr_auc"]))
        self.assertIsNone(cis["roc_auc"]["estimate"])
        self.assertIsNone(cis["roc_auc"]["lower"])
        self.assertIsNone(cis["pr_auc"]["estimate"])
        self.assertEqual(cis["brier"]["n_boot"], 25)
        self.assertEqual(cis["ECE"]["n_boot"], 25)
        json.dumps(cis, allow_nan=False)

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
        serialized = json.dumps(
            {"metrics": scores, "bootstrap_ci": cis}, allow_nan=False
        )
        for pid in set(self.patient_ids):
            self.assertNotIn(pid, serialized)
        for name in ("roc_auc", *BINARY_CALIBRATION_METRICS):
            ci = cis[name]
            self.assertEqual(ci["n_boot"] + ci["n_skipped"], 50)
            self.assertLessEqual(ci["n_nonfinite"], ci["n_skipped"])
            self.assertEqual(ci["alpha"], 0.05)
            self.assertEqual(ci["n_clusters"], 4)
            self.assertEqual(ci["resampling_unit"], "patient")

    def test_timeseries_repeated_nonadjacent_visits_and_empty_sequence(self):
        ids = ["a", "c", "b", "a"]
        y = [np.array([0, 1]), np.array([], dtype=int), np.array([1, 0]), np.array([1])]
        p = [np.array([0.1, 0.8]), np.array([]), np.array([0.1, 0.6]), np.array([0.9])]
        for mode in ("binary", "multiclass", "regression"):
            with self.subTest(mode=mode):
                if mode == "regression":
                    metric, errors = "mae", [[0.1, 0.2, 0.1], [0.9, 0.6]]
                    p_in = p
                elif mode == "binary":
                    metric, errors = "brier", [[0.01, 0.04, 0.01], [0.81, 0.36]]
                    p_in = p
                else:
                    metric, errors = "brier_top1", [[0.01, 0.04, 0.01], [0.81, 0.36]]
                    p_in = [np.column_stack([1 - row, row]) for row in p]
                scores, cis = evaluate_prediction_uncertainty(
                    f"timeseries_{mode}",
                    y,
                    p_in,
                    [metric],
                    ids,
                    n_boot=51,
                    alpha=0.2,
                    seed=23,
                )
                draws = np.random.default_rng(23).integers(0, 2, size=(51, 2))
                stats = [np.mean(errors[i] + errors[j]) for i, j in draws]
                expected_lo, expected_hi = np.quantile(stats, [0.1, 0.9])
                self.assertAlmostEqual(
                    scores[metric], float(np.mean(errors[0] + errors[1])), places=10
                )
                self.assertEqual(cis[metric]["n_boot"], 51)
                self.assertEqual(cis[metric]["n_clusters"], 2)
                self.assertAlmostEqual(cis[metric]["lower"], expected_lo, places=10)
                self.assertAlmostEqual(cis[metric]["upper"], expected_hi, places=10)

    def test_timeseries_pooling_preserves_patient_clusters(self):
        y_seq = [
            np.array([0, 0, 0]),
            np.array([1, 1]),
            np.array([0, 1]),
            np.array([0, 1, 1, 0]),
        ]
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

    def test_single_cluster_returns_null_bounds(self):
        scores, cis = evaluate_prediction_uncertainty(
            "timeseries_binary", [[0, 1]], [[0.3, 0.7]], ["roc_auc"], ["a"], n_boot=20
        )
        self.assertAlmostEqual(scores["roc_auc"], 1.0)
        self.assertEqual(cis["roc_auc"]["n_clusters"], 1)
        self.assertEqual(cis["roc_auc"]["n_boot"], 0)
        self.assertEqual(cis["roc_auc"]["n_skipped"], 20)
        self.assertIsNone(cis["roc_auc"]["lower"])
        self.assertIsNone(cis["roc_auc"]["upper"])

    def test_nonfinite_bootstrap_bounds_become_none_for_json(self):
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
        self.assertEqual(ci["n_nonfinite"], 20)
        json.dumps(ci, allow_nan=False)

    def test_regression_and_constant_labels(self):
        y_t = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
        y_p = np.array([1.2, 1.9, 3.3, 3.8, 4.7, 6.4])
        pids = ["p0", "p0", "p1", "p1", "p2", "p2"]

        scores, cis = evaluate_prediction_uncertainty(
            "regression", y_t, y_p, ["mae", "mse"], patient_ids=pids, n_boot=30, seed=42
        )
        self.assertEqual(list(scores.keys()), ["mae", "mse"])
        self.assertNotIn("ECE", scores)
        self.assertNotIn("brier", scores)
        for metric in ("mae", "mse"):
            self.assertEqual(cis[metric]["n_boot"], 30)

        const_scores, const_cis = evaluate_prediction_uncertainty(
            "regression", [1, 1, 1], [1.0, 1.5, 1.7], ["mae", "mse"], ["a", "b", "c"],
            n_boot=17, seed=0,
        )
        self.assertAlmostEqual(const_scores["mae"], 0.4, places=10)
        self.assertEqual(const_cis["mae"]["n_boot"], 17)
        self.assertEqual(const_cis["mse"]["n_boot"], 17)

    def test_multiclass_missing_class_hits_and_predset_rejection(self):
        # Missing class 2 only invalidates multiclass AUC; accuracy/ECE/brier_top1 stay valid.
        auc = "roc_auc_macro_ovr"
        scores, cis = evaluate_prediction_uncertainty(
            "multiclass",
            [0, 1],
            [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2]],
            ["accuracy", auc],
            ["a", "b"],
            n_boot=15,
            seed=0,
        )
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertTrue(np.isnan(scores[auc]))
        self.assertIsNone(cis[auc]["estimate"])
        self.assertIsNone(cis[auc]["lower"])
        self.assertEqual(cis["accuracy"]["n_boot"], 15)
        self.assertEqual(cis["ECE"]["n_boot"], 15)
        self.assertEqual(cis["brier_top1"]["n_boot"], 15)

        # All classes present in observed data, some missing in bootstrap draws.
        _, cis_full = evaluate_prediction_uncertainty(
            "multiclass",
            [0, 1, 2],
            np.eye(3),
            ["accuracy", auc, "hits@2", "mean_rank"],
            ["a", "b", "c"],
            n_boot=30,
            seed=0,
        )
        self.assertGreater(cis_full[auc]["n_boot"], 0)
        self.assertLess(cis_full[auc]["n_boot"], 30)
        for key in (
            "accuracy",
            "HITS@2",
            "mean_rank",
            "mean_reciprocal_rank",
            *MULTICLASS_CALIBRATION_METRICS,
        ):
            self.assertEqual(cis_full[key]["n_boot"], 30)

        # Prediction set kwargs and metrics are explicitly rejected.
        with self.assertRaisesRegex(ValueError, "predset|prediction set"):
            evaluate_prediction_uncertainty(
                "multiclass",
                [0, 1, 2],
                np.eye(3),
                ["miscoverage_overall_ps"],
                ["a", "b", "c"],
                n_boot=10,
                metrics_kwargs={"y_predset": np.eye(3)},
            )

    def test_n_boot_none_and_threshold_across_modes(self):
        scores, cis = evaluate_prediction_uncertainty(
            "binary",
            self.y_true,
            self.y_prob,
            ["accuracy"],
            patient_ids=self.patient_ids,
            n_boot=None,
            metrics_kwargs={"threshold": 0.8},
        )
        self.assertEqual(sorted(scores), ["ECE", "accuracy", "brier"])
        self.assertEqual(cis, {})

        r_scores, r_cis = evaluate_prediction_uncertainty(
            "regression", [1.0, 2.0], [1.0, 3.0], ["mae"], n_boot=None
        )
        self.assertAlmostEqual(r_scores["mae"], 0.5)
        self.assertEqual(r_cis, {})

    def test_summarize_bootstrap_cis_strict_alpha_and_matched_seeds(self):
        s1 = {
            "roc_auc": {"estimate": 0.80, "lower": 0.70, "upper": 0.90, "alpha": 0.05},
            "partial": {"estimate": 0.0, "lower": 0.0, "upper": 0.1, "alpha": 0.05},
        }
        s2 = {
            "roc_auc": {"estimate": 0.90, "lower": 0.80, "upper": 1.00, "alpha": 0.05},
            "partial": {"estimate": 1.0, "lower": None, "upper": None, "alpha": 0.05},
        }
        summary = summarize_bootstrap_cis([s1, s2])
        self.assertEqual(summary["roc_auc"]["estimate"], 0.85)
        self.assertEqual(summary["roc_auc"]["lower"], 0.75)
        self.assertEqual(summary["roc_auc"]["upper"], 0.95)
        self.assertEqual(summary["roc_auc"]["n_seeds"], 2)
        # Estimate and bounds use the same matched valid-bound seed set.
        self.assertEqual(summary["partial"]["estimate"], 0.0)
        self.assertEqual(summary["partial"]["n_seeds"], 1)
        json.dumps(summary, allow_nan=False)

        with self.assertRaises(ValueError):
            summarize_bootstrap_cis(
                [
                    {"m": {"estimate": 0.5, "lower": 0.3, "upper": 0.7, "alpha": 0.05}},
                    {"m": {"estimate": 0.5, "lower": 0.3, "upper": 0.7, "alpha": 0.10}},
                ]
            )
        with self.assertRaises(ValueError):
            summarize_bootstrap_cis(
                [{"m": {"estimate": 0.5, "lower": 0.3, "upper": 0.7, "alpha": np.nan}}]
            )

    def test_strict_input_validation(self):
        # Bad bootstrap parameters (including booleans and non-integers).
        for bad_boot in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                evaluate_binary_uncertainty(
                    self.y_true, self.y_prob, ["roc_auc"], n_boot=bad_boot
                )
        for bad_alpha in (0.0, 1.0, np.nan):
            with self.assertRaises(ValueError):
                evaluate_binary_uncertainty(
                    self.y_true, self.y_prob, ["roc_auc"], alpha=bad_alpha
                )
        with self.assertRaises(TypeError):
            evaluate_binary_uncertainty(
                self.y_true, self.y_prob, ["roc_auc"], alpha=True
            )
        with self.assertRaises(ValueError):
            evaluate_binary_uncertainty(
                self.y_true, self.y_prob, [], calibration_metrics=()
            )
        with self.assertRaises(ValueError):
            evaluate_prediction_uncertainty(
                "unsupported_mode", self.y_true, self.y_prob, ["roc_auc"]
            )
        # Bad shapes and misaligned timeseries sequences.
        with self.assertRaises(ValueError):
            pool_binary_predictions(np.array([]), np.array([]))
        with self.assertRaises(ValueError):
            pool_binary_predictions(
                [[0, 1], [0]], [[0.1], [0.9, 0.1]], ["a", "b"], timeseries=True
            )
        with self.assertRaises(ValueError):
            pool_binary_predictions([[], []], [[], []], ["a", "b"], timeseries=True)
        with self.assertRaises(ValueError):
            evaluate_prediction_uncertainty(
                "timeseries_regression",
                [np.arange(4).reshape(2, 2)],
                [np.arange(4)],
                ["mae"],
                ["a"],
                n_boot=3,
            )
        # Compound or null patient IDs.
        with self.assertRaises(ValueError):
            pool_binary_predictions(
                [[0, 1], [1, 1]],
                [[0.1, 0.3], [0.5, 0.9]],
                [("A", "1"), ("B", "1")],
                timeseries=True,
            )
        with self.assertRaises(ValueError):
            pool_binary_predictions([0, 1], [0.2, 0.8], ["a", None])
        # Bad multiclass inputs: NaN probs, non-unit row sums, out-of-range labels.
        for bad_y, bad_p in (
            ([0, 1], np.full((2, 3), np.nan)),
            ([0, 1], [[0.8, 0.1, 0.1], [0.2, 0.2, 0.2]]),
            ([0, 3], [[0.8, 0.1, 0.1], [0.1, 0.7, 0.2]]),
        ):
            with self.assertRaises(ValueError):
                evaluate_prediction_uncertainty(
                    "multiclass", bad_y, bad_p, ["accuracy"], ["a", "b"], n_boot=5
                )

        # Bare strings and blank patient IDs are rejected.
        for bad_pids in ("abc", [" ", "a", ""]):
            with self.assertRaises((TypeError, ValueError)):
                evaluate_prediction_uncertainty(
                    "binary",
                    np.array([0, 1, 1]),
                    np.array([0.0, 1.0, 0.5]),
                    ["accuracy"],
                    bad_pids,
                    n_boot=4,
                )

    def test_bootstrap_group_validation_and_require_both_classes(self):
        y = np.zeros(3)
        p = np.array([0.0, 0.0, 999.0])
        specs = {"mean": lambda yt, yp: float(np.mean(yp))}
        for bad_groups in ([0, 1], [[0], [1], [1]], [], [0, 1, 2, 3], [0, 1, np.nan], "abc"):
            with self.assertRaises((TypeError, ValueError)):
                bootstrap_module.bootstrap_metrics_ci(
                    y, p, specs, groups=bad_groups, n_boot=20, seed=0
                )
        ci = bootstrap_module.bootstrap_metrics_ci(
            y, p, specs, groups=np.array([0, 1, 1]), n_boot=40, seed=0
        )["mean"]
        self.assertEqual((ci["estimate"], ci["lower"], ci["upper"]), (333.0, 0.0, 499.5))
        self.assertEqual(ci["n_boot"] + ci["n_skipped"], 40)
        self.assertLessEqual(ci["n_nonfinite"], ci["n_skipped"])

        # All-NaN metric produces zero valid draws rather than fabricated bounds.
        nan_out = bootstrap_module.bootstrap_metrics_ci(
            y, y, {"bad": lambda yt, yp: float("nan")}, groups=np.array([0, 1, 1]), n_boot=7
        )["bad"]
        self.assertEqual(
            (nan_out["n_boot"], nan_out["n_skipped"], nan_out["n_nonfinite"]),
            (0, 7, 7),
        )
        self.assertTrue(np.isnan([nan_out["estimate"], nan_out["lower"], nan_out["upper"]]).all())

        # bootstrap_ci preserves require_both_classes=True default and validates type.
        ci_default = bootstrap_module.bootstrap_ci(
            np.array([0, 1]), np.array([0.1, 0.1]), "brier", groups=np.array([0, 1]), n_boot=50, seed=0
        )
        ci_all = bootstrap_module.bootstrap_ci(
            np.array([0, 1]),
            np.array([0.1, 0.1]),
            "brier",
            groups=np.array([0, 1]),
            n_boot=50,
            seed=0,
            require_both_classes=False,
        )
        self.assertLess(ci_default["n_boot"], 50)
        self.assertEqual(ci_all["n_boot"], 50)
        with self.assertRaises(TypeError):
            bootstrap_module.bootstrap_ci(
                self.y_true, self.y_prob, "brier", n_boot=10, require_both_classes="no"  # type: ignore[arg-type]
            )

        # Mixed Python sequences preserve type identity and reject bool/NaN.
        for bad_mixed in (["p", np.nan, "q"], [False, 1, 2]):
            with self.assertRaises((TypeError, ValueError)):
                bootstrap_module.bootstrap_metrics_ci(
                    y, p, specs, groups=bad_mixed, n_boot=10, seed=0
                )
        for mixed_ids, expected_clusters in (([1, "1", 1], 2), ([2**53, 2**53 + 1, 1.0], 3)):
            ci_mixed = bootstrap_module.bootstrap_metrics_ci(
                y, p, specs, groups=mixed_ids, n_boot=10, seed=0
            )["mean"]
            _, cis_u = evaluate_prediction_uncertainty(
                "regression", y, p, ["mae"], mixed_ids, n_boot=10, seed=0
            )
            self.assertEqual(ci_mixed["n_clusters"], expected_clusters)
            self.assertEqual(ci_mixed["n_clusters"], cis_u["mae"]["n_clusters"])

    def test_timeseries_sample_vs_step_resampling_and_float16_multiclass(self):
        # Two 2-step sequences with per-sequence MAE identically 0.5.
        seq_y = [np.zeros(2), np.zeros(2)]
        seq_p = [np.array([0.0, 1.0]), np.array([0.0, 1.0])]
        _, cis_sample = evaluate_prediction_uncertainty(
            "timeseries_regression",
            seq_y,
            seq_p,
            ["mae"],
            patient_ids=None,
            resampling_unit="sample",
            n_boot=50,
            seed=0,
        )
        self.assertEqual(cis_sample["mae"]["resampling_unit"], "sample")
        self.assertEqual(cis_sample["mae"]["n_clusters"], 2)
        self.assertAlmostEqual(cis_sample["mae"]["lower"], 0.5)
        self.assertAlmostEqual(cis_sample["mae"]["upper"], 0.5)

        _, cis_step = evaluate_prediction_uncertainty(
            "timeseries_regression",
            seq_y,
            seq_p,
            ["mae"],
            patient_ids=None,
            resampling_unit="step",
            n_boot=50,
            seed=0,
        )
        self.assertEqual(cis_step["mae"]["resampling_unit"], "step")
        self.assertEqual(cis_step["mae"]["n_clusters"], 4)

        # Float16 multiclass roundoff works consistently for accuracy and AUROC.
        p16 = np.array(
            [[0.7, 0.2, 0.1], [0.1, 0.7, 0.2], [0.1, 0.2, 0.7]], dtype=np.float16
        )
        scores, cis = evaluate_prediction_uncertainty(
            "multiclass",
            np.arange(3),
            p16,
            ["accuracy", "roc_auc_macro_ovr"],
            n_boot=10,
            seed=0,
        )
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["roc_auc_macro_ovr"], 1.0)
        self.assertEqual(
            cis["accuracy"]["n_boot"] + cis["accuracy"]["n_skipped"], 10
        )

        # Empty multiclass timeseries sequence with mismatched column count raises.
        with self.assertRaises(ValueError):
            evaluate_prediction_uncertainty(
                "timeseries_multiclass",
                [np.array([], dtype=int), np.array([0, 1, 2])],
                [np.empty((0, 4)), p16],
                ["accuracy"],
                n_boot=None,
            )

        # summarize_bootstrap_cis rejects mixed missing and specified alpha.
        with self.assertRaises(ValueError):
            summarize_bootstrap_cis(
                [
                    {"m": {"estimate": 0.5, "lower": 0.3, "upper": 0.7, "alpha": 0.05}},
                    {"m": {"estimate": 0.5, "lower": 0.3, "upper": 0.7}},
                ]
            )

    def test_doctests(self):
        self.assertEqual(doctest.testmod(uncertainty_module).failed, 0)
        self.assertEqual(doctest.testmod(bootstrap_module).failed, 0)


if __name__ == "__main__":
    unittest.main()
