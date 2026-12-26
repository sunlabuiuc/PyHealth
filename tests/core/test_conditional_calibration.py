"""Conditional calibration."""

import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from pyhealth.calib.predictionset import ConditionalCalibration
from pyhealth.calib.predictionset import conditional_calibration as module
from pyhealth.calib.predictionset.conditional_calibration import dual_variable, features
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _multiclass_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 3} for i in range(30)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}))


class TestConditionalCalibration(unittest.TestCase):
    def test_features_shapes(self):
        probs = np.array([[0.2, 0.3, 0.5], [0.6, 0.3, 0.1]])
        self.assertEqual(features(probs).shape, (2, 3)); self.assertEqual(features(probs, "probs").shape, (2, 3))
        with self.assertRaises(ValueError):
            features(probs, "other")

    def test_intercept_only_dual_reproduces_split_conformal(self):
        rng = np.random.default_rng(0)
        n, alpha = 40, 0.2
        scores = np.sort(rng.uniform(size=n)); phi = np.ones((n, 1))
        k = int(np.ceil((n + 1) * (1 - alpha)))
        quantile = scores[k - 1]
        for candidate in (quantile - 1e-3, quantile + 1e-3, scores[0] - 0.01, 2.0):
            in_set = dual_variable(scores, phi, np.ones(1), float(candidate), alpha) < 1 - alpha - 1e-9
            self.assertEqual(in_set, candidate <= quantile)

    def test_group_indicators_reproduce_group_wise_split_conformal(self):
        rng = np.random.default_rng(1)
        alpha = 0.25
        group = np.array([0] * 30 + [1] * 20)
        scores = rng.uniform(size=50) + 0.5 * group                 # the second group has larger scores
        phi = np.eye(2)[group]
        for g in (0, 1):
            mine = np.sort(scores[group == g]); m = len(mine)
            quantile = mine[int(np.ceil((m + 1) * (1 - alpha))) - 1]
            for candidate in (quantile - 1e-3, quantile + 1e-3):
                eta = dual_variable(scores, phi, np.eye(2)[g], float(candidate), alpha)
                self.assertEqual(eta < 1 - alpha - 1e-9, candidate <= quantile)

    def test_a_numerical_solver_failure_is_retried_with_other_settings(self):
        rng = np.random.default_rng(0)
        scores, phi = rng.uniform(size=60), np.column_stack([np.ones(60), rng.uniform(size=60)])
        expected = dual_variable(scores, phi, phi[0], 0.5, 0.1)
        real, calls = module.linprog, []

        def fails_first(*args, **kwargs):
            calls.append(kwargs["method"])
            result = real(*args, **kwargs)
            if len(calls) == 1:
                result.status, result.message = 4, "numerical difficulties"
            return result

        with mock.patch.object(module, "linprog", fails_first):
            self.assertAlmostEqual(dual_variable(scores, phi, phi[0], 0.5, 0.1), expected, places=8)
        self.assertEqual(len(calls), 2)
        stuck = mock.patch.object(module, "linprog", lambda *a, **k: SimpleNamespace(status=4, message="stuck"))
        with stuck, self.assertRaisesRegex(RuntimeError, "stuck"):
            dual_variable(scores, phi, phi[0], 0.5, 0.1)

    def test_set_rows_are_nested_in_the_score_and_the_cutoff(self):
        model = _multiclass_model()
        method = ConditionalCalibration(model, alpha=0.2, random_state=0)
        rng = np.random.default_rng(2)
        method.cal_scores_ = rng.uniform(size=60)
        method.cal_phi_ = features(rng.dirichlet(np.ones(3), size=60))
        class_scores = np.array([0.1, 0.5, 0.9]); phi = features(np.array([[0.6, 0.3, 0.1]]))[0]
        loose = method._set_row(class_scores, phi, 0.5)
        tight = method._set_row(class_scores, phi, -0.1)
        self.assertTrue(np.all(loose >= tight))
        self.assertTrue(np.all(np.diff(loose.astype(int)[np.argsort(class_scores)]) <= 0))      # monotone in the score


if __name__ == "__main__":
    unittest.main()
