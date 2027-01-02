import unittest

import numpy as np

from pyhealth.metrics.regression import regression_metrics_fn


class TestRegressionMetrics(unittest.TestCase):
    def test_accepts_python_sequences(self):
        res = regression_metrics_fn(
            [1.0, 2.0, 3.0], [1.0, 2.5, 2.5], metrics=["mae", "mse", "kl_divergence"]
        )
        self.assertAlmostEqual(res["mae"], 1.0 / 3.0)
        self.assertAlmostEqual(res["mse"], 0.5 / 3.0)
        self.assertTrue(np.isfinite(res["kl_divergence"]))

    def test_empty_input_raises_value_error(self):
        for metrics in (["kl_divergence"], ["mse"], None):
            with self.subTest(metrics=metrics):
                with self.assertRaisesRegex(ValueError, "must be non-empty"):
                    regression_metrics_fn(np.array([]), np.array([]), metrics=metrics)

    def test_unknown_metric_raises_value_error(self):
        with self.assertRaisesRegex(ValueError, "Unknown metric for regression task"):
            regression_metrics_fn([1.0, 2.0], [1.0, 2.0], metrics=["unknown"])


if __name__ == "__main__":
    unittest.main()
