"""Online methods on long streams: expert weights must not underflow (they did, on streams of a few thousand rows)."""

import unittest

import numpy as np

from pyhealth.calib.predictionset import DynamicallyTunedACI
from pyhealth.calib.predictionset.online_adaptive import BernsteinOnlineAggregation
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _binary_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 2} for i in range(10)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True))


class TestLongStreams(unittest.TestCase):
    def test_dtaci_stays_finite_over_a_long_stream_of_misses(self):
        method = DynamicallyTunedACI(_binary_model(), alpha=0.01)
        method._calibration_scores = np.random.default_rng(0).uniform(0, 0.5, size=200)
        method.reset()
        for t in range(20000):
            method._update(0.9 if t % 3 else 0.1, True)
            if t % 1000 == 0:
                self.assertTrue(np.isfinite(method.alpha_t))
        self.assertAlmostEqual(method.weights.sum(), 1.0)
        self.assertTrue(np.isfinite(method.alpha_t))

    def test_rescaling_the_weights_does_not_change_the_level(self):
        rng = np.random.default_rng(1)
        a, b = DynamicallyTunedACI(_binary_model(), alpha=0.1), DynamicallyTunedACI(_binary_model(), alpha=0.1)
        for method in (a, b):
            method._calibration_scores = np.linspace(0, 1, 100)
            method.reset()
        b.weights = b.weights * 1e-3                    # the same ratios
        for score in rng.uniform(size=300):
            a._update(score, False)
            b._update(score, False)
        self.assertAlmostEqual(a.alpha_t, b.alpha_t, places=12)

    def test_boa_keeps_ranking_experts_when_every_exponential_underflows(self):
        boa = BernsteinOnlineAggregation(3)
        boa.eta = np.array([1.0, 1.0, 1.0])
        boa.cumulative = np.array([5000.0, 5001.0, 5010.0])
        weights = boa.weights()
        self.assertTrue(weights[0] > weights[1] > weights[2])
        np.testing.assert_allclose(weights.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
