"""AgACI (Zaffran et al. 2022, Algorithm 1) and the BOA aggregation it uses (Wintenberger 2017, Figure 2)."""

import math
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import AdaptiveConformalInference, AgACI
from pyhealth.calib.predictionset.online_adaptive import BernsteinOnlineAggregation
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _regression_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "y": 2.0 * i} for i in range(20)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True))


class TestBOA(unittest.TestCase):
    def test_two_rounds_match_figure_two_by_hand(self):
        boa = BernsteinOnlineAggregation(2)
        np.testing.assert_allclose(boa.weights(), [0.5, 0.5])
        ell = np.array([0.5, -0.25])
        boa.update(ell)
        # round 1: eta_0 = 0; E = 2^(k+1) with k the smallest integer such that max|ell| <= 2^k: k = -1 for 0.5 (2^-1) and k = -2 for 0.25
        e = np.array([2.0 ** 0, 2.0 ** -1])
        cumulative = 0.5 * (ell * (1 + 0 * ell) + e * 0)
        eta = np.minimum(1 / e, np.sqrt(math.log(2) / ell ** 2))
        np.testing.assert_allclose(boa.cumulative, cumulative)
        np.testing.assert_allclose(boa.eta, eta)
        raw = eta * np.exp(-eta * cumulative)
        np.testing.assert_allclose(boa.weights(), raw / raw.sum())
        ell2 = np.array([0.1, 0.4])
        boa.update(ell2)
        max_abs = np.maximum(np.abs(ell), np.abs(ell2))
        e2 = 2.0 ** (np.ceil(np.log2(max_abs)) + 1)
        cumulative2 = cumulative + 0.5 * (ell2 * (1 + eta * ell2) + e2 * (eta * ell2 > 0.5))
        eta2 = np.minimum(1 / e2, np.sqrt(math.log(2) / (ell ** 2 + ell2 ** 2)))
        np.testing.assert_allclose(boa.cumulative, cumulative2)
        np.testing.assert_allclose(boa.eta, eta2)

    def test_weights_concentrate_on_the_better_expert_and_shapes_broadcast(self):
        boa = BernsteinOnlineAggregation(3, shape=(2, 4))
        rng = np.random.default_rng(0)
        for _ in range(200):
            ell = rng.normal(size=(3, 2, 4)) * 0.2
            ell[0] -= 0.3                                       # expert 0 always has the smaller loss
            boa.update(ell)
        weights = boa.weights()
        self.assertEqual(weights.shape, (3, 2, 4))
        np.testing.assert_allclose(weights.sum(axis=0), 1.0)
        self.assertTrue((weights[0] > 0.9).all())

    def test_a_single_expert_always_has_weight_one(self):
        boa = BernsteinOnlineAggregation(1)
        boa.update(np.array([1.0]))
        np.testing.assert_allclose(boa.weights(), [1.0])




class TestAgACIClip(unittest.TestCase):
    def test_the_default_clip_is_twice_the_largest_calibration_residual(self):
        method = AgACI(_regression_model(), alpha=0.1)
        method._calibration_scores = np.array([0.5, 1.0, 3.0])
        method.reset()
        self.assertEqual(method._clip, 6.0)


if __name__ == "__main__":
    unittest.main()
