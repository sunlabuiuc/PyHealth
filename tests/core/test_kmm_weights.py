import unittest

import numpy as np
import torch
from scipy.optimize import minimize

from pyhealth.calib.predictionset.covariate import kmm_weights
from pyhealth.calib.predictionset.covariate.kmm import (
    _gaussian,
    _median_distance,
    _project,
)


def objective(w, x, z, bandwidth):
    kernel = _gaussian(x, x, bandwidth)
    kappa = len(x) / len(z) * _gaussian(x, z, bandwidth).sum(1)
    return 0.5 * w @ kernel @ w - kappa @ w


class TestKMM(unittest.TestCase):
    def test_matches_a_general_solver(self):
        rng = np.random.default_rng(1)
        x, z = rng.normal(0, 1, (30, 2)), rng.normal(0.7, 1, (45, 2))
        for B, eps in ((1000.0, 0.5), (1.5, 0.05), (3.0, 0.0)):
            with self.subTest(B=B, eps=eps):
                weights = kmm_weights(x, z, bandwidth=1.0, B=B, eps=eps, max_iter=100_000, tol=1e-10)
                kernel = _gaussian(x, x, 1.0)
                kappa = len(x) / len(z) * _gaussian(x, z, 1.0).sum(1)
                reference = minimize(
                    lambda w: objective(w, x, z, 1.0), np.ones(30),
                    jac=lambda w: kernel @ w - kappa, bounds=[(0, B)] * 30, method="SLSQP",
                    constraints=[
                        {"type": "ineq", "fun": lambda w: w.sum() - 30 * (1 - eps)},
                        {"type": "ineq", "fun": lambda w: 30 * (1 + eps) - w.sum()},
                    ],
                    options={"maxiter": 1000, "ftol": 1e-12},
                )
                self.assertTrue(reference.success, reference.message)
                self.assertLess(objective(weights, x, z, 1.0) - reference.fun, 1e-3)
                self.assertTrue(((weights >= -1e-9) & (weights <= B + 1e-9)).all())
                self.assertGreaterEqual(weights.sum(), 30 * (1 - eps) - 1e-6)
                self.assertLessEqual(weights.sum(), 30 * (1 + eps) + 1e-6)

    def test_recovers_a_density_ratio(self):
        rng = np.random.default_rng(0)
        x, z = rng.normal(0, 1, (600, 1)), rng.normal(1, 1, (600, 1))
        weights = kmm_weights(x, z)
        self.assertAlmostEqual(np.average(x[:, 0], weights=weights), 1.0, delta=0.15)
        truth = np.exp(x[:, 0] - 0.5)
        self.assertGreater(np.corrcoef(weights, truth)[0, 1], 0.7)

    def test_without_shift_the_weighted_mean_stays(self):
        rng = np.random.default_rng(2)
        x, z = rng.normal(size=(300, 3)), rng.normal(size=(300, 3))
        weights = kmm_weights(x, z)
        self.assertAlmostEqual(weights.mean(), 1.0, delta=0.2)
        np.testing.assert_allclose(np.average(x, axis=0, weights=weights), z.mean(0), atol=0.15)

    def test_default_tolerance_on_the_mean_weight(self):
        # test points far from calibration: the best match needs a mean weight below 1
        rng = np.random.default_rng(5)
        x, z = rng.normal(size=(49, 1)), rng.normal(4, 0.3, (49, 1))
        weights = kmm_weights(x, z, bandwidth=1.0)
        np.testing.assert_array_equal(weights, kmm_weights(x, z, bandwidth=1.0, eps=6 / 7))
        self.assertLess(weights.mean(), 0.9)
        self.assertGreaterEqual(weights.sum(), 7 - 1e-6)  # n * (1 - eps) = sqrt(n)

    def test_default_bandwidth_is_the_median_distance(self):
        points = np.array([[0.0], [1.0], [3.0]])  # distances 1, 3, 2
        self.assertEqual(_median_distance(points), 2.0)
        self.assertEqual(_median_distance(np.zeros((4, 2))), 1.0)
        rng = np.random.default_rng(3)
        x, z = rng.normal(size=(40, 2)), rng.normal(1, 1, (40, 2))
        np.testing.assert_array_equal(
            kmm_weights(x, z), kmm_weights(x, z, bandwidth=_median_distance(np.concatenate([x, z])))
        )

    def test_many_test_points_are_summed_in_pieces(self):
        rng = np.random.default_rng(4)
        x, z = rng.normal(size=(20, 2)), rng.normal(0.5, 1, (5000, 2))
        a = kmm_weights(x, z, bandwidth=1.0)
        b = kmm_weights(x, np.concatenate([z, z]), bandwidth=1.0)
        np.testing.assert_allclose(a, b, atol=1e-6)

    def test_projection(self):
        for v, upper, low, high, expected in (
            ([0.5, 0.5], 2, 0.5, 2, [0.5, 0.5]),
            ([0.0, 0.2], 2, 1.0, 2, [0.4, 0.6]),
            ([3.0, 1.0], 2, 0, 2, [2.0, 0.0]),
            ([-5.0, 9.0], 2, 3, 4, [1.0, 2.0]),
        ):
            with self.subTest(v=v):
                np.testing.assert_allclose(_project(np.array(v), upper, low, high), expected, atol=1e-9)

    def test_the_torch_solve_takes_the_same_steps(self):
        rng = np.random.default_rng(6)
        devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        x, z = rng.normal(0, 1, (2500, 3)), rng.normal(0.8, 1, (4500, 3))  # more than one block
        small = (x[:60], z[:80])
        cases = [((x, z), {"max_iter": 200}), (small, {}),
                 (small, {"B": 1.5, "eps": 0.05}), (small, {"B": 3.0, "eps": 0.0}),  # the sum binds
                 (small, {"bandwidth": 0.3, "tol": 1e-3})]
        for device in devices:
            for (cal, test), kwargs in cases:
                with self.subTest(device=device, n=len(cal), kwargs=kwargs):
                    got = kmm_weights(cal, test, device=device, **kwargs)
                    self.assertIsInstance(got, np.ndarray)
                    np.testing.assert_allclose(got, kmm_weights(cal, test, **kwargs), rtol=0, atol=1e-8)

    def test_bad_input(self):
        x = np.zeros((3, 2))
        for kwargs, args in (
            ({}, (x, np.zeros((3, 3)))), ({}, (x, np.zeros((0, 2)))), ({}, (np.zeros(3), x)),
            ({}, (x, np.full((2, 2), np.nan))), ({"bandwidth": 0}, (x, x)),
            ({"eps": -0.1}, (x, x)), ({"B": 0.2, "eps": 0.1}, (x, x)),
        ):
            with self.subTest(kwargs=kwargs, shape=args[1].shape), self.assertRaises(ValueError):
                kmm_weights(*args, **kwargs)


if __name__ == "__main__":
    unittest.main()
