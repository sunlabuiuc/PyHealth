"""Split, normalized and quantile regression conformal intervals."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictioninterval import (
    ConformalizedQuantileRegressor,
    NormalizedResidualRegressor,
    SplitConformalRegressor,
)

PATH = "pyhealth.calib.predictioninterval.prepare_numpy_dataset"


class RegressionModel(torch.nn.Module):
    """Predicts x[:, 0]; the embedding is the whole of x."""

    mode = "regression"

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        x = kwargs["x"].float()
        out = {"y_prob": x[:, :1]}
        if "y" in kwargs:
            out["y_true"] = kwargs["y"].float().reshape(-1, 1)
        if kwargs.get("embed", False):
            out["embed"] = x
        return out


class Data:
    def __init__(self, x, y):
        self.x, self.y = x, y


def fake_prepare(model, dataset, keys, forward_kwargs=None, **kwargs):
    out = model(x=torch.tensor(dataset.x), y=torch.tensor(dataset.y), **(forward_kwargs or {}))
    return {k: out[k].numpy() for k in keys}


def draw(rng, n):
    """Noise grows with the second feature, so a constant width is wrong locally."""
    mean = rng.uniform(-1, 1, n)
    scale = rng.uniform(0.1, 2.0, n)
    y = mean + scale * rng.normal(size=n)
    return np.stack([mean, scale], axis=1).astype(np.float32), y.astype(np.float32)


def build(method, alpha=0.1, n_train=1500, n_cal=500, seed=0, **kwargs):
    rng = np.random.default_rng(seed)
    predictor = method(RegressionModel(), alpha=alpha, **kwargs)
    with mock.patch(PATH, fake_prepare):
        predictor.fit(Data(*draw(rng, n_train)))
        cal = Data(*draw(rng, n_cal))
        predictor.calibrate(cal)
    return predictor, cal, rng


def coverage(predictor, x, y):
    interval = predictor(x=torch.tensor(x))["y_interval"].numpy()
    inside = (y >= interval[:, 0]) & (y <= interval[:, 1])
    return inside, interval[:, 1] - interval[:, 0]


class TestSplit(unittest.TestCase):
    def test_margin_is_the_conformal_quantile_of_absolute_errors(self):
        predictor, cal, _ = build(SplitConformalRegressor, alpha=0.2, n_cal=99)
        errors = np.sort(np.abs(cal.y.astype(np.float64) - cal.x[:, 0]))
        self.assertEqual(predictor.q, errors[int(np.ceil(0.8 * 100)) - 1])
        interval = predictor(x=torch.tensor(cal.x[:5]))["y_interval"].numpy()
        np.testing.assert_allclose(interval[:, 0], cal.x[:5, 0] - predictor.q)
        np.testing.assert_allclose(interval[:, 1], cal.x[:5, 0] + predictor.q)

    def test_too_few_samples_give_infinite_intervals(self):
        predictor, cal, _ = build(SplitConformalRegressor, alpha=0.1, n_cal=8)
        self.assertEqual(predictor.q, np.inf)
        inside, width = coverage(predictor, cal.x, cal.y)
        self.assertTrue(inside.all() and np.isinf(width).all())


class TestNormalizedAndQuantile(unittest.TestCase):
    def test_cqr_score_and_interval_follow_the_paper(self):
        predictor, cal, _ = build(ConformalizedQuantileRegressor, alpha=0.2, n_cal=99)
        low, high = (m.predict(cal.x) for m in predictor.quantiles)
        low, high = np.minimum(low, high), np.maximum(low, high)
        scores = np.sort(np.maximum(low - cal.y, cal.y - high))
        self.assertAlmostEqual(predictor.q, scores[int(np.ceil(0.8 * 100)) - 1])
        interval = predictor(x=torch.tensor(cal.x[:7]))["y_interval"].numpy()
        np.testing.assert_allclose(interval[:, 0], low[:7] - predictor.q)
        np.testing.assert_allclose(interval[:, 1], high[:7] + predictor.q)
        self.assertEqual([m.quantile for m in predictor.quantiles], [0.1, 0.9])

    def test_normalized_scores_and_interval(self):
        predictor, cal, _ = build(NormalizedResidualRegressor, alpha=0.2, n_cal=99)
        rho = predictor.difficulty.predict(cal.x) + predictor.offset
        scores = np.sort(np.abs(cal.y.astype(np.float64) - cal.x[:, 0]) / rho)
        self.assertAlmostEqual(predictor.q, scores[int(np.ceil(0.8 * 100)) - 1])
        interval = predictor(x=torch.tensor(cal.x[:7]))["y_interval"].numpy()
        np.testing.assert_allclose((interval[:, 1] - interval[:, 0]) / 2, predictor.q * rho[:7])
        np.testing.assert_allclose((interval[:, 1] + interval[:, 0]) / 2, cal.x[:7, 0], rtol=1e-6)

    def test_the_floor_is_a_share_of_the_mean_training_error(self):
        x, y = draw(np.random.default_rng(0), 1500)  # the training draw of build(seed=0)
        mean_error = np.abs(y.astype(np.float64) - x[:, 0]).mean()
        for floor in (0.1, 0.5):
            predictor, _, _ = build(NormalizedResidualRegressor, n_cal=50, floor=floor)
            self.assertAlmostEqual(predictor.offset, floor * mean_error, places=6)

    def test_adaptive_methods_cover_hard_inputs_that_split_misses(self):
        x, y = draw(np.random.default_rng(7), 20000)
        hard = x[:, 1] > 1.5
        covered = {}
        for method in (SplitConformalRegressor, NormalizedResidualRegressor, ConformalizedQuantileRegressor):
            predictor, _, _ = build(method, alpha=0.1, n_cal=2000)
            inside, width = coverage(predictor, x, y)
            self.assertAlmostEqual(inside.mean(), 0.9, delta=0.025, msg=method.__name__)
            covered[method] = inside[hard].mean()
            if method is not SplitConformalRegressor:
                self.assertGreater(width[hard].mean(), 2 * width[x[:, 1] < 0.4].mean(), method.__name__)
        # No method guarantees coverage on a subgroup; the adaptive ones miss far less.
        split = covered[SplitConformalRegressor]
        self.assertLess(split, 0.82)
        self.assertGreater(covered[NormalizedResidualRegressor], split + 0.05)
        self.assertGreater(covered[ConformalizedQuantileRegressor], split + 0.05)

    def test_marginal_coverage_over_calibration_draws(self):
        x, y = draw(np.random.default_rng(8), 5000)
        for method in (SplitConformalRegressor, NormalizedResidualRegressor, ConformalizedQuantileRegressor):
            values = []
            for seed in range(25):
                predictor, _, _ = build(method, alpha=0.2, n_train=300, n_cal=199, seed=seed)
                values.append(coverage(predictor, x, y)[0].mean())
            mean, se = np.mean(values), np.std(values, ddof=1) / 5
            self.assertGreaterEqual(mean, 0.8 - 3 * se, method.__name__)
            self.assertLess(mean, 0.83, method.__name__)


class TestUse(unittest.TestCase):
    def test_methods_with_a_helper_model_need_fit_first(self):
        for method in (NormalizedResidualRegressor, ConformalizedQuantileRegressor):
            with self.assertRaisesRegex(RuntimeError, "fit"):
                method(RegressionModel(), alpha=0.1).calibrate(Data(*draw(np.random.default_rng(0), 5)))

    def test_forward_before_calibration_fails(self):
        with self.assertRaises(RuntimeError):
            SplitConformalRegressor(RegressionModel(), alpha=0.1)(x=torch.zeros(1, 2))

    def test_embeddings_are_not_leaked_unless_asked(self):
        predictor, cal, _ = build(ConformalizedQuantileRegressor, n_train=100, n_cal=50)
        self.assertNotIn("embed", predictor(x=torch.tensor(cal.x[:2])))
        self.assertIn("embed", predictor(x=torch.tensor(cal.x[:2]), embed=True))

    def test_arguments(self):
        class Classifier(RegressionModel):
            mode = "binary"

        with self.assertRaises(NotImplementedError):
            SplitConformalRegressor(Classifier(), alpha=0.1)
        for alpha in (0.0, 1.0):
            with self.assertRaises(ValueError):
                SplitConformalRegressor(RegressionModel(), alpha=alpha)
        with self.assertRaises(TypeError):
            SplitConformalRegressor(RegressionModel(), alpha="0.1")
        with self.assertRaises(ValueError):
            NormalizedResidualRegressor(RegressionModel(), alpha=0.1, floor=0.0)

    def test_empty_dataset_is_refused(self):
        empty = Data(np.zeros((0, 2), dtype=np.float32), np.zeros(0, dtype=np.float32))
        with mock.patch(PATH, fake_prepare), self.assertRaisesRegex(ValueError, "empty"):
            SplitConformalRegressor(RegressionModel(), alpha=0.1).calibrate(empty)


class TestSharedFit(unittest.TestCase):
    """A fitted helper moved to a new instance behaves like fitting that instance."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        x = rng.normal(size=(200, 4))
        cls.parts = [
            (x[a:b, 0], x[a:b, 0] + rng.normal(size=b - a) * (1 + np.abs(x[a:b, 1])), x[a:b])
            for a, b in ((0, 120), (120, 200))
        ]

    def make(self, cls, **kwargs):
        method = cls.__new__(cls)
        method.alpha, method.random_state, method.fitted = 0.2, 3, False
        for name, value in kwargs.items():
            setattr(method, name, value)
        return method

    def check(self, cls, first, second):
        train, new = self.parts
        donor = self.make(cls, **first)
        donor._fit(*train)
        donor.fitted = True
        taker, direct = self.make(cls, **second), self.make(cls, **second)
        taker.load_fit_state(donor.fit_state())
        direct._fit(*train)
        self.assertTrue(taker.fitted)
        np.testing.assert_allclose(taker._scores(*new), direct._scores(*new))
        return taker, direct

    def test_forest_is_shared_across_floors_and_threads(self):
        taker, _ = self.check(
            NormalizedResidualRegressor, {"floor": 0.01, "n_jobs": None}, {"floor": 1.0, "n_jobs": 2}
        )
        self.assertAlmostEqual(taker.offset, taker.mean_error)
        self.assertEqual(taker.difficulty.n_jobs, None)

    def test_quantile_regressors(self):
        self.check(ConformalizedQuantileRegressor, {}, {})
        self.assertIn("alpha", ConformalizedQuantileRegressor.fit_params)

    def test_only_a_fitted_state_of_the_same_kind(self):
        with self.assertRaisesRegex(RuntimeError, "not fitted"):
            self.make(NormalizedResidualRegressor).fit_state()
        with self.assertRaisesRegex(ValueError, "expected"):
            self.make(ConformalizedQuantileRegressor).load_fit_state({"difficulty": 1})


if __name__ == "__main__":
    unittest.main()
