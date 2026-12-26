"""CV+, CV-minmax and jackknife+-after-bootstrap intervals."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictioninterval import (
    CVPlus,
    JackknifePlusAfterBootstrap,
    bootstrap_indices,
)
from pyhealth.calib.predictioninterval.jackknife_plus import conformal_ranks
from pyhealth.datasets import create_sample_dataset


class Line(torch.nn.Module):
    """Predicts slope * x + offset."""

    mode = "regression"
    label_keys = ["y"]

    def __init__(self, slope=1.0, offset=0.0):
        super().__init__()
        self.slope, self.offset = slope, offset
        self.weight = torch.nn.Parameter(torch.zeros(1))

    @property
    def device(self):
        return self.weight.device

    def forward(self, x, y=None, **kwargs):
        out = {"y_prob": self.slope * x.double() + self.offset}
        if y is not None:
            out["y_true"] = y
        return out


def dataset(x, y):
    samples = [{"patient_id": f"p{i}", "x": [float(a)], "y": [float(b)]} for i, (a, b) in enumerate(zip(x, y))]
    return create_sample_dataset(samples, {"x": "tensor"}, {"y": "tensor"})


def batch(x, y=None):
    out = {"x": torch.tensor(x, dtype=torch.float32)[:, None]}
    if y is not None:
        out["y"] = torch.tensor(y, dtype=torch.float32)[:, None]
    return out


def reference(centers_fn, residuals, x, alpha):
    """The paper's interval by loops: lower/upper rank values of centers -/+ residuals."""
    n = len(residuals); low_rank, high_rank = conformal_ranks(n, alpha)
    out = []
    for point in x:
        centers = np.array([centers_fn(i, point) for i in range(n)])
        lower, upper = np.sort(centers - residuals), np.sort(centers + residuals)
        out.append((-np.inf if low_rank < 1 else lower[low_rank - 1], np.inf if high_rank > n else upper[high_rank - 1]))
    return np.array(out)


class TestCVPlus(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.x, self.y = rng.normal(size=24), rng.normal(size=24)
        self.models = [Line(0.5, 0.2), Line(1.0, -0.3), Line(-0.5, 0.1)]
        self.folds = np.arange(24) % 3
        self.train = dataset(self.x, self.y)
        self.test_x = np.array([-1.0, 0.3, 2.0])

    def _centers(self, i, point):
        m = self.models[self.folds[i]]
        return m.slope * point + m.offset

    def test_plus_matches_the_definition_by_loops(self):
        residuals = np.array([abs(self.y[i] - self._centers(i, self.x[i])) for i in range(24)])
        for alpha in (0.05, 0.1, 0.3):
            predictor = CVPlus(self.models, self.folds, alpha=alpha); predictor.fit(self.train)
            np.testing.assert_allclose(predictor.errors, residuals, atol=1e-5)
            out = predictor(**batch(self.test_x))["y_interval"].numpy()
            np.testing.assert_allclose(out, reference(self._centers, residuals, self.test_x, alpha), atol=1e-5)

    def test_minmax_is_the_wider_envelope(self):
        predictor = CVPlus(self.models, self.folds, alpha=0.1, variant="minmax"); predictor.fit(self.train)
        plus = CVPlus(self.models, self.folds, alpha=0.1); plus.fit(self.train)
        out = predictor(**batch(self.test_x))["y_interval"].numpy(); narrow = plus(**batch(self.test_x))["y_interval"].numpy()
        _, high_rank = conformal_ranks(24, 0.1); spread = np.sort(predictor.errors)[high_rank - 1]
        centers = np.array([[m.slope * p + m.offset for m in self.models] for p in self.test_x])
        np.testing.assert_allclose(out[:, 0], centers.min(axis=1) - spread, atol=1e-5)
        np.testing.assert_allclose(out[:, 1], centers.max(axis=1) + spread, atol=1e-5)
        self.assertTrue((out[:, 0] <= narrow[:, 0] + 1e-9).all() and (out[:, 1] >= narrow[:, 1] - 1e-9).all())

    def test_an_alpha_too_small_for_the_sample_gives_infinite_ends(self):
        predictor = CVPlus(self.models, self.folds, alpha=0.01); predictor.fit(self.train)           # floor(0.01 * 25) = 0, ceil(0.99 * 25) = 25 > 24
        out = predictor(**batch(self.test_x))["y_interval"].numpy()
        self.assertTrue(np.isneginf(out[:, 0]).all() and np.isposinf(out[:, 1]).all())

    def test_point_prediction_is_the_mean_and_truth_is_returned(self):
        predictor = CVPlus(self.models, self.folds); predictor.fit(self.train)
        out = predictor(**batch(self.test_x, self.test_x * 0.0))
        np.testing.assert_allclose(out["y_prob"].numpy().reshape(-1), np.mean([[m.slope * p + m.offset for m in self.models] for p in self.test_x], axis=1))
        self.assertEqual(tuple(out["y_true"].shape), (3, 1))

    def test_fit_state_round_trip_and_checks(self):
        predictor = CVPlus(self.models, self.folds); predictor.fit(self.train)
        other = CVPlus(self.models, self.folds); other.load_fit_state(predictor.fit_state())
        np.testing.assert_array_equal(predictor(**batch(self.test_x))["y_interval"].numpy(), other(**batch(self.test_x))["y_interval"].numpy())
        with self.assertRaises(RuntimeError):
            CVPlus(self.models, self.folds)(**batch(self.test_x))
        with self.assertRaises(ValueError):
            CVPlus(self.models, self.folds[:-1]).fit(self.train)                          # folds of another length
        with self.assertRaises(ValueError):
            CVPlus(self.models, np.zeros(24, dtype=int))                                  # only one fold used
        with self.assertRaises(ValueError):
            CVPlus(self.models, self.folds, variant="max")
        for alpha in (0.0, 1.0, True):
            with self.assertRaises(ValueError):
                CVPlus(self.models, self.folds, alpha=alpha)


class TestJackknifePlusAfterBootstrap(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.x, self.y = rng.normal(size=30), rng.normal(size=30)
        self.models = [Line(s, o) for s, o in ((0.5, 0.2), (1.0, -0.3), (-0.5, 0.1), (0.2, 0.0), (0.9, 0.4), (0.0, -0.2))]
        self.indices = bootstrap_indices(30, n_models=6, random_state=3)
        self.train = dataset(self.x, self.y)
        self.test_x = np.array([-1.0, 0.3, 2.0])

    def _reference_share(self, groups=None):
        usable, share = [], []
        for i in range(30):
            if groups is None:
                bag = [i not in set(rows.tolist()) for rows in self.indices]
            else:
                bag = [groups[i] not in set(groups[rows].tolist()) for rows in self.indices]
            if any(bag):
                usable.append(i); share.append(np.array(bag, float) / sum(bag))
        return np.array(usable), np.array(share)

    def _check(self, groups):
        usable, share = self._reference_share(groups)
        predictor = JackknifePlusAfterBootstrap(self.models, self.indices, alpha=0.1, groups=groups); predictor.fit(self.train)
        np.testing.assert_allclose(predictor.share, share)
        slopes, offsets = np.array([m.slope for m in self.models]), np.array([m.offset for m in self.models])
        loo = lambda i, point: share[i] @ (slopes * point + offsets)
        residuals = np.array([abs(self.y[j] - loo(i, self.x[j])) for i, j in enumerate(usable)])
        np.testing.assert_allclose(predictor.errors, residuals, atol=1e-5)
        out = predictor(**batch(self.test_x))["y_interval"].numpy()
        np.testing.assert_allclose(out, reference(loo, residuals, self.test_x, 0.1), atol=1e-5)

    def test_matches_the_algorithm_by_loops(self):
        self._check(None)

    def test_patient_level_out_of_bag_matches_loops_and_is_stricter(self):
        groups = np.arange(30) // 3                                                       # three rows per patient
        self._check(groups)
        row_level = JackknifePlusAfterBootstrap(self.models, self.indices); row_level.fit(self.train)
        grouped = JackknifePlusAfterBootstrap(self.models, self.indices, groups=groups); grouped.fit(self.train)
        self.assertLessEqual(grouped.share.shape[0], row_level.share.shape[0])
        self.assertLessEqual((grouped.share > 0).sum() / grouped.share.shape[0], (row_level.share > 0).sum() / row_level.share.shape[0] + 1e-12)

    def test_state_round_trip_and_checks(self):
        predictor = JackknifePlusAfterBootstrap(self.models, self.indices); predictor.fit(self.train)
        other = JackknifePlusAfterBootstrap(self.models, self.indices); other.load_fit_state(predictor.fit_state())
        np.testing.assert_array_equal(predictor(**batch(self.test_x))["y_interval"].numpy(), other(**batch(self.test_x))["y_interval"].numpy())
        with self.assertRaises(ValueError):
            JackknifePlusAfterBootstrap(self.models, self.indices[:-1])
        with self.assertRaises(ValueError):
            JackknifePlusAfterBootstrap(self.models, self.indices, groups=np.arange(5))
        with self.assertRaises(ValueError):
            JackknifePlusAfterBootstrap(self.models, self.indices + 100).fit(self.train)
        with self.assertRaises(ValueError):                                              # every row in every sample
            JackknifePlusAfterBootstrap(self.models, np.tile(np.arange(30), (6, 1))).fit(self.train)


class Linear(torch.nn.Module):
    """A fitted least-squares line, for the coverage simulation."""

    mode = "regression"
    label_keys = ["y"]

    def __init__(self, x, y):
        super().__init__()
        design = np.stack([x, np.ones_like(x)], 1)
        self.weight = torch.nn.Parameter(torch.tensor(np.linalg.lstsq(design, y, rcond=None)[0]), requires_grad=False)

    @property
    def device(self):
        return self.weight.device

    def forward(self, x, y=None, **kwargs):
        out = {"y_prob": x.double() * self.weight[0] + self.weight[1]}
        if y is not None:
            out["y_true"] = y
        return out


class TestCoverage(unittest.TestCase):
    """A linear model on linear data with heteroscedastic noise: coverage near the target, never far below it."""

    def _draw(self, n, rng):
        x = rng.uniform(-2, 2, size=n)
        return x, 2 * x + rng.normal(size=n) * (0.5 + 0.5 * np.abs(x))

    def test_cv_plus_and_jackknife_plus_after_bootstrap_reach_the_target(self):
        rng = np.random.default_rng(11); alpha, reps = 0.1, 30
        cover = {"plus": [], "minmax": [], "jab": []}
        for _ in range(reps):
            x, y = self._draw(200, rng); fresh_x, fresh_y = self._draw(3000, rng)
            folds = rng.permutation(np.arange(200) % 5)                      # five equal folds of the 200 rows
            members = [Linear(x[folds != k], y[folds != k]) for k in range(5)]
            train = dataset(x, y)
            for variant in ("plus", "minmax"):
                predictor = CVPlus(members, folds, alpha=alpha, variant=variant); predictor.fit(train)
                out = predictor(**batch(fresh_x))["y_interval"].numpy()
                cover[variant].append(np.mean((fresh_y >= out[:, 0]) & (fresh_y <= out[:, 1])))
            rows = bootstrap_indices(200, 40, 1, int(rng.integers(1 << 30)))
            bag = [Linear(x[r], y[r]) for r in rows]
            predictor = JackknifePlusAfterBootstrap(bag, rows, alpha=alpha); predictor.fit(train)
            out = predictor(**batch(fresh_x))["y_interval"].numpy()
            cover["jab"].append(np.mean((fresh_y >= out[:, 0]) & (fresh_y <= out[:, 1])))
        self.assertGreater(np.mean(cover["plus"]), 0.87); self.assertLess(np.mean(cover["plus"]), 0.95)
        self.assertGreater(np.mean(cover["jab"]), 0.87); self.assertLess(np.mean(cover["jab"]), 0.96)
        self.assertGreaterEqual(np.mean(cover["minmax"]), np.mean(cover["plus"]) - 1e-9)     # the envelope is never narrower


class TestSeveralLevels(unittest.TestCase):
    """One pass for several levels equals one pass per level."""

    def test_forward_many_equals_forward_per_level(self):
        rng = np.random.default_rng(3)
        x, y = rng.normal(size=40), rng.normal(size=40)
        models = [Line(0.5, 0.2), Line(1.0, -0.3), Line(-0.5, 0.1), Line(0.2, 0.0)]
        folds = np.arange(40) % 4
        train = dataset(x, y)
        levels = [0.05, 0.1, 0.2, 0.3]
        for variant in ("plus", "minmax"):
            many = CVPlus(models, folds, alpha=0.1, variant=variant); many.fit(train)
            out = many.forward_many(levels, **batch(np.array([-1.0, 0.3, 2.0]), np.zeros(3)))
            for i, level in enumerate(levels):
                single = CVPlus(models, folds, alpha=level, variant=variant); single.fit(train)
                np.testing.assert_allclose(out["y_intervals"][:, i, :], single(**batch(np.array([-1.0, 0.3, 2.0])))["y_interval"].numpy(), atol=1e-9)
        indices = bootstrap_indices(40, n_models=6, random_state=1)
        ensemble = [Line(s, o) for s, o in ((0.5, 0.2), (1.0, -0.3), (-0.5, 0.1), (0.2, 0.0), (0.9, 0.4), (0.0, -0.2))]
        many = JackknifePlusAfterBootstrap(ensemble, indices, alpha=0.1); many.fit(train)
        out = many.forward_many(levels, **batch(np.array([0.5, -2.0]), np.zeros(2)))
        for i, level in enumerate(levels):
            single = JackknifePlusAfterBootstrap(ensemble, indices, alpha=level); single.fit(train)
            np.testing.assert_allclose(out["y_intervals"][:, i, :], single(**batch(np.array([0.5, -2.0])))["y_interval"].numpy(), atol=1e-9)

    def test_infinite_ends_survive_the_batched_levels(self):
        rng = np.random.default_rng(4)
        x, y = rng.normal(size=12), rng.normal(size=12)
        predictor = CVPlus([Line(0.5, 0.2), Line(1.0, -0.3), Line(-0.5, 0.1)], np.arange(12) % 3, alpha=0.1); predictor.fit(dataset(x, y))
        out = predictor.forward_many([0.01, 0.2], **batch(np.array([0.0]), np.zeros(1)))
        self.assertTrue(np.isneginf(out["y_intervals"][0, 0, 0]) and np.isposinf(out["y_intervals"][0, 0, 1]))     # 12 rows cannot give a 99 percent interval
        self.assertTrue(np.isfinite(out["y_intervals"][0, 1]).all())


class TestDebugAndLevels(unittest.TestCase):
    def test_a_debug_fit_is_usable_and_rests_on_the_rows_it_read(self):
        rng = np.random.default_rng(5)
        train = dataset(rng.normal(size=400), rng.normal(size=400))
        read = np.r_[0:32, 320:352]  # batches 0 and 10 of 32 rows
        models = [Line(s, o) for s, o in ((0.5, 0.2), (1.0, -0.3), (-0.5, 0.1), (0.2, 0.0), (0.9, 0.4), (0.0, -0.2))]
        folds, indices = np.arange(400) % 6, bootstrap_indices(400, n_models=6, random_state=1)
        for build in (lambda **kw: CVPlus(models, folds, **kw), lambda **kw: JackknifePlusAfterBootstrap(models, indices, **kw)):
            full, quick = build(), build(debug=True)
            full.fit(train)
            quick.fit(train)
            # the bootstrap method keeps residuals only for rows that some model did not see
            kept = np.ones(400, dtype=bool)
            if isinstance(full, JackknifePlusAfterBootstrap):
                kept = ~np.all([np.isin(np.arange(400), rows) for rows in indices], axis=0)
            residual = np.full(400, np.nan)
            residual[kept] = full.errors
            np.testing.assert_allclose(quick.errors, residual[read][kept[read]])
            self.assertTrue(torch.isfinite(quick(**batch(np.array([0.3, -1.0])))["y_interval"]).all())
            state = quick.fit_state()
            again = build(debug=True)
            again.load_fit_state(state)
            torch.testing.assert_close(again(**batch(np.array([0.3])))["y_interval"], quick(**batch(np.array([0.3])))["y_interval"])

    def test_forward_many_refuses_levels_outside_the_unit_interval(self):
        rng = np.random.default_rng(6)
        predictor = CVPlus([Line(0.5, 0.2), Line(1.0, -0.3)], np.arange(20) % 2)
        predictor.fit(dataset(rng.normal(size=20), rng.normal(size=20)))
        with self.assertRaises(ValueError):
            predictor.forward_many([0.1, 1.5], **batch(np.array([0.0])))


if __name__ == "__main__":
    unittest.main()
