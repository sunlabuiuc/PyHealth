import unittest

import numpy as np
import torch

from pyhealth.calib.predictioninterval import EnbPI, bootstrap_indices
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


class TestBootstrap(unittest.TestCase):
    def test_with_replacement_and_seeded(self):
        rows = bootstrap_indices(1000, n_models=20, random_state=1)
        self.assertEqual(rows.shape, (20, 1000))
        self.assertTrue(((rows >= 0) & (rows < 1000)).all())
        left_out = np.mean([1 - len(np.unique(r)) / 1000 for r in rows])
        self.assertAlmostEqual(left_out, 0.368, delta=0.01)
        np.testing.assert_array_equal(rows, bootstrap_indices(1000, n_models=20, random_state=1))
        self.assertFalse(np.array_equal(rows, bootstrap_indices(1000, n_models=20, random_state=2)))

    def test_blocks(self):
        rows = bootstrap_indices(10, n_models=200, block_size=4, random_state=0)
        self.assertEqual(rows.shape, (200, 10))
        for row in rows:
            for start in (0, 4, 8):
                block = row[start : start + 4]
                np.testing.assert_array_equal(block, np.arange(block[0], block[0] + len(block)))
        # blocks start anywhere, so the last rows are drawn too
        self.assertEqual(set(rows[:, 0].tolist()), set(range(7)))
        self.assertEqual(set(rows.ravel().tolist()), set(range(10)))

    def test_bad_arguments(self):
        for args in ((0, 2, 1), (5, 1, 1), (5, 2, 0), (5, 2, 6)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                bootstrap_indices(*args)


class TestEnbPI(unittest.TestCase):
    def test_leave_one_out_by_hand(self):
        models = [Line(0, 1), Line(0, 2), Line(0, 6)]  # constants 1, 2, 6
        # row 0 left out by models 1, 2; row 1 by model 0; row 2 by none; row 3 by all
        rows = np.array([[0, 0, 2, 2], [1, 2, 1, 2], [1, 2, 2, 1]])
        predictor = EnbPI(models, rows, alpha=0.2)
        predictor.fit(dataset([0, 0, 0, 0], [10, 20, 30, 40]))
        # leave-one-out: row 0 -> mean(2, 6) = 4, row 1 -> 1, row 3 -> mean(1, 2, 6) = 3
        np.testing.assert_allclose(predictor._window, [10 - 4, 20 - 1, 40 - 3])
        np.testing.assert_allclose(predictor.weights, (np.array([0, 0.5, 0.5]) + [1, 0, 0] + np.full(3, 1 / 3)) / 3)
        out = predictor(**batch([0.0]))
        self.assertAlmostEqual(float(out["y_prob"]), float(predictor.weights @ [1, 2, 6]))

    def test_the_shortest_interval_is_chosen(self):
        predictor = EnbPI([Line(), Line()], bootstrap_indices(4, n_models=2), alpha=0.2)
        predictor.weights = np.array([0.5, 0.5])
        errors = np.concatenate([np.zeros(80), np.linspace(0, 100, 20)])  # long right tail
        predictor._window = errors
        low, high = predictor._bounds()
        widths = [np.quantile(errors, min(0.8 + b, 1)) - np.quantile(errors, b) for b in np.linspace(0, 0.2, 101)]
        self.assertAlmostEqual(high - low, min(widths))
        self.assertEqual(low, 0.0)
        predictor._window = -errors  # long left tail: the other end moves
        low, high = predictor._bounds()
        self.assertEqual(high, 0.0)
        self.assertAlmostEqual(high - low, min(widths))

    def test_outcomes_slide_the_window(self):
        rows = bootstrap_indices(6, n_models=8, random_state=3)
        train = dataset(np.zeros(6), [1, 2, 3, 4, 5, 6])
        for every, expected in ((1, [4, 5, 6, 10, 20, 30]), (2, [3, 4, 5, 6, 10, 20])):
            with self.subTest(update_every=every):
                predictor = EnbPI([Line(0, 0)] * 8, rows, alpha=0.2, update_every=every)
                predictor.fit(train)
                np.testing.assert_allclose(predictor._window, [1, 2, 3, 4, 5, 6])
                predictor(**batch([0, 0, 0], [10, 20, 30]))
                np.testing.assert_allclose(predictor._window, expected)
                predictor.reset()
                np.testing.assert_allclose(predictor._window, [1, 2, 3, 4, 5, 6])

    def test_each_row_is_predicted_before_its_outcome_is_used(self):
        rows = bootstrap_indices(6, n_models=8, random_state=3)
        predictor = EnbPI([Line(0, 0)] * 8, rows, alpha=0.01)
        predictor.fit(dataset(np.zeros(6), [-1, 1, -1, 1, -1, 1]))
        out = predictor(**batch([0, 0], [50, 0]))
        first, second = out["y_interval"].numpy()
        np.testing.assert_allclose(first, [-1, 1])  # not yet aware of the 50
        self.assertGreater(second[1], 40)
        predictor.reset()
        blind = predictor(**batch([0, 0]))["y_interval"].numpy()
        np.testing.assert_allclose(blind, [[-1, 1], [-1, 1]])

    def test_calibration_data_streams_through_the_window(self):
        rows = bootstrap_indices(6, n_models=8, random_state=3)
        predictor = EnbPI([Line(0, 0)] * 8, rows, alpha=0.2)
        predictor.fit(dataset(np.zeros(6), [1, 2, 3, 4, 5, 6]))
        predictor.calibrate(dataset(np.zeros(2), [7, 8]))
        np.testing.assert_allclose(predictor._window, [3, 4, 5, 6, 7, 8])
        predictor(**batch([0], [100]))
        predictor.reset()
        np.testing.assert_allclose(predictor._window, [3, 4, 5, 6, 7, 8])
        predictor.calibrate(dataset(np.zeros(1), [9]))  # again: from the fitted errors
        np.testing.assert_allclose(predictor._window, [2, 3, 4, 5, 6, 9])

    def test_covers_on_simulated_data(self):
        rng = np.random.default_rng(0)
        x, test_x = rng.normal(size=800), rng.normal(size=1500)
        y, test_y = x + rng.normal(size=800), test_x + rng.normal(size=1500)
        rows = bootstrap_indices(800, n_models=25, random_state=0)
        models = []
        for row in rows:
            slope, offset = np.polyfit(x[row], y[row], 1)
            models.append(Line(float(slope), float(offset)))
        predictor = EnbPI(models, rows, alpha=0.1)
        predictor.fit(dataset(x, y))
        bounds = predictor(**batch(test_x, test_y))["y_interval"].numpy()
        covered = np.mean((test_y >= bounds[:, 0]) & (test_y <= bounds[:, 1]))
        self.assertAlmostEqual(covered, 0.9, delta=0.025)
        self.assertAlmostEqual(np.mean(bounds[:, 1] - bounds[:, 0]), 3.29, delta=0.3)

    def test_the_interval_is_the_one_np_quantile_gives(self):
        """The window is kept sorted as it moves; the bounds must not change at all."""
        rng = np.random.default_rng(1)
        for size, every, alpha in ((1, 1, 0.1), (2, 1, 0.5), (7, 3, 0.2), (50, 1, 0.05),
                                   (53, 8, 0.01), (5, 9, 0.2), (997, 1, 0.1)):
            with self.subTest(size=size, update_every=every, alpha=alpha):
                predictor = EnbPI([Line(), Line()], bootstrap_indices(4, n_models=2),
                                  alpha=alpha, update_every=every)
                predictor.weights = np.array([0.5, 0.5])
                predictor._window, predictor._pending = np.round(rng.standard_normal(size), 1), []
                for _ in range(120):
                    low = np.quantile(predictor._window, predictor.betas)
                    high = np.quantile(predictor._window, np.minimum(1 - alpha + predictor.betas, 1.0))
                    best = int(np.argmin(high - low))
                    self.assertEqual(predictor._bounds(), (low[best], high[best]))
                    predictor._observe(float(np.round(rng.standard_normal() * 3, 1)))  # with ties

    def test_a_missing_error_gives_no_interval(self):
        predictor = EnbPI([Line(), Line()], bootstrap_indices(4, n_models=2), alpha=0.2)
        predictor._window, predictor._pending = np.array([0.0, 1.0, 2.0]), []
        predictor._bounds()
        predictor._observe(float("nan"))
        self.assertTrue(np.isnan(predictor._bounds()).all())
        for value in (1.0, 2.0, 3.0):  # once it has left the window
            predictor._observe(value)
        low = np.quantile([1.0, 2.0, 3.0], predictor.betas)
        high = np.quantile([1.0, 2.0, 3.0], np.minimum(0.8 + predictor.betas, 1.0))
        best = int(np.argmin(high - low))
        self.assertEqual(predictor._bounds(), (low[best], high[best]))

    def test_one_pass_over_the_data_gives_each_member_its_predictions(self):
        models = [Line(1, 0), Line(2, 1), Line(0, 5)]
        data = dataset(np.arange(70.0), np.arange(70.0) * 3)
        predictor = EnbPI(models, bootstrap_indices(70, n_models=3), alpha=0.2)
        predictions, truth, _ = predictor._predict_all(data)
        x = np.arange(70.0)
        np.testing.assert_array_equal(predictions, np.stack([x, 2 * x + 1, np.full(70, 5.0)]))
        np.testing.assert_array_equal(truth, 3 * x)

    def test_a_saved_fit_gives_the_same_intervals(self):
        rng = np.random.default_rng(2)
        x, y = rng.normal(size=60), rng.normal(size=60)
        rows = bootstrap_indices(60, n_models=5, random_state=0)
        models = [Line(float(i), 0) for i in range(5)]
        fitted, loaded = EnbPI(models, rows), EnbPI(models, rows)
        fitted.fit(dataset(x, y))
        loaded.load_fit_state(fitted.fit_state())
        first = fitted(**batch(x[:20], y[:20]))["y_interval"].numpy()
        np.testing.assert_array_equal(loaded(**batch(x[:20], y[:20]))["y_interval"].numpy(), first)
        with self.assertRaisesRegex(ValueError, "not the fit"):
            EnbPI(models[:2], rows[:2]).load_fit_state(fitted.fit_state())
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            EnbPI(models, rows).fit_state()

    def test_misuse(self):
        rows = bootstrap_indices(4, n_models=2)
        with self.assertRaisesRegex(ValueError, "at least two"):
            EnbPI([Line()], rows[:1])
        with self.assertRaisesRegex(ValueError, "at least two"):
            EnbPI([Line(), Line(), Line()], rows)
        for kwargs, error in (({"alpha": 1.5}, ValueError), ({"alpha": True}, TypeError),
                              ({"update_every": 0}, ValueError), ({"n_beta": 0}, ValueError)):
            with self.subTest(kwargs=kwargs), self.assertRaises(error):
                EnbPI([Line(), Line()], rows, **kwargs)
        predictor = EnbPI([Line(), Line()], rows)
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            predictor(**batch([0.0]))
        with self.assertRaisesRegex(RuntimeError, "fitted"):
            predictor.calibrate(dataset([0], [0]))
        with self.assertRaisesRegex(ValueError, "do not refer"):
            predictor.fit(dataset(np.zeros(5), np.zeros(5)))
        with self.assertRaisesRegex(ValueError, "every sample"):
            EnbPI([Line(), Line()], np.tile(np.arange(4), (2, 1))).fit(dataset(np.zeros(4), np.zeros(4)))


class TestDebug(unittest.TestCase):
    def test_debug_fits_on_the_batches_it_reads(self):
        from pyhealth.datasets import create_sample_dataset
        from pyhealth.models import MLP

        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "x": rng.normal(size=4).tolist(), "y": float(rng.normal())}
            for i in range(100)
        ]
        data = create_sample_dataset(samples, {"x": "tensor"}, {"y": "regression"}, in_memory=True)
        models = [MLP(data).eval() for _ in range(3)]
        rows = bootstrap_indices(100, n_models=3, random_state=0)
        full = EnbPI(models, rows, alpha=0.2)
        full.fit(data)
        quick = EnbPI(models, rows, alpha=0.2, debug=True)
        quick.fit(data)
        quick.calibrate(data)
        # rows 0-31 are read; their leave-one-out errors are those of the full fit
        kept = len(quick.fit_state()["errors"])
        self.assertTrue(0 < kept <= 32)
        np.testing.assert_allclose(quick.fit_state()["errors"], full.fit_state()["errors"][:kept], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
