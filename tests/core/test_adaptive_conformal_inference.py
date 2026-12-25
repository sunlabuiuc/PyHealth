"""Adaptive conformal inference (Gibbs and Candes)."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset import AdaptiveConformalInference

PATH = "pyhealth.calib.predictionset.aci.prepare_numpy_dataset"


class Model(torch.nn.Module):
    """x holds logits (classification) or the prediction (regression)."""

    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.label_keys = ["label"]
        self.device = torch.device("cpu")
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        x = kwargs["x"].float()
        if self.mode == "regression":
            out = {"y_prob": x[:, :1]}
        elif self.mode == "binary":
            out = {"y_prob": torch.sigmoid(x[:, :1])}
        else:
            out = {"y_prob": torch.softmax(x, dim=1)}
        if "label" in kwargs:
            out["y_true"] = kwargs["label"]
        return out


class Data:
    def __init__(self, x, y):
        self.x, self.y = x, y


def fake_prepare(model, dataset, keys, **kwargs):
    out = model(x=torch.tensor(dataset.x), label=torch.tensor(dataset.y))
    return {k: out[k].numpy() for k in keys}


def calibrated(mode, x, y, **kwargs):
    method = AdaptiveConformalInference(Model(mode), **{"alpha": 0.1, "gamma": 0.02, **kwargs})
    with mock.patch(PATH, fake_prepare):
        method.calibrate(Data(x, y))
    return method


def classes(rng, n, noise=1.0, k=4):
    y = rng.integers(0, k, n)
    x = (noise * rng.normal(size=(n, k))).astype(np.float32)
    x[np.arange(n), y] += 2.0
    return x, y.astype(np.int64)


def numbers(rng, n, noise=1.0):
    x = rng.uniform(-1, 1, size=(n, 1)).astype(np.float32)
    y = (x[:, 0] + noise * rng.normal(size=n)).astype(np.float32)
    return x, y


class TestUpdateRule(unittest.TestCase):
    def test_levels_and_sets_follow_equation_two(self):
        rng = np.random.default_rng(0)
        x, y = classes(rng, 60)
        method = calibrated("multiclass", x, y, alpha=0.2, gamma=0.05)
        xt, yt = classes(rng, 40, noise=2.5)
        out = method(x=torch.tensor(xt), label=torch.tensor(yt))

        probabilities = torch.softmax(torch.tensor(xt), dim=1).numpy().astype(np.float64)
        calibration = 1 - torch.softmax(torch.tensor(x), dim=1).numpy().astype(np.float64)[np.arange(60), y]
        scores, level = list(calibration), 0.2
        for t in range(40):
            self.assertAlmostEqual(float(out["alpha_t"][t]), level, places=12)
            n = len(scores)
            rank = int(np.ceil((1 - level) * (n + 1) - 1e-9))
            q = np.inf if level <= 0 or rank > n else (-np.inf if level >= 1 else np.sort(scores)[rank - 1])
            expected = (1 - probabilities[t]) <= q
            np.testing.assert_array_equal(out["y_predset"][t].numpy(), expected)
            error = not expected[yt[t]]
            level = level + 0.05 * (0.2 - float(error))
            scores.append(1 - probabilities[t][yt[t]])

    def test_a_row_is_predicted_before_its_own_label_is_used(self):
        rng = np.random.default_rng(1)
        x, y = classes(rng, 50)
        xt, yt = classes(rng, 1)
        outputs = []
        for label in range(4):
            method = calibrated("multiclass", x, y)
            outputs.append(method(x=torch.tensor(xt), label=torch.tensor([label]))["y_predset"])
        for other in outputs[1:]:
            self.assertTrue(torch.equal(outputs[0], other))

    def test_batching_does_not_change_the_outcome(self):
        rng = np.random.default_rng(2)
        x, y = classes(rng, 50)
        xt, yt = classes(rng, 30)
        whole = calibrated("multiclass", x, y)(x=torch.tensor(xt), label=torch.tensor(yt))
        method = calibrated("multiclass", x, y)
        parts = [method(x=torch.tensor(xt[i:i + 7]), label=torch.tensor(yt[i:i + 7])) for i in range(0, 30, 7)]
        self.assertTrue(torch.equal(whole["y_predset"], torch.cat([p["y_predset"] for p in parts])))

    def test_without_labels_nothing_changes_and_reset_restarts(self):
        rng = np.random.default_rng(3)
        x, y = classes(rng, 50)
        method = calibrated("multiclass", x, y)
        xt, yt = classes(rng, 20, noise=3.0)
        before = method(x=torch.tensor(xt))
        again = method(x=torch.tensor(xt))
        self.assertTrue(torch.equal(before["y_predset"], again["y_predset"]))
        self.assertEqual(method.alpha_t, 0.1)
        method(x=torch.tensor(xt), label=torch.tensor(yt))
        self.assertNotEqual(method.alpha_t, 0.1)
        method.reset()
        self.assertEqual(method.alpha_t, 0.1)
        self.assertEqual(len(method._scores), 50)

    def test_window_keeps_the_latest_scores(self):
        rng = np.random.default_rng(4)
        x, y = classes(rng, 50)
        method = calibrated("multiclass", x, y, window=10)
        self.assertEqual(len(method._scores), 10)
        method(x=torch.tensor(x[:5]), label=torch.tensor(y[:5]))
        self.assertEqual(len(method._scores), 10)

    def test_levels_outside_the_unit_interval(self):
        x, y = classes(np.random.default_rng(5), 30)
        method = calibrated("multiclass", x, y)
        method.alpha_t = -0.01
        self.assertTrue(method(x=torch.tensor(x[:3]))["y_predset"].all())
        method.alpha_t = 1.01
        self.assertFalse(method(x=torch.tensor(x[:3]))["y_predset"].any())


class TestLongRunCoverage(unittest.TestCase):
    def test_miscoverage_stays_within_proposition_bound_under_shift(self):
        rng = np.random.default_rng(6)
        x, y = classes(rng, 200, noise=0.5)
        steps, alpha, gamma = 3000, 0.1, 0.02
        # the noise triples half way: a fixed threshold would then miss far more
        first, second = classes(rng, steps // 2, noise=0.5), classes(rng, steps // 2, noise=2.5)
        xt = np.concatenate([first[0], second[0]])
        yt = np.concatenate([first[1], second[1]])
        method = calibrated("multiclass", x, y, alpha=alpha, gamma=gamma, window=200)
        sets = method(x=torch.tensor(xt), label=torch.tensor(yt))["y_predset"].numpy()
        errors = ~sets[np.arange(steps), yt]
        bound = (max(alpha, 1 - alpha) + gamma) / (steps * gamma)
        self.assertLessEqual(abs(errors.mean() - alpha), bound)
        calibration = 1 - torch.softmax(torch.tensor(x), 1).numpy()[np.arange(200), y]
        fixed = np.quantile(calibration, 0.9)
        static = (1 - torch.softmax(torch.tensor(xt), 1).numpy()[np.arange(steps), yt]) > fixed
        self.assertGreater(static[steps // 2:].mean(), 0.2)
        self.assertLess(abs(errors[steps // 2:].mean() - alpha), 0.05)

    def test_regression_intervals_adapt(self):
        rng = np.random.default_rng(7)
        x, y = numbers(rng, 200, noise=0.2)
        xt, yt = numbers(rng, 2000, noise=1.5)
        method = calibrated("regression", x, y, alpha=0.2, gamma=0.02, window=200)
        interval = method(x=torch.tensor(xt), label=torch.tensor(yt))["y_interval"].numpy()
        missed = (yt < interval[:, 0]) | (yt > interval[:, 1])
        self.assertLess(abs(missed.mean() - 0.2), (0.8 + 0.02) / (2000 * 0.02))
        width = interval[:, 1] - interval[:, 0]
        self.assertGreater(np.median(width[-500:]), 3 * width[0])


class TestUse(unittest.TestCase):
    def test_binary_models_give_two_class_sets(self):
        rng = np.random.default_rng(8)
        x = rng.normal(size=(60, 1)).astype(np.float32)
        y = (rng.uniform(size=60) < 1 / (1 + np.exp(-x[:, 0]))).astype(np.float32)
        method = calibrated("binary", x, y)
        out = method(x=torch.tensor(x[:5]), label=torch.tensor(y[:5]))
        self.assertEqual(tuple(out["y_predset"].shape), (5, 2))
        self.assertEqual(out["y_prob"].shape[0], 5)

    def test_binary_sets_name_the_right_class(self):
        # A confident, correct model: logit +8 means class 1, -6 means class 0. The two
        # confidences differ, so no threshold sits on a rounding-level tie.
        x = np.tile(np.array([[8.0], [-6.0]], dtype=np.float32), (40, 1))
        y = (x[:, 0] > 0).astype(np.float32)
        method = calibrated("binary", x, y, alpha=0.2)
        sets = method(x=torch.tensor(x[:2]))["y_predset"].numpy()
        np.testing.assert_array_equal(sets, [[False, True], [True, False]])

    def test_arguments(self):
        class Other(Model):
            pass

        with self.assertRaises(NotImplementedError):
            AdaptiveConformalInference(Other("multilabel"), alpha=0.1)
        for bad in ({"alpha": 0.0}, {"gamma": 0.0}, {"window": 0}, {"window": 2.5}):
            with self.assertRaises(ValueError):
                AdaptiveConformalInference(Model("multiclass"), **{"alpha": 0.1, **bad})
        with self.assertRaises(TypeError):
            AdaptiveConformalInference(Model("multiclass"), alpha="a")
        method = AdaptiveConformalInference(Model("multiclass"), alpha=0.1)
        with self.assertRaises(RuntimeError):
            method(x=torch.zeros(1, 4))
        with self.assertRaises(RuntimeError):
            method.reset()
        x, y = classes(np.random.default_rng(9), 20)
        method = calibrated("multiclass", x, y)
        with self.assertRaisesRegex(ValueError, "one label per row"):
            method(x=torch.tensor(x[:4]), label=torch.tensor(y[:3]))

    def test_empty_calibration_is_refused(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            calibrated("multiclass", np.zeros((0, 4), np.float32), np.zeros(0, np.int64))



class TestSortedScores(unittest.TestCase):
    """The running sorted list gives the quantile of sorting all scores each step."""

    def test_matches_the_split_conformal_quantile_with_and_without_a_window(self):
        from pyhealth.calib.predictionset.base_conformal import _query_quantile

        rng = np.random.default_rng(0)
        for window in (None, 1, 7, 40):
            with self.subTest(window=window):
                method = AdaptiveConformalInference.__new__(AdaptiveConformalInference)
                method.window, method.alpha, method.gamma = window, 0.2, 0.05
                # rounded scores, so the window often drops one of several equal values
                method._calibration_scores = np.round(rng.random(25), 1)
                method.reset()
                for step in range(300):
                    expected = (
                        np.inf if method.alpha_t <= 0 else -np.inf if method.alpha_t >= 1
                        else _query_quantile(np.asarray(method._scores), method.alpha_t)
                    )
                    threshold = method._threshold()
                    self.assertEqual(threshold, expected, step)
                    score = round(float(rng.random()), 1)
                    method._update(score, score > threshold)
                self.assertEqual(method._sorted, sorted(method._scores))
                self.assertEqual(len(method._scores), min(window or 325, 325))

if __name__ == "__main__":
    unittest.main()
