"""Conformal risk control (Angelopoulos et al.) for multilabel sets."""

import unittest
from unittest import mock

import numpy as np
import torch

from pyhealth.calib.predictionset import ConformalRiskControl
from pyhealth.calib.predictionset.crc import _crc_threshold


class MultilabelModel(torch.nn.Module):
    mode = "multilabel"

    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs):
        out = {"y_prob": kwargs["x"].float()}
        if "y" in kwargs:
            out["y_true"] = kwargs["y"].float()
        return out


class Data:
    def __init__(self, p, y):
        self.p, self.y = p, y


def fake_prepare(model, dataset, keys, **kwargs):
    out = model(x=torch.tensor(dataset.p), y=torch.tensor(dataset.y))
    return {k: out[k].numpy() for k in keys}


def draw(rng, n, k=8):
    base = np.linspace(-2.0, 1.0, k)
    logit = base + 1.5 * rng.normal(size=(n, k))
    y = (rng.uniform(size=(n, k)) < 1 / (1 + np.exp(-logit))).astype(np.float32)
    p = 1 / (1 + np.exp(-(logit + rng.normal(size=(n, k)))))
    return p.astype(np.float32), y


def losses(p, y, t, loss):
    positive = y > 0.5
    missed = positive & ~(p >= t)
    if loss == "miscoverage":
        return missed.any(axis=1).astype(float)
    count = positive.sum(axis=1)
    return np.where(count > 0, missed.sum(axis=1) / np.maximum(count, 1), 0.0)


def paper_threshold(p, y, alpha, loss):
    """Eq. 4 read literally: smallest lambda (largest t = 1 - lambda) meeting the bound."""
    n = len(p)
    candidates = sorted({1.0, *p[y > 0.5].astype(np.float64).tolist()}, reverse=True)
    for t in candidates:
        if (losses(p, y, t, loss).sum() + 1.0) / (n + 1) <= alpha + 1e-12:
            return t
    return -np.inf


class TestThreshold(unittest.TestCase):
    def test_matches_the_paper_formula(self):
        rng = np.random.default_rng(0)
        for n in (5, 20, 137):
            for alpha in (0.01, 0.05, 0.1, 0.3, 0.7):
                for loss in ("fnr", "miscoverage"):
                    with self.subTest(n=n, alpha=alpha, loss=loss):
                        p, y = draw(rng, n)
                        self.assertEqual(
                            _crc_threshold(p, y, alpha, loss), paper_threshold(p, y, alpha, loss)
                        )

    def test_ties_in_probability(self):
        rng = np.random.default_rng(1)
        for loss in ("fnr", "miscoverage"):
            p, y = draw(rng, 60)
            p = np.round(p, 1)
            for alpha in (0.05, 0.2, 0.5):
                self.assertEqual(_crc_threshold(p, y, alpha, loss), paper_threshold(p, y, alpha, loss))

    def test_a_loss_equal_to_the_budget_is_allowed(self):
        # n = 9, alpha = 0.2: budget alpha*(n+1) - 1 = 1; three misses of weight 1/3 equal it.
        p = np.array([[0.1, 0.2, 0.3]] + [[0.9, 0.9, 0.9]] * 8, dtype=np.float32)
        y = np.ones((9, 3), dtype=np.float32)
        self.assertAlmostEqual(_crc_threshold(p, y, 0.2, "fnr"), 0.9, places=6)

    def test_rounding_does_not_push_an_equal_loss_over_the_budget(self):
        # n = 5, alpha = 0.3: the budget computes to 0.7999999999999998, and four misses
        # of weight 1/5 compute to 0.8. In exact arithmetic they are equal, so allowed.
        p = np.array([[0.1, 0.2, 0.3, 0.4, 0.9]] + [[0.9] * 5] * 4, dtype=np.float32)
        y = np.ones((5, 5), dtype=np.float32)
        self.assertAlmostEqual(_crc_threshold(p, y, 0.3, "fnr"), 0.9, places=6)

    def test_too_small_a_level_keeps_every_label(self):
        p, y = draw(np.random.default_rng(2), 8)
        self.assertEqual(_crc_threshold(p, y, 0.1, "fnr"), -np.inf)  # needs n >= 1/alpha - 1
        self.assertTrue(np.isfinite(_crc_threshold(p, y, 0.2, "fnr")))

    def test_samples_without_true_labels_have_no_loss(self):
        p = np.array([[0.4, 0.6]] * 10, dtype=np.float32)
        y = np.zeros((10, 2), dtype=np.float32)
        for loss in ("fnr", "miscoverage"):
            self.assertEqual(_crc_threshold(p, y, 0.2, loss), 1.0)


class TestRiskControl(unittest.TestCase):
    def test_expected_loss_is_controlled_and_the_level_is_used(self):
        for loss, alpha in (("fnr", 0.1), ("fnr", 0.2), ("miscoverage", 0.2)):
            with self.subTest(loss=loss, alpha=alpha):
                risks = []
                for trial in range(300):
                    rng = np.random.default_rng(trial)
                    p, y = draw(rng, 99 + 500)
                    t = _crc_threshold(p[:99], y[:99], alpha, loss)
                    risks.append(losses(p[99:], y[99:], t, loss).mean())
                mean, se = np.mean(risks), np.std(risks, ddof=1) / np.sqrt(len(risks))
                self.assertLessEqual(mean, alpha + 3 * se)
                self.assertGreater(mean, alpha - 0.025)  # tight up to O(1/n)


class TestPredictor(unittest.TestCase):
    def calibrated(self, alpha=0.2, loss="fnr", n=200):
        p, y = draw(np.random.default_rng(3), n)
        predictor = ConformalRiskControl(MultilabelModel(), alpha=alpha, loss=loss)
        with mock.patch("pyhealth.calib.predictionset.crc.prepare_numpy_dataset", fake_prepare):
            predictor.calibrate(Data(p, y))
        return predictor, p, y

    def test_sets_hold_labels_at_or_above_the_threshold(self):
        predictor, p, y = self.calibrated()
        out = predictor(x=torch.tensor(p))
        np.testing.assert_array_equal(out["y_predset"].numpy(), p.astype(np.float64) >= float(predictor.t))
        self.assertEqual(float(predictor.t), paper_threshold(p, y, 0.2, "fnr"))
        self.assertLessEqual(losses(p, y, float(predictor.t), "fnr").mean(), 0.2)

    def test_miscoverage_sets_are_at_least_as_large(self):
        fnr, p, _ = self.calibrated(loss="fnr")
        every, _, _ = self.calibrated(loss="miscoverage")
        self.assertLessEqual(float(every.t), float(fnr.t))

    def test_forward_before_calibration_fails(self):
        with self.assertRaises(RuntimeError):
            ConformalRiskControl(MultilabelModel(), alpha=0.1)(x=torch.zeros(1, 2))

    def test_empty_calibration_set_is_refused(self):
        predictor = ConformalRiskControl(MultilabelModel(), alpha=0.1)
        empty = Data(np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))
        with mock.patch("pyhealth.calib.predictionset.crc.prepare_numpy_dataset", fake_prepare):
            with self.assertRaisesRegex(ValueError, "empty"):
                predictor.calibrate(empty)

    def test_arguments(self):
        class Multiclass(MultilabelModel):
            mode = "multiclass"

        with self.assertRaises(NotImplementedError):
            ConformalRiskControl(Multiclass(), alpha=0.1)
        for alpha in (0.0, 1.0, -0.1):
            with self.assertRaises(ValueError):
                ConformalRiskControl(MultilabelModel(), alpha=alpha)
        for alpha in ([0.1], True, "0.1"):
            with self.assertRaises(TypeError):
                ConformalRiskControl(MultilabelModel(), alpha=alpha)
        with self.assertRaises(ValueError):
            ConformalRiskControl(MultilabelModel(), alpha=0.1, loss="fdr")


if __name__ == "__main__":
    unittest.main()
