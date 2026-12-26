"""Learn then Test (Angelopoulos et al.) for multilabel sets."""

import unittest
import warnings
from unittest import mock

import numpy as np
import torch
from scipy.stats import binom

from pyhealth.calib.predictionset import LearnThenTest
from pyhealth.calib.predictionset.ltt import _hb_p_value, _ltt_threshold, _mean_loss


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


GRID = np.linspace(0, 1, 101)


class TestPValue(unittest.TestCase):
    def test_matches_proposition_one(self):
        for n in (30, 200, 1000):
            for alpha in (0.05, 0.2):
                for risk in (0.0, 0.03, alpha, 0.4):
                    a = min(risk, alpha)
                    h1 = (a * np.log(a / alpha) if a > 0 else 0.0) + (1 - a) * np.log((1 - a) / (1 - alpha))
                    expected = min(np.exp(-n * h1), np.e * binom.cdf(np.ceil(n * risk - 1e-9), n, alpha), 1.0)
                    self.assertAlmostEqual(_hb_p_value(risk, n, alpha), expected, places=12)

    def test_integer_totals_are_not_rounded_up(self):
        # 3 * 0.1 = 0.30000000000000004: three misses in 30 are three, not four.
        mean = (0.1 + 0.1 + 0.1) / 30 * 10
        self.assertEqual(_hb_p_value(mean, 30, 0.3), _hb_p_value(3.0 / 30, 30, 0.3))

    def test_risk_at_or_above_alpha_is_never_rejected(self):
        self.assertGreater(_hb_p_value(0.2, 500, 0.2), 0.9)
        self.assertEqual(_hb_p_value(0.6, 500, 0.2), 1.0)


class TestLosses(unittest.TestCase):
    def test_fnr_and_fdr(self):
        p = np.array([[0.9, 0.2], [0.1, 0.1]])
        positive = np.array([[True, True], [False, False]])
        self.assertAlmostEqual(_mean_loss(p, positive, 0.5, "fnr"), 0.25)
        self.assertAlmostEqual(_mean_loss(p, positive, 0.5, "fdr"), 0.0)
        self.assertAlmostEqual(_mean_loss(p, positive, 0.0, "fdr"), 0.5)


class TestSelection(unittest.TestCase):
    def test_fixed_sequence_stops_at_the_first_failure(self):
        p, y = draw(np.random.default_rng(0), 400)
        for risk, alpha in (("fnr", 0.2), ("fdr", 0.5)):
            got = _ltt_threshold(p, y, alpha, 0.1, risk, "fixed_sequence", GRID)
            order = np.sort(GRID) if risk == "fnr" else np.sort(GRID)[::-1]
            expected = None
            for t in order:
                if _hb_p_value(_mean_loss(p.astype(np.float64), y > 0.5, t, risk), 400, alpha) > 0.1:
                    break
                expected = float(t)
            self.assertEqual(got, expected, risk)
            self.assertIsNotNone(got)

    def test_a_threshold_that_passes_again_after_a_failure_is_not_certified(self):
        # Walking down from the top: only the true label (FDR 0), then a false one
        # joins (FDR 1/2), then two more true labels bring it back to 1/4.
        p = np.tile(np.array([0.9, 0.6, 0.3, 0.3], dtype=np.float32), (5000, 1))
        y = np.tile(np.array([1, 0, 1, 1], dtype=np.float32), (5000, 1))
        got = _ltt_threshold(p, y, 0.3, 0.1, "fdr", "fixed_sequence", GRID)
        self.assertAlmostEqual(got, 0.61)
        # Bonferroni tests every threshold on its own, so it may use the later one.
        self.assertEqual(_ltt_threshold(p, y, 0.3, 0.1, "fdr", "bonferroni", GRID), 0.0)

    def test_bonferroni_is_more_conservative(self):
        p, y = draw(np.random.default_rng(1), 400)
        fst = _ltt_threshold(p, y, 0.2, 0.1, "fnr", "fixed_sequence", GRID)
        bonf = _ltt_threshold(p, y, 0.2, 0.1, "fnr", "bonferroni", GRID)
        self.assertLessEqual(bonf, fst)
        n = len(p)
        accepted = [t for t in GRID if _hb_p_value(_mean_loss(p.astype(np.float64), y > 0.5, t, "fnr"), n, 0.2) <= 0.1 / len(GRID)]
        self.assertEqual(bonf, max(accepted))

    def test_too_little_data_certifies_nothing(self):
        p, y = draw(np.random.default_rng(2), 8)
        self.assertIsNone(_ltt_threshold(p, y, 0.1, 0.1, "fnr", "fixed_sequence", GRID))


class TestGuarantee(unittest.TestCase):
    def test_risk_exceeds_alpha_rarely(self):
        test_p, test_y = draw(np.random.default_rng(99), 40000)
        positive = test_y > 0.5
        for risk, alpha in (("fnr", 0.2), ("fdr", 0.45)):
            with self.subTest(risk=risk):
                violations, risks = 0, []
                trials = 200
                for trial in range(trials):
                    p, y = draw(np.random.default_rng(trial), 300)
                    t = _ltt_threshold(p, y, alpha, 0.1, risk, "fixed_sequence", GRID)
                    value = 0.0 if t is None else _mean_loss(test_p.astype(np.float64), positive, t, risk)
                    risks.append(value)
                    violations += value > alpha
                self.assertLessEqual(violations / trials, 0.1 + 0.04)
                self.assertGreater(np.mean(risks), alpha - 0.12)  # not trivially safe


class TestPredictor(unittest.TestCase):
    def calibrated(self, n=400, **kwargs):
        p, y = draw(np.random.default_rng(3), n)
        arguments = {"alpha": 0.2, "delta": 0.1, "n_thresholds": 101, **kwargs}
        predictor = LearnThenTest(MultilabelModel(), **arguments)
        with mock.patch("pyhealth.calib.predictionset.ltt.prepare_numpy_dataset", fake_prepare):
            predictor.calibrate(Data(p, y))
        return predictor, p, y

    def test_sets_use_the_certified_threshold(self):
        predictor, p, y = self.calibrated()
        self.assertTrue(predictor.certified)
        self.assertEqual(float(predictor.t), _ltt_threshold(p, y, 0.2, 0.1, "fnr", "fixed_sequence", GRID))
        out = predictor(x=torch.tensor(p))
        np.testing.assert_array_equal(out["y_predset"].numpy(), p.astype(np.float64) >= float(predictor.t))

    def test_fallback_is_the_safe_set_and_warns(self):
        for risk, size in (("fnr", 8), ("fdr", 0)):
            with self.subTest(risk=risk), warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                predictor, p, _ = self.calibrated(n=5, alpha=0.05, risk=risk)
                self.assertFalse(predictor.certified)
                self.assertTrue(any("no threshold could be certified" in str(w.message) for w in caught))
                sets = predictor(x=torch.tensor(p))["y_predset"]
                self.assertEqual(sets.sum(dim=1).tolist(), [size] * 5)

    def test_arguments(self):
        class Multiclass(MultilabelModel):
            mode = "multiclass"

        with self.assertRaises(NotImplementedError):
            LearnThenTest(Multiclass(), alpha=0.1)
        for bad in ({"alpha": 0.0}, {"delta": 1.0}, {"risk": "ece"}, {"procedure": "none"}, {"n_thresholds": 1}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                LearnThenTest(MultilabelModel(), **{"alpha": 0.1, **bad})
        with self.assertRaises(TypeError):
            LearnThenTest(MultilabelModel(), alpha=0.1, delta="x")
        with self.assertRaises(RuntimeError):
            LearnThenTest(MultilabelModel(), alpha=0.1)(x=torch.zeros(1, 2))

    def test_empty_calibration_set_is_refused(self):
        predictor = LearnThenTest(MultilabelModel(), alpha=0.1)
        empty = Data(np.zeros((0, 2), dtype=np.float32), np.zeros((0, 2), dtype=np.float32))
        with mock.patch("pyhealth.calib.predictionset.ltt.prepare_numpy_dataset", fake_prepare):
            with self.assertRaisesRegex(ValueError, "empty"):
                predictor.calibrate(empty)


if __name__ == "__main__":
    unittest.main()
