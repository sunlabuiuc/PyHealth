"""Cause-set conformal prediction: the helpers against references, the paper's coverage behaviour in simulation, and the predictor end to end."""
import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import CauseSetConformal
from pyhealth.calib.predictionset.competing_risks import (
    censoring_survival,
    horizon_labels,
    weighted_score_quantile,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MultinomialHazardCR


def _simulate(n, rng, a=1.5, c=0.5, rate_c=0.5, tstar=1.0):
    """Cause 1 hazard a * exp(0.8 x), cause 2 hazard c, exponential censoring independent of everything (the paper's design)."""
    x = rng.normal(size=n)
    l1 = a * np.exp(0.8 * x); lam = l1 + c
    T = rng.exponential(1 / lam); cause = np.where(rng.uniform(size=n) < l1 / lam, 1, 2); C = rng.exponential(1 / rate_c, size=n)
    p0 = np.exp(-lam * tstar)
    return x, T, cause, C, np.stack([p0, l1 / lam * (1 - p0), c / lam * (1 - p0)], axis=1)


class TestHelpers(unittest.TestCase):
    def test_censoring_survival_matches_a_product_over_earlier_censoring_times(self):
        rng = np.random.default_rng(0)
        duration = np.round(rng.exponential(2.0, size=300), 1) + 0.1                  # rounding makes ties, with events and censorings at the same time
        censored = rng.uniform(size=300) < 0.4
        for u in (0.05, 0.1, 0.5, 1.3, 2.0, 7.0, 50.0):
            expected = 1.0
            for t in np.unique(duration[censored]):
                if t < u:
                    expected *= 1.0 - ((duration == t) & censored).sum() / (duration >= t).sum()
            self.assertAlmostEqual(float(censoring_survival(duration, censored, [u])[0]), expected, places=12)

    def test_without_censoring_the_curve_is_one(self):
        np.testing.assert_array_equal(censoring_survival([1.0, 2.0, 3.0], [False] * 3, [0.0, 5.0]), [1.0, 1.0])

    def test_horizon_labels_cover_every_case(self):
        y, ok, m = horizon_labels([1.0, 5.0, 2.0, 9.0, 4.0, 4.0], [2, 1, 0, 0, 1, 0], horizon=4.0)
        self.assertEqual(y.tolist(), [2, 0, 0, 0, 1, 0])                                # an event at the horizon counts; censored exactly at it is event-free
        self.assertEqual(ok.tolist(), [True, True, False, True, True, True])
        self.assertEqual(m.tolist(), [1.0, 4.0, 2.0, 4.0, 4.0, 4.0])

    def test_quantile_validation_and_ties(self):
        with self.assertRaises(ValueError):
            weighted_score_quantile([], [], 1.0, 0.1)
        with self.assertRaises(ValueError):
            weighted_score_quantile([0.1], [-1.0], 1.0, 0.1)
        self.assertEqual(weighted_score_quantile([0.5, 0.5, 0.5], [1, 1, 1], 1.0, 0.25), 0.5)    # equal scores: the first one that reaches the mass
        self.assertEqual(weighted_score_quantile([0.2, 0.9], [1, 1], 0.0, 0.5), 0.2)              # no atom: half of the mass sits at the lower score

    def test_unit_weights_and_atom_give_the_split_conformal_rank(self):
        rng = np.random.default_rng(1); scores = rng.uniform(size=99)
        # n = 99 and alpha = 0.1: rank ceil(0.9 * 100) = 90
        self.assertEqual(weighted_score_quantile(scores, np.ones(99), 1.0, 0.1), np.sort(scores)[89])


class TestCoverageBehaviour(unittest.TestCase):
    """The paper's mechanism at its true scores: complete-case calibration is biased by censoring, the weighted procedure is not."""

    def _coverages(self, reps=20, **design):
        rng = np.random.default_rng(7); tstar, alpha = 1.0, 0.1
        weighted, plain = [], []
        for _ in range(reps):
            _, Ttr, _, Ctr, _ = _simulate(3000, rng, **design)
            _, T, cause, C, pi = _simulate(1500, rng, **design)
            duration, event = np.minimum(T, C), np.where(T <= C, cause, 0)
            labels, complete, m = horizon_labels(duration, event, tstar)
            curve = lambda u: np.maximum(censoring_survival(np.minimum(Ttr, Ctr), Ttr > Ctr, u), 0.05)
            scores = (1.0 - pi[np.arange(len(labels)), labels])[complete]
            q_weighted = weighted_score_quantile(scores, 1.0 / curve(m[complete]), float(1.0 / curve(np.array([tstar]))[0]), alpha)
            q_plain = weighted_score_quantile(scores, np.ones(complete.sum()), 1.0, alpha)
            _, Tt, ct, _, pit = _simulate(30000, rng, **design)
            truth = np.where(Tt <= tstar, ct, 0); fresh = 1.0 - pit[np.arange(len(truth)), truth]
            weighted.append((fresh <= q_weighted).mean()); plain.append((fresh <= q_plain).mean())
        return np.mean(weighted), np.mean(plain)

    def test_a_small_event_free_share_makes_complete_case_calibration_undercover(self):
        weighted, plain = self._coverages(a=1.5, c=0.5, rate_c=0.5)                          # event-free share about 0.16
        self.assertGreater(weighted, 0.893); self.assertLess(weighted, 0.907)
        self.assertLess(plain, 0.8955)

    def test_a_large_event_free_share_makes_it_overcover(self):
        weighted, plain = self._coverages(a=0.2, c=0.1, rate_c=0.7)                          # event-free share about 0.7
        self.assertGreater(weighted, 0.893); self.assertLess(weighted, 0.907)
        self.assertGreater(plain, 0.915)


class TestPredictor(unittest.TestCase):
    def _dataset(self, n, rng, **design):
        x, T, cause, C, _ = _simulate(n, rng, **design)
        duration, event = np.minimum(T, C), np.where(T <= C, cause, 0)
        samples = [{"patient_id": f"p{i}", "features": [float(x[i])], "duration": [float(max(duration[i], 1e-3))], "event": [float(event[i])]} for i in range(n)]
        return create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}, in_memory=True)

    def _model(self, train):
        torch.manual_seed(0)
        model = MultinomialHazardCR(train, num_causes=2, horizon=1.0, hidden_dims=(), num_intervals=10)
        rows = [train[i] for i in range(len(train))]
        batch = {"features": torch.stack([torch.as_tensor(r["features"], dtype=torch.float32) for r in rows]),
                 "duration": torch.stack([torch.as_tensor(r["duration"], dtype=torch.float32).reshape(-1)[0] for r in rows]),
                 "event": torch.stack([torch.as_tensor(r["event"], dtype=torch.float32).reshape(-1)[0] for r in rows])}
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        for _ in range(250):
            optimizer.zero_grad(); model(**batch)["loss"].backward(); optimizer.step()
        return model.eval()


    def test_weighted_sets_cover_the_true_outcome_on_uncensored_test_subjects(self):
        rng = np.random.default_rng(7)
        train, cal = self._dataset(1500, rng), self._dataset(1500, rng)
        model = self._model(train)
        predictor = CauseSetConformal(model, alpha=0.2)
        predictor.calibrate(cal, train)
        x, T, cause, _, _ = _simulate(4000, rng)                      # the simulation knows every test outcome
        truth = np.where(T <= 1.0, cause, 0)
        out = predictor(features=torch.tensor(x, dtype=torch.float32).reshape(-1, 1), duration=torch.ones(len(x)), event=torch.zeros(len(x)))
        sets = out["y_set"].numpy()
        np.testing.assert_array_equal(sets, (1.0 - out["y_prob"].numpy()) <= predictor.q_hat)
        self.assertGreaterEqual(sets[np.arange(len(x)), truth].mean(), 0.8 - 0.04)
        self.assertLess(sets.sum(axis=1).mean(), 3.0)                  # not the trivial full set

    def test_unweighted_needs_no_training_data_and_weighted_does(self):
        rng = np.random.default_rng(4)
        train, cal = self._dataset(500, rng), self._dataset(500, rng)
        model = self._model(train)
        with self.assertRaises(ValueError):
            CauseSetConformal(model, alpha=0.1).calibrate(cal)
        plain = CauseSetConformal(model, alpha=0.1, weighted=False); plain.calibrate(cal)
        self.assertIsNotNone(plain.q_hat)

    def test_constructor_checks(self):
        rng = np.random.default_rng(5); train = self._dataset(200, rng); model = self._model(train)
        for kwargs in ({"alpha": 0.0}, {"alpha": 1.0}, {"alpha": True}, {"g_min": 0.0}, {"g_min": 1.5}):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                CauseSetConformal(model, **kwargs)
        plain_model = torch.nn.Linear(1, 1); plain_model.mode = "multiclass"
        with self.assertRaises(ValueError):
            CauseSetConformal(plain_model, alpha=0.1)

    def test_no_label_complete_subject_gives_the_full_set(self):
        rng = np.random.default_rng(6); train = self._dataset(300, rng); model = self._model(train)
        samples = [{"patient_id": f"p{i}", "features": [0.0], "duration": [0.2], "event": [0.0]} for i in range(30)]       # everyone censored before the horizon
        cal = create_sample_dataset(samples, {"features": "tensor"}, {"duration": "tensor", "event": "tensor"}, in_memory=True)
        predictor = CauseSetConformal(model, alpha=0.1); predictor.calibrate(cal, train)
        self.assertEqual(predictor.q_hat, float("inf")); self.assertEqual(predictor.num_complete, 0)
        out = predictor(features=torch.zeros(3, 1), duration=torch.ones(3), event=torch.zeros(3))
        self.assertTrue(bool(out["y_set"].all()))


if __name__ == "__main__":
    unittest.main()
