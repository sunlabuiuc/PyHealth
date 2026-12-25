"""PAC (training-conditional) split conformal."""

import unittest

import numpy as np
import torch
from scipy.stats import beta

from pyhealth.calib.predictionset import PACConformal
from pyhealth.calib.predictionset.pac_conformal import pac_rank
from pyhealth.calib.predictionset.scores import (
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


class TestPacRank(unittest.TestCase):
    def test_rank_matches_the_beta_rule_by_hand(self):
        n, alpha, delta = 200, 0.1, 0.1
        k = pac_rank(n, alpha, delta)
        self.assertLessEqual(beta.cdf(1 - alpha, k, n + 1 - k), delta)
        self.assertGreater(beta.cdf(1 - alpha, k - 1, n + 2 - k), delta)        # k - 1 does not qualify
        self.assertGreater(k, int(np.ceil((n + 1) * (1 - alpha))))             # more conservative than split conformal

    def test_too_few_scores_give_no_rank(self):
        self.assertIsNone(pac_rank(5, 0.05, 0.05))
        self.assertIsNone(pac_rank(0, 0.1, 0.1))

    def test_smaller_delta_needs_a_higher_rank_and_rank_grows_towards_the_quantile(self):
        self.assertLess(pac_rank(500, 0.1, 0.2), pac_rank(500, 0.1, 0.01))
        for n in (1000, 10000):
            self.assertLess(abs(pac_rank(n, 0.1, 0.1) / n - 0.9), 0.05)

    def test_coverage_given_the_calibration_set_meets_the_guarantee(self):
        rng = np.random.default_rng(0)
        n, alpha, delta, reps = 150, 0.1, 0.1, 4000
        k = pac_rank(n, alpha, delta)
        hits = 0
        for _ in range(reps):
            scores = np.sort(rng.uniform(size=n))
            coverage = scores[k - 1]               # for Uniform(0, 1) scores the coverage of a threshold is the threshold itself
            hits += coverage >= 1 - alpha
        self.assertGreaterEqual(hits / reps, 1 - delta - 0.02)
        k_split = int(np.ceil((n + 1) * (1 - alpha)))
        split_hits = np.mean([np.sort(rng.uniform(size=n))[k_split - 1] >= 1 - alpha for _ in range(reps)])
        self.assertLess(split_hits, 1 - delta)       # split conformal does not give the training-conditional guarantee at this delta


class TestPacConformalClass(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        samples = [{"patient_id": f"p{i}", "x": rng.normal(size=3).tolist(), "label": i % 3} for i in range(90)]
        dataset = create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True)
        self.calibration, self.test = dataset.subset(range(60)), dataset.subset(range(60, 90))
        torch.manual_seed(0)
        self.model = MLP(dataset).eval()

    def _probabilities(self, dataset):
        batch = next(iter(get_dataloader(dataset, len(dataset), shuffle=False)))
        with torch.no_grad():
            out = self.model(**batch)
        return batch, out["y_prob"].numpy(), out["y_true"].numpy()

    def test_calibrate_takes_the_pac_rank_of_the_scores_and_builds_the_sets(self):
        predictor = PACConformal(self.model, alpha=0.2, delta=0.1)
        predictor.calibrate(self.calibration)
        _, y_prob, y_true = self._probabilities(self.calibration)
        scores = np.sort(true_class_nc_scores(y_prob, y_true, score_type="threshold"))
        rank = pac_rank(len(scores), 0.2, 0.1)
        self.assertAlmostEqual(float(predictor.t), float(scores[rank - 1]), places=6)
        batch, y_prob, _ = self._probabilities(self.test)
        with torch.no_grad():
            sets = predictor(**batch)["y_predset"]
        self.assertEqual(tuple(sets.shape), (30, 3))
        expected = all_class_nc_scores(y_prob, score_type="threshold") <= float(predictor.t)
        np.testing.assert_array_equal(sets.numpy(), expected)

    def test_too_few_calibration_scores_give_every_class(self):
        predictor = PACConformal(self.model, alpha=0.05, delta=0.05)
        predictor.calibrate(self.calibration.subset(range(10)))
        self.assertTrue(np.isinf(float(predictor.t)))
        batch, _, _ = self._probabilities(self.test)
        with torch.no_grad():
            self.assertTrue(bool(predictor(**batch)["y_predset"].all()))

    def test_alpha_and_delta_are_checked(self):
        with self.assertRaises(TypeError):
            PACConformal(object(), alpha=np.array([0.1, 0.2]))
        with self.assertRaises(ValueError):
            PACConformal(object(), alpha=0.1, delta=1.5)
        for alpha in (-0.1, 0.0, 1.0, 1.5):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                PACConformal(object(), alpha=alpha)


if __name__ == "__main__":
    unittest.main()
