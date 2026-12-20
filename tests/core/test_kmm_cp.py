"""KMM-CP: kernel mean matching weights and one shared weighted quantile."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import KMMCP
from pyhealth.calib.predictionset.covariate.kmm_cp import (
    PAPER_MULTIPLIERS,
    kmm_cp_weights,
    select_bandwidth,
    weighted_quantile,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def make_data(n=240, seed=0):
    rng = np.random.default_rng(seed)
    samples = [
        {"patient_id": f"p{i}", "x": (rng.normal(size=4) + (i % 3)).tolist(), "label": i % 3}
        for i in range(n)
    ]
    dataset = create_sample_dataset(
        samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True
    )
    return dataset, dataset.subset(range(0, 120)), dataset.subset(range(120, n))


class TestPieces(unittest.TestCase):
    def test_weighted_quantile_by_hand(self):
        scores = np.array([4.0, 1.0, 3.0, 2.0])
        self.assertEqual(weighted_quantile(scores, np.ones(4), 0.5), 2.0)
        self.assertEqual(weighted_quantile(scores, np.ones(4), 0.51), 3.0)
        self.assertEqual(weighted_quantile(scores, np.array([1.0, 1.0, 1.0, 5.0]), 0.5), 2.0)
        self.assertEqual(weighted_quantile(np.array([]), np.array([]), 0.9), np.inf)
        self.assertEqual(weighted_quantile(scores, np.zeros(4), 0.9), np.inf)

    def test_equal_weights_give_the_plain_split_conformal_rank_without_a_plus_one(self):
        scores = np.arange(1.0, 11.0)
        self.assertEqual(weighted_quantile(scores, np.ones(10), 0.9), 9.0)

    def test_the_bandwidth_is_a_paper_multiple_of_the_median_distance(self):
        rng = np.random.default_rng(0)
        cal, test = rng.normal(size=(80, 3)), rng.normal(1.0, 1.0, size=(80, 3))
        bandwidth = select_bandwidth(cal, test, permutations=20, max_points=1000, random_state=0)
        squared = ((cal[:, None, :] - test[None]) ** 2).sum(-1)
        median = float(np.sqrt(np.median(squared)))
        ratios = [bandwidth / median / m for m in PAPER_MULTIPLIERS]
        self.assertTrue(any(abs(r - 1) < 1e-9 for r in ratios), ratios)
        self.assertEqual(
            bandwidth, select_bandwidth(cal, test, permutations=20, max_points=1000, random_state=0)
        )

    def test_identical_embeddings_cannot_set_a_bandwidth(self):
        with self.assertRaises(ValueError):
            select_bandwidth(np.zeros((5, 2)), np.zeros((5, 2)))

    def test_weights_respect_the_bound_and_favour_the_test_region(self):
        rng = np.random.default_rng(1)
        cal, test = rng.normal(size=(120, 2)), rng.normal(1.0, 1.0, size=(120, 2))
        weights, bandwidth = kmm_cp_weights(cal, test, permutations=10, random_state=0)
        self.assertEqual(weights.shape, (120,))
        self.assertLessEqual(float(weights.max()), 30.0 + 1e-9)
        self.assertGreaterEqual(float(weights.min()), 0.0)
        self.assertGreater(float(weights[cal[:, 0] > 0].mean()), 1.5 * float(weights[cal[:, 0] < 0].mean()))
        tight, _ = kmm_cp_weights(cal, test, weight_bound=1.5, permutations=10, random_state=0)
        self.assertLessEqual(float(tight.max()), 1.5 + 1e-9)


class TestKMMCP(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset, self.cal, self.test = make_data()
        self.model = MLP(self.dataset).eval()
        rng = np.random.default_rng(0)
        self.cal_emb, self.test_emb = rng.normal(size=(120, 3)), rng.normal(0.5, 1.0, size=(120, 3))
        data = {}
        for batch in get_dataloader(self.cal, 120, shuffle=False):
            data["p"] = self.model(**batch)["y_prob"].detach().numpy()
            data["y"] = batch["label"].numpy()
        self.scores = 1.0 - data["p"][np.arange(120), data["y"]]
        self.labels = data["y"]

    def test_the_threshold_is_the_weighted_quantile_of_one_minus_the_true_probability(self):
        weights = np.random.default_rng(1).random(120) + 0.1
        predictor = KMMCP(self.model, alpha=0.2)
        predictor.calibrate(self.cal, cal_weights=weights)
        self.assertEqual(predictor.threshold_, weighted_quantile(self.scores, weights, 0.8))
        batch = next(iter(get_dataloader(self.test, 30, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(**batch)
            y_prob = self.model(**batch)["y_prob"].numpy()
        np.testing.assert_array_equal(out["y_predset"].numpy(), (1.0 - y_prob) <= predictor.threshold_)

    def test_mondrian_calibrates_within_each_class_and_uses_the_predicted_class(self):
        weights = np.random.default_rng(2).random(120) + 0.1
        predictor = KMMCP(self.model, alpha=0.2, mondrian=True)
        predictor.calibrate(self.cal, cal_weights=weights)
        for c in range(3):
            mask = self.labels == c
            self.assertEqual(
                predictor.threshold_[c], weighted_quantile(self.scores[mask], weights[mask], 0.8)
            )
        batch = next(iter(get_dataloader(self.test, 30, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(**batch)
            y_prob = self.model(**batch)["y_prob"].numpy()
        expected = (1.0 - y_prob) <= predictor.threshold_[y_prob.argmax(1)][:, None]
        np.testing.assert_array_equal(out["y_predset"].numpy(), expected)

    def test_calibrating_from_embeddings_runs_kmm_with_the_papers_settings(self):
        predictor = KMMCP(self.model, alpha=0.2, permutations=10, random_state=0)
        predictor.calibrate(self.cal, cal_embeddings=self.cal_emb, test_embeddings=self.test_emb)
        expected, bandwidth = kmm_cp_weights(
            self.cal_emb, self.test_emb, permutations=10, random_state=0
        )
        np.testing.assert_allclose(predictor.weights_, expected)
        self.assertEqual(predictor.bandwidth_, bandwidth)
        self.assertLessEqual(float(predictor.weights_.max()), 30.0 + 1e-9)

    def test_inputs_and_order_of_calls_are_checked(self):
        for bad in (0.0, 1.0, True):
            with self.assertRaises(ValueError):
                KMMCP(self.model, alpha=bad)
        with self.assertRaises(ValueError):
            KMMCP(self.model, weight_bound=0.0)
        with self.assertRaises(ValueError):
            KMMCP(self.model).calibrate(self.cal, cal_embeddings=self.cal_emb)
        with self.assertRaises(ValueError):
            KMMCP(self.model).calibrate(self.cal, cal_weights=np.ones(5))
        batch = next(iter(get_dataloader(self.test, 4)))
        with self.assertRaises(RuntimeError):
            KMMCP(self.model).eval()(**batch)


if __name__ == "__main__":
    unittest.main()
