"""Randomly localized conformal prediction."""

import unittest

import numpy as np

from pyhealth.calib.predictionset.rlcp import rlcp_threshold, rlcp_thresholds
from pyhealth.datasets import create_sample_dataset
from pyhealth.models import MLP


def _multiclass_model():
    samples = [{"patient_id": f"p{i}", "x": [float(i)], "label": i % 3} for i in range(30)]
    return MLP(create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}))


class TestRLCP(unittest.TestCase):
    def test_equal_weights_give_the_split_conformal_threshold(self):
        scores = np.array([0.1, 0.2, 0.3, 0.4])
        got = rlcp_threshold(scores, np.zeros((4, 2)), np.zeros(2), 0.5, 1e6, np.random.default_rng(0))       # a huge bandwidth: no localization
        self.assertEqual(got, 0.3)                                                    # the ceil(0.5 * 5) = 3rd smallest

    def test_a_far_test_point_has_all_its_weight_on_itself_and_the_set_is_everything(self):
        got = rlcp_threshold(np.array([0.1, 0.2, 0.3]), np.full((3, 2), 100.0), np.zeros(2), 0.1, 0.1, np.random.default_rng(0))
        self.assertEqual(got, np.inf)

    def test_marginal_coverage_and_better_local_coverage_than_split_conformal(self):
        rng = np.random.default_rng(1)
        n, alpha, reps = 300, 0.1, 500
        covered, covered_split, tail, tail_split, tail_count = 0, 0, 0, 0, 0
        for _ in range(reps):
            x = rng.normal(size=n)
            scores = (1 + np.abs(x)) * np.abs(rng.normal(size=n))           # the score scale grows with |x|
            x_test = rng.normal()
            s_test = (1 + abs(x_test)) * abs(rng.normal())
            q = rlcp_threshold(scores, x[:, None], np.array([x_test]), alpha, 0.3, rng)
            q_split = np.sort(scores)[int(np.ceil((n + 1) * (1 - alpha))) - 1]
            covered += s_test <= q
            covered_split += s_test <= q_split
            if abs(x_test) > 1.5:
                tail_count += 1; tail += s_test <= q; tail_split += s_test <= q_split
        self.assertGreater(covered / reps, 1 - alpha - 0.04)                           # Theorem 1
        self.assertGreater(tail / tail_count, tail_split / tail_count)                 # localization helps where the scores are larger


def _reference_quantile(scores, weights, test_weight, level):
    """Smallest score whose weight share reaches ``level``, the test point's weight counting at infinity."""
    total = weights.sum() + test_weight
    cumulative = 0.0
    for score, weight in sorted(zip(scores, weights)):
        cumulative += weight
        if cumulative >= level * total:
            return score
    return np.inf


class TestRLCPVectorised(unittest.TestCase):
    def test_batch_thresholds_match_the_weighted_quantile_loop_with_the_same_prototypes(self):
        rng = np.random.default_rng(5)
        n, d, batch, alpha, h = 80, 4, 12, 0.2, 1.3
        scores = rng.uniform(size=n); embeddings = rng.normal(size=(n, d)); tests = rng.normal(size=(batch, d)); noise = rng.normal(size=(batch, d))
        got = rlcp_thresholds(scores, embeddings, tests, alpha, h, noise)
        for i in range(batch):
            prototype = tests[i] + h * noise[i]
            all_points = np.vstack([embeddings, tests[i][None]])
            w = np.exp(-np.sum((all_points - prototype) ** 2, axis=1) / (2 * h * h))
            want = _reference_quantile(scores, w[:-1], float(w[-1]), 1 - alpha)
            self.assertEqual(got[i], want)

    def test_a_large_batch_gives_one_threshold_per_row(self):
        rng = np.random.default_rng(6)
        scores = rng.uniform(size=3000); embeddings = rng.normal(size=(3000, 64)); tests = rng.normal(size=(256, 64))
        thresholds = rlcp_thresholds(scores, embeddings, tests, 0.1, 8.0, rng.normal(size=(256, 64)))
        self.assertEqual(thresholds.shape, (256,))


class TestRLCPDebug(unittest.TestCase):
    def test_debug_calibrates_on_the_rows_it_reads(self):
        from pyhealth.calib.predictionset.rlcp import RLCP
        from pyhealth.calib.utils import extract_embeddings
        from pyhealth.datasets import create_sample_dataset
        from pyhealth.models import MLP

        rng = np.random.default_rng(0)
        samples = [{"patient_id": str(i), "x": rng.normal(size=4).tolist(), "label": int(rng.integers(3))} for i in range(400)]
        data = create_sample_dataset(samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True)
        model = MLP(data)
        predictor = RLCP(model, alpha=0.2, debug=True, random_state=0)
        predictor.calibrate(data)
        rows = list(range(32)) + list(range(320, 352))  # batches 0 and 10
        self.assertEqual(len(predictor.cal_scores_), len(rows))
        np.testing.assert_allclose(predictor.cal_embeddings_, extract_embeddings(model, data)[rows], rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
