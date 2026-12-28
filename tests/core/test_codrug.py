"""CoDrug: kernel density ratio weights with cross-validated bandwidths."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset import CoDrug
from pyhealth.calib.predictionset.covariate.codrug import (
    PAPER_GRID,
    _pointwise_thresholds,
    log_density,
    select_bandwidth,
)
from pyhealth.calib.utils import extract_embeddings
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


def reference_quantile(scores, alpha, weights, test_weight):
    """Tibshirani et al.'s rule by brute force: the largest score with at most ``alpha`` of the mass below it,
    counting the test point's weight as lying below every score."""
    allowed = alpha * (weights.sum() + test_weight)
    if test_weight > allowed:
        return -np.inf
    return max(t for t in scores if test_weight + weights[scores < t].sum() <= allowed)


class TestPieces(unittest.TestCase):
    def test_log_density_is_the_gaussian_kernel_average(self):
        rng = np.random.default_rng(0)
        reference, query = rng.normal(size=(30, 2)), rng.normal(size=(5, 2))
        h = 0.7
        squared = ((query[:, None, :] - reference[None]) ** 2).sum(-1)
        expected = np.log(np.exp(-squared / (2 * h * h)).mean(1)) - 2 * np.log(h) - np.log(2 * np.pi)
        np.testing.assert_allclose(log_density(query, reference, h), expected, rtol=1e-8)

    def test_the_default_grid_is_the_papers_25_values(self):
        self.assertEqual(len(PAPER_GRID), 25)
        self.assertAlmostEqual(PAPER_GRID[0], 10**-1.3)
        self.assertAlmostEqual(PAPER_GRID[-1], 10.0)

    def test_cross_validation_picks_a_bandwidth_near_the_samples_scale(self):
        rng = np.random.default_rng(1)
        narrow = select_bandwidth(rng.normal(0, 0.1, (500, 1)), random_state=0)
        wide = select_bandwidth(rng.normal(0, 3.0, (500, 1)), random_state=0)
        self.assertLess(narrow, wide)
        self.assertIn(narrow, PAPER_GRID)
        sample = np.random.default_rng(3).normal(size=(200, 1))
        self.assertEqual(select_bandwidth(sample, random_state=2), select_bandwidth(sample, random_state=2))

    def test_too_few_points_for_the_folds_fail(self):
        with self.assertRaises(ValueError):
            select_bandwidth(np.zeros((5, 1)), folds=10)

    def test_pointwise_thresholds_equal_the_per_point_quantile_function(self):
        rng = np.random.default_rng(2)
        scores, weights = rng.random(80), rng.random(80) + 0.1
        order = np.argsort(scores)
        test_weights = np.concatenate([rng.random(40) * 3, [1e4, 0.0]])
        for alpha in (0.05, 0.1, 0.3):
            got = _pointwise_thresholds(scores[order], np.cumsum(weights[order]), test_weights, alpha)
            want = [reference_quantile(scores, alpha, weights, float(w)) for w in test_weights]
            np.testing.assert_array_equal(got, np.array(want))


class TestCoDrug(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset, self.cal, self.test = make_data()
        self.model = MLP(self.dataset).eval()

    def predictor(self, **kwargs):
        predictor = CoDrug(self.model, alpha=0.2, folds=3, random_state=0, **kwargs)
        predictor.calibrate(self.cal, test_dataset=self.test)
        return predictor.eval()

    def test_sets_follow_each_points_own_threshold(self):
        predictor = self.predictor()
        batch = next(iter(get_dataloader(self.test, 40, shuffle=False)))
        with torch.no_grad():
            out = predictor(**batch)
            y_prob = self.model(**batch)["y_prob"].numpy()
        features = np.log(np.clip(y_prob.astype(np.float64), 1e-12, 1.0))
        h_cal, h_test = predictor.bandwidths_
        log_ratio = log_density(features, predictor._reference[1], h_test) - log_density(
            features, predictor._reference[0], h_cal
        )
        test_weights = np.exp(log_ratio - predictor._shift)
        scores = predictor._sorted_scores
        weights = np.diff(np.concatenate([[0.0], predictor._cumulative]))
        thresholds = np.array(
            [reference_quantile(scores, 0.2, weights, float(w)) for w in test_weights]
        )
        np.testing.assert_array_equal(
            out["y_predset"].numpy(), y_prob.astype(np.float64) >= thresholds[:, None]
        )

    def test_bandwidths_are_chosen_separately_and_can_be_supplied(self):
        predictor = self.predictor()
        self.assertEqual(len(predictor.bandwidths_), 2)
        given = CoDrug(self.model, alpha=0.2)
        given.calibrate(self.cal, test_dataset=self.test, bandwidths=(0.3, 0.4))
        self.assertEqual(given.bandwidths_, (0.3, 0.4))

    def test_embedding_input_uses_the_embeddings_of_each_batch(self):
        embed = lambda data: np.random.default_rng(len(data)).normal(size=(len(data), 3))
        predictor = CoDrug(self.model, alpha=0.2, input="embed", folds=3, random_state=0)
        predictor.calibrate(
            self.cal, cal_embeddings=embed(self.cal), test_embeddings=embed(self.test)
        )
        batch = next(iter(get_dataloader(self.test, 10, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(test_embeddings=embed(self.test)[:10], **batch)
            with self.assertRaises(ValueError):
                predictor.eval()(**batch)
        self.assertEqual(tuple(out["y_predset"].shape), (10, 3))

    def test_inputs_and_order_of_calls_are_checked(self):
        for bad in (0.0, 1.0, True, "0.1"):
            with self.assertRaises(ValueError):
                CoDrug(self.model, alpha=bad)
        with self.assertRaises(ValueError):
            CoDrug(self.model, input="pixels")
        with self.assertRaises(ValueError):
            CoDrug(self.model).calibrate(self.cal)
        batch = next(iter(get_dataloader(self.test, 4)))
        with self.assertRaises(RuntimeError):
            CoDrug(self.model).eval()(**batch)


class TestBinary(unittest.TestCase):
    """A binary model's sets have the two classes; its own outputs come back unchanged."""

    def setUp(self):
        torch.manual_seed(0)
        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "x": (rng.normal(size=4) + 2 * (i % 2)).tolist(), "label": i % 2}
            for i in range(240)
        ]
        dataset = create_sample_dataset(samples, {"x": "tensor"}, {"label": "binary"}, in_memory=True)
        self.calibration, self.test = dataset.subset(range(120)), dataset.subset(range(120, 240))
        self.model = MLP(dataset=dataset).eval()
        self.batch = next(iter(get_dataloader(self.test, batch_size=120)))

    def test_sets_cover_both_classes_and_keep_the_models_own_outputs(self):
        with torch.no_grad():
            own = self.model(**self.batch)
        predictor = CoDrug(self.model, alpha=0.1, random_state=0)
        predictor.calibrate(self.calibration, test_dataset=self.test)
        with torch.no_grad():
            out = predictor(**self.batch)
        self.assertEqual(tuple(out["y_predset"].shape), (120, 2))
        torch.testing.assert_close(out["y_prob"], own["y_prob"])
        torch.testing.assert_close(out["y_true"], own["y_true"])
        covered = out["y_predset"][torch.arange(120), own["y_true"].reshape(-1).long()]
        self.assertGreaterEqual(covered.float().mean().item(), 0.75)

    def test_embedding_input_reads_the_binary_models_embeddings(self):
        embeddings = extract_embeddings(self.model, self.test, batch_size=120)
        predictor = CoDrug(self.model, alpha=0.1, input="embed", folds=3, random_state=0)
        predictor.calibrate(self.calibration, test_dataset=self.test)
        with torch.no_grad():
            own = self.model(**self.batch)
            out = predictor(test_embeddings=embeddings, **self.batch)
        self.assertEqual(tuple(out["y_predset"].shape), (120, 2))
        torch.testing.assert_close(out["y_prob"], own["y_prob"])
        covered = out["y_predset"][torch.arange(120), own["y_true"].reshape(-1).long()]
        self.assertGreaterEqual(covered.float().mean().item(), 0.75)


if __name__ == "__main__":
    unittest.main()
