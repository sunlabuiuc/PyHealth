"""Likelihood-ratio weights from a classifier (Tibshirani et al. 2019, Section 2.3)."""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset.covariate import (
    CovariateLabel,
    fit_classifier,
    fit_classifier_weights,
    weights_from_classifier,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


def shifted_samples(n=400, shift=1.5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, (n, 3)), rng.normal(shift, 1.0, (n, 3))


class TestClassifierWeights(unittest.TestCase):
    def test_weights_grow_toward_the_test_region_and_ones_are_the_reference(self):
        cal, test = shifted_samples()
        reference, weight = fit_classifier_weights(cal, test)
        far_test, far_cal = np.full((1, 3), 3.0), np.full((1, 3), -3.0)
        self.assertGreater(float(weight(far_test)[0]), 1.0)
        self.assertLess(float(weight(far_cal)[0]), 1.0)
        self.assertEqual(reference(cal[:5]).tolist(), [1.0] * 5)

    def test_weight_is_the_odds_of_the_clipped_test_probability(self):
        cal, test = shifted_samples()
        model = fit_classifier(cal, test)
        _, weight = weights_from_classifier(model, clip=(0.2, 0.7))
        probability = np.clip(model.predict_proba(cal[:20])[:, 1], 0.2, 0.7)
        np.testing.assert_allclose(weight(cal[:20]), probability / (1 - probability))

    def test_default_clip_bounds_the_weights_as_in_the_paper(self):
        cal, test = shifted_samples(shift=8.0)
        _, weight = fit_classifier_weights(cal, test)
        values = weight(np.concatenate([cal, test]))
        self.assertLessEqual(float(values.max()), 0.99 / 0.01 + 1e-9)
        self.assertGreaterEqual(float(values.min()), 0.01 / 0.99 - 1e-9)

    def test_a_forest_gives_weights_and_a_seed_repeats_them(self):
        cal, test = shifted_samples(n=150)
        first = fit_classifier_weights(cal, test, classifier="forest", random_state=1, n_estimators=20)[1]
        second = fit_classifier_weights(cal, test, classifier="forest", random_state=1, n_estimators=20)[1]
        np.testing.assert_array_equal(first(test[:10]), second(test[:10]))

    def test_a_regularised_forest_does_not_collapse_the_calibration_weights(self):
        cal, test = shifted_samples(shift=0.5)
        floor = 0.01 / 0.99

        def share_at_floor(**forest):
            _, weight = fit_classifier_weights(cal, test, classifier="forest", random_state=0, **forest)
            return float(np.mean(weight(cal) <= floor + 1e-9))

        self.assertGreater(share_at_floor(), share_at_floor(min_samples_leaf=20))
        self.assertLess(share_at_floor(min_samples_leaf=20), 0.05)

    def test_inputs_are_checked(self):
        cal, test = shifted_samples(n=20)
        with self.assertRaises(ValueError):
            fit_classifier_weights(cal, test, classifier="svm")
        with self.assertRaises(ValueError):
            fit_classifier_weights(cal, test[:, :2])
        with self.assertRaises(ValueError):
            fit_classifier_weights(cal[:0], test)
        with self.assertRaises(ValueError):
            weights_from_classifier(fit_classifier(cal, test), clip=(0.5, 1.0))

    def test_the_pair_plugs_into_covariate_label_as_densities(self):
        rng = np.random.default_rng(0)
        samples = [
            {"patient_id": f"p{i}", "x": rng.normal(size=3).tolist(), "label": i % 3}
            for i in range(90)
        ]
        dataset = create_sample_dataset(
            samples, {"x": "tensor"}, {"label": "multiclass"}, in_memory=True
        )
        cal_data, test_data = dataset.subset(range(60)), dataset.subset(range(60, 90))
        cal, test = rng.normal(size=(60, 4)), rng.normal(1.0, 1.0, size=(30, 4))
        reference, weight = fit_classifier_weights(cal, test)
        predictor = CovariateLabel(
            MLP(dataset).eval(), alpha=0.2, kde_cal=reference, kde_test=weight, random_state=0
        )
        predictor.calibrate(cal_data, cal_embeddings=cal)
        np.testing.assert_allclose(predictor._cal_likelihood_ratios, weight(cal), rtol=1e-8)
        batch = next(iter(get_dataloader(test_data, 30, shuffle=False)))
        with torch.no_grad():
            out = predictor.eval()(test_embeddings=test, **batch)
        self.assertEqual(tuple(out["y_predset"].shape), (30, 3))


if __name__ == "__main__":
    unittest.main()
