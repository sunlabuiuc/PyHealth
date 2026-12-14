import unittest

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CaliForest


class TestCaliForest(unittest.TestCase):
    """Test cases for the CaliForest model."""

    def setUp(self):
        """Set up synthetic data, dataset, and model."""
        self.samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                "features": [1.0, 2.0, 3.0, 4.0],
                "label": 0,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "features": [2.0, 1.5, 0.5, 3.0],
                "label": 1,
            },
            {
                "patient_id": "patient-2",
                "visit_id": "visit-2",
                "features": [0.5, 0.7, 1.2, 1.8],
                "label": 0,
            },
            {
                "patient_id": "patient-3",
                "visit_id": "visit-3",
                "features": [3.1, 2.9, 4.0, 1.2],
                "label": 1,
            },
        ]

        self.input_schema = {"features": "tensor"}
        self.output_schema = {"label": "binary"}

        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="califorest_test",
        )

        self.model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="isotonic",
            random_state=42,
        )

        self.loader = get_dataloader(
            self.dataset,
            batch_size=4,
            shuffle=False,
        )

        self.X = np.asarray(
            [sample["features"] for sample in self.samples],
            dtype=np.float32,
        )

        self.y = np.asarray([sample["label"] for sample in self.samples])

    # Original tests

    def test_model_initialization(self):
        """Test that the model initializes correctly."""
        self.assertIsInstance(self.model, CaliForest)
        self.assertEqual(self.model.n_estimators, 10)
        self.assertEqual(self.model.calibration, "isotonic")
        self.assertEqual(self.model.label_key, "label")
        self.assertFalse(self.model.is_fitted)

    def test_model_forward(self):
        """Test that forward returns the expected keys."""
        batch = next(iter(self.loader))
        self.model.fit(self.loader)

        with torch.no_grad():
            ret = self.model(**batch)

        self.assertIn("loss", ret)
        self.assertIn("y_prob", ret)
        self.assertIn("y_true", ret)
        self.assertIn("logit", ret)

        self.assertEqual(ret["y_prob"].shape, (4, 1))
        self.assertEqual(ret["y_true"].shape, (4, 1))
        self.assertEqual(ret["logit"].shape, (4, 1))
        self.assertEqual(ret["loss"].dim(), 0)

    def test_probability_range(self):
        """Test that predicted probabilities are in [0, 1]."""
        batch = next(iter(self.loader))
        self.model.fit(self.loader)

        with torch.no_grad():
            ret = self.model(**batch)

        y_prob = ret["y_prob"]

        self.assertTrue(torch.all(y_prob >= 0.0).item())
        self.assertTrue(torch.all(y_prob <= 1.0).item())

    def test_forward_before_fit_raises(self):
        """Test that forward before fit raises an error."""
        batch = next(iter(self.loader))

        with self.assertRaises(RuntimeError):
            self.model(**batch)

    def test_logistic_calibration(self):
        """Test the logistic calibration option."""
        model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="logistic",
            random_state=42,
        )

        batch = next(iter(self.loader))
        model.fit(self.loader)

        with torch.no_grad():
            ret = model(**batch)

        self.assertIn("y_prob", ret)
        self.assertEqual(ret["y_prob"].shape, (4, 1))

    def test_isotonic_and_logistic_differ(self):
        """Test that the two calibration methods differ."""
        iso_model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="isotonic",
            random_state=42,
        )

        log_model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="logistic",
            random_state=42,
        )

        iso_model.fit(self.loader)
        log_model.fit(self.loader)

        batch = next(iter(self.loader))

        with torch.no_grad():
            iso_probs = iso_model(**batch)["y_prob"]
            log_probs = log_model(**batch)["y_prob"]

        self.assertFalse(torch.allclose(iso_probs, log_probs))

    # New tests for Bayesian OOB calibration

    def test_bayesian_weights(self):
        """Test weights against the original Bayesian formula."""
        variances = np.array([0.0, 0.05, 0.25])
        counts = np.array([100, 100, 100])

        expected = np.array(
            [
                6.0,
                150.0 / 27.5,
                4.0,
            ]
        )

        weights = self.model._compute_sample_weights(
            variances,
            counts,
        )

        np.testing.assert_allclose(
            weights,
            expected,
            rtol=1e-6,
        )

        self.assertGreater(weights[0], weights[1])
        self.assertGreater(weights[1], weights[2])

    def test_oob_statistics(self):
        """Compare OOB statistics with direct tree predictions."""
        self.model.fit(self.loader)

        means, variances, counts = self.model._compute_oob_statistics(self.X)

        predictions = [[] for _ in range(len(self.X))]

        for tree, inbag in zip(
            self.model.rf.estimators_,
            self.model.rf.estimators_samples_,
        ):
            oob = np.setdiff1d(
                np.arange(len(self.X)),
                np.unique(inbag),
            )

            if len(oob) == 0:
                continue

            probs = tree.predict_proba(self.X[oob])[:, 1]

            for index, probability in zip(oob, probs):
                predictions[index].append(probability)

        for index, values in enumerate(predictions):
            self.assertEqual(counts[index], len(values))

            if len(values) > 0:
                self.assertAlmostEqual(
                    means[index],
                    np.mean(values),
                    places=6,
                )

                self.assertAlmostEqual(
                    variances[index],
                    np.var(values),
                    places=6,
                )

    def test_unweighted_calibration(self):
        """Compare unweighted calibration with sklearn."""
        model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="isotonic",
            use_weights=False,
            random_state=42,
        )

        model.fit(self.loader)

        means, _, counts = model._compute_oob_statistics(self.X)

        valid = counts > 1

        reference = IsotonicRegression(
            y_min=0,
            y_max=1,
            out_of_bounds="clip",
        )

        reference.fit(
            means[valid],
            self.y[valid],
        )

        raw_probs = model.rf.predict_proba(self.X)[:, 1]

        expected = reference.predict(raw_probs)

        batch = next(iter(self.loader))

        actual = model.predict_proba_numpy(**batch).reshape(-1)

        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-6,
        )

    def test_no_calibration(self):
        """Test that no calibration returns raw RF probabilities."""
        model = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            calibration="none",
            random_state=42,
        )

        model.fit(self.loader)

        expected = model.rf.predict_proba(self.X)[:, 1]

        batch = next(iter(self.loader))

        actual = model.predict_proba_numpy(**batch).reshape(-1)

        np.testing.assert_allclose(
            actual,
            expected,
            atol=1e-6,
        )

        self.assertIsNone(model.calibrator)

    def test_invalid_alpha0(self):
        """Test that invalid prior parameters raise errors."""
        for alpha0 in [0.0, -1.0, np.nan, np.inf]:
            with self.subTest(alpha0=alpha0), self.assertRaises(ValueError):
                CaliForest(
                    dataset=self.dataset,
                    alpha0=alpha0,
                )

    def test_reproducibility(self):
        """Test that identical random seeds give equal results."""
        model1 = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            random_state=42,
        )

        model2 = CaliForest(
            dataset=self.dataset,
            n_estimators=10,
            random_state=42,
        )

        model1.fit(self.loader)
        model2.fit(self.loader)

        batch = next(iter(self.loader))

        np.testing.assert_allclose(
            model1.predict_proba_numpy(**batch),
            model2.predict_proba_numpy(**batch),
            atol=1e-6,
        )

    def test_insufficient_oob_predictions(self):
        """Test that one tree cannot provide two OOB predictions."""
        model = CaliForest(
            dataset=self.dataset,
            n_estimators=1,
            calibration="isotonic",
            random_state=42,
        )

        with self.assertRaises(ValueError):
            model.fit(self.loader)

    def test_tree_hyperparameters(self):
        """Test that tree parameters reach the random forest."""
        model = CaliForest(
            dataset=self.dataset,
            n_estimators=20,
            max_depth=10,
            min_samples_split=3,
            min_samples_leaf=2,
            random_state=42,
        )

        self.assertEqual(model.rf.n_estimators, 20)
        self.assertEqual(model.rf.max_depth, 10)
        self.assertEqual(model.rf.min_samples_split, 3)
        self.assertEqual(model.rf.min_samples_leaf, 2)
        self.assertEqual(model.alpha0, 100.0)
        self.assertEqual(model.beta0, 25.0)


if __name__ == "__main__":
    unittest.main()
