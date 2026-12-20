import unittest
import warnings
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP
from pyhealth.calib.predictionset.covariate import CovariateLabel, fit_kde
from pyhealth.calib.predictionset.covariate.covariate_label import (
    _compute_likelihood_ratio,
    _query_weighted_quantile,
)
from pyhealth.calib.utils import extract_embeddings


class TestCovariateLabel(unittest.TestCase):
    """Test cases for the CovariateLabel prediction set constructor."""

    def setUp(self):
        """Set up test data and model."""
        # Create samples with 3 classes for multiclass classification
        self.samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                "conditions": ["cond-33", "cond-86", "cond-80", "cond-12"],
                "procedures": [1.0, 2.0, 3.5, 4.0],
                "label": 0,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "conditions": ["cond-33", "cond-86", "cond-80"],
                "procedures": [5.0, 2.0, 3.5, 4.0],
                "label": 1,
            },
            {
                "patient_id": "patient-2",
                "visit_id": "visit-2",
                "conditions": ["cond-10", "cond-20", "cond-30"],
                "procedures": [2.0, 3.0, 4.5, 5.0],
                "label": 2,
            },
            {
                "patient_id": "patient-3",
                "visit_id": "visit-3",
                "conditions": ["cond-40", "cond-50"],
                "procedures": [1.5, 2.5, 3.0, 4.5],
                "label": 0,
            },
            {
                "patient_id": "patient-4",
                "visit_id": "visit-4",
                "conditions": ["cond-60", "cond-70", "cond-80"],
                "procedures": [3.0, 4.0, 5.0, 6.0],
                "label": 1,
            },
            {
                "patient_id": "patient-5",
                "visit_id": "visit-5",
                "conditions": ["cond-90", "cond-100"],
                "procedures": [2.5, 3.5, 4.0, 5.5],
                "label": 2,
            },
        ]

        # Define input and output schemas
        self.input_schema = {
            "conditions": "sequence",
            "procedures": "tensor",
        }
        self.output_schema = {"label": "multiclass"}

        # Create dataset
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test",
        )

        # Create and set up base model
        self.model = MLP(
            dataset=self.dataset,
            feature_keys=["conditions", "procedures"],
            label_key="label",
            mode="multiclass",
        )
        self.model.eval()

        # Create dummy KDE estimators that return uniform densities
        def dummy_kde_cal(data):
            """Dummy calibration KDE that returns uniform density."""
            if isinstance(data, (list, np.ndarray)):
                return np.ones(len(data))
            return np.array([1.0])

        def dummy_kde_test(data):
            """Dummy test KDE that returns slightly different density."""
            if isinstance(data, (list, np.ndarray)):
                return np.ones(len(data)) * 1.1
            return np.array([1.1])

        self.kde_cal = dummy_kde_cal
        self.kde_test = dummy_kde_test

    def _get_embeddings(self, dataset):
        """Helper to extract embeddings from dataset."""
        return extract_embeddings(self.model, dataset, batch_size=32, device="cpu")

    def test_initialization(self):
        """Test that CovariateLabel initializes correctly."""
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.1,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        self.assertIsInstance(cal_model, CovariateLabel)
        self.assertEqual(cal_model.mode, "multiclass")
        self.assertEqual(cal_model.alpha, 0.1)
        self.assertIsNone(cal_model.t)
        self.assertIsNone(cal_model._sum_cal_weights)

    def test_initialization_with_array_alpha(self):
        """Test initialization with class-specific alpha values."""
        alpha_per_class = [0.1, 0.15, 0.2]
        cal_model = CovariateLabel(
            model=self.model,
            alpha=alpha_per_class,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        self.assertIsInstance(cal_model.alpha, np.ndarray)
        np.testing.assert_array_equal(cal_model.alpha, alpha_per_class)

    def test_initialization_non_multiclass_raises_error(self):
        """Test that non-multiclass models raise an error."""
        # Create a binary classification dataset with both labels
        binary_samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                "conditions": ["cond-1"],
                "procedures": [1.0],
                "label": 0,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "conditions": ["cond-2"],
                "procedures": [2.0],
                "label": 1,
            },
        ]
        binary_dataset = create_sample_dataset(
            samples=binary_samples,
            input_schema={"conditions": "sequence", "procedures": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test",
        )
        binary_model = MLP(
            dataset=binary_dataset,
            feature_keys=["conditions"],
            label_key="label",
            mode="binary",
        )

        with self.assertRaises(NotImplementedError):
            CovariateLabel(
                model=binary_model,
                alpha=0.1,
                kde_test=self.kde_test,
                kde_cal=self.kde_cal,
            )

    def test_calibrate_marginal(self):
        """Test calibration with marginal coverage (single alpha)."""
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.3,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Calibrate on first 4 samples
        cal_indices = [0, 1, 2, 3]
        cal_dataset = self.dataset.subset(cal_indices)

        # Extract embeddings
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        # Check that threshold is set
        self.assertIsNotNone(cal_model.t)
        self.assertIsInstance(cal_model.t, torch.Tensor)
        self.assertEqual(cal_model.t.dim(), 0)  # scalar threshold

        # Check that sum of calibration weights is set
        self.assertIsNotNone(cal_model._sum_cal_weights)
        self.assertGreater(cal_model._sum_cal_weights, 0)

    def test_calibrate_class_conditional(self):
        """Test calibration with class-conditional coverage."""
        alpha_per_class = [0.2, 0.25, 0.3]
        cal_model = CovariateLabel(
            model=self.model,
            alpha=alpha_per_class,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Extract embeddings
        cal_embeddings = self._get_embeddings(self.dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        # Calibrate on all samples
        cal_model.calibrate(
            cal_dataset=self.dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        # Check that thresholds are set (one per class)
        self.assertIsNotNone(cal_model.t)
        self.assertIsInstance(cal_model.t, torch.Tensor)
        self.assertEqual(cal_model.t.shape[0], 3)  # 3 classes

    def test_forward_returns_predset(self):
        """Test that forward pass returns prediction sets."""
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.2,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Calibrate
        cal_indices = [0, 1, 2, 3]
        cal_dataset = self.dataset.subset(cal_indices)

        # Extract embeddings
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        # Test forward pass
        test_loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        data_batch = next(iter(test_loader))

        with torch.no_grad():
            output = cal_model(**data_batch)

        # Check output contains prediction set
        self.assertIn("y_predset", output)
        self.assertIn("y_prob", output)
        self.assertIn("y_true", output)

        # Check prediction set is boolean
        self.assertEqual(output["y_predset"].dtype, torch.bool)

        # Check prediction set shape matches probability shape
        self.assertEqual(output["y_predset"].shape, output["y_prob"].shape)

    def test_forward_includes_class_tied_exactly_at_threshold(self):
        """Regression test: a class whose conformity score is exactly equal
        to the threshold must be included in the prediction set.

        _query_weighted_quantile defines the threshold as the smallest
        score whose cumulative weight reaches alpha -- that score's own
        mass is part of what clears the target coverage. A strict '>'
        comparison in forward() would exclude that exact score, silently
        under-covering whenever a real conformity score lands on a
        calibration tie. This also matches the convention already
        documented in scores.py's all_class_conformity_scores docstring
        ("threshold with score >= t rather than nc_score <= t").
        """
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.2,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )
        cal_indices = [0, 1, 2, 3]
        cal_dataset = self.dataset.subset(cal_indices)
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)
        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        threshold_value = float(cal_model.t.item())
        fake_y_prob = torch.tensor([[threshold_value, 0.0, 0.0]])
        with patch.object(
            cal_model.model, "forward", return_value={"y_prob": fake_y_prob}
        ):
            output = cal_model()

        self.assertTrue(
            bool(output["y_predset"][0, 0]),
            "a class whose conformity score exactly equals the threshold "
            "must be included in the prediction set",
        )

    def test_prediction_sets_nonempty(self):
        """Test that prediction sets are non-empty for most examples."""
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.3,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Calibrate on first 4 samples
        cal_indices = [0, 1, 2, 3]
        cal_dataset = self.dataset.subset(cal_indices)

        # Extract embeddings
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        # Test on remaining samples
        test_indices = [4, 5]
        test_dataset = self.dataset.subset(test_indices)
        test_loader = get_dataloader(test_dataset, batch_size=2, shuffle=False)

        with torch.no_grad():
            for data_batch in test_loader:
                output = cal_model(**data_batch)
                # Each example should have at least one class in prediction set
                set_sizes = output["y_predset"].sum(dim=1)
                self.assertTrue(
                    torch.all(set_sizes > 0), "Some prediction sets are empty"
                )

    def test_score_type_aps_runs_end_to_end(self):
        """score_type='aps' should calibrate and produce non-empty,
        correctly-typed prediction sets, just like the default 'threshold'."""
        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.3,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
            score_type="aps",
            random_state=42,
        )

        cal_indices = [0, 1, 2, 3]
        cal_dataset = self.dataset.subset(cal_indices)
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        test_indices = [4, 5]
        test_dataset = self.dataset.subset(test_indices)
        test_loader = get_dataloader(test_dataset, batch_size=2, shuffle=False)

        with torch.no_grad():
            for data_batch in test_loader:
                output = cal_model(**data_batch)
                self.assertEqual(output["y_predset"].dtype, torch.bool)
                self.assertEqual(output["y_predset"].shape, output["y_prob"].shape)

    def _build_pointwise_setup(self, alpha=0.4):
        """Build a larger dataset + a deliberately bimodal (non-uniform)
        KDE pair, so per-test-point likelihood ratios genuinely differ --
        needed to test forward()'s pointwise-thresholding path, which the
        class's default dummy_kde_cal/dummy_kde_test (both ~uniform) can't
        exercise meaningfully. Seeded for reproducibility across runs; the
        model's own random init would otherwise depend on however much of
        the global RNG stream setUp() and any prior tests already consumed.
        """
        torch.manual_seed(0)
        np.random.seed(0)
        samples = []
        for i in range(60):
            samples.append(
                {
                    "patient_id": f"p{i}",
                    "visit_id": f"v{i}",
                    "conditions": [f"cond-{i % 10}", f"cond-{(i + 1) % 10}"],
                    "procedures": [float(i % 5), float((i * 2) % 7), 1.0, 2.0],
                    "label": i % 3,
                }
            )
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"conditions": "sequence", "procedures": "tensor"},
            output_schema={"label": "multiclass"},
            dataset_name="test_pointwise",
        )
        model = MLP(
            dataset=dataset,
            feature_keys=["conditions", "procedures"],
            label_key="label",
            mode="multiclass",
        )
        model.eval()

        cal_dataset = dataset.subset(list(range(0, 30)))
        test_dataset = dataset.subset(list(range(30, 60)))
        cal_embeddings = extract_embeddings(model, cal_dataset, batch_size=32, device="cpu")
        test_embeddings = extract_embeddings(model, test_dataset, batch_size=32, device="cpu")

        def kde_cal(data):
            return np.ones(len(np.asarray(data)))

        def kde_test(data):
            data = np.asarray(data)
            row_signal = np.abs(data).sum(axis=1)
            median = np.median(row_signal)
            # Two clearly separated weight regimes, split deterministically
            # by an arbitrary per-row criterion, so weights genuinely
            # differ by test point.
            return np.where(row_signal > median, 10.0, 0.05)

        cal_model = CovariateLabel(
            model=model, alpha=alpha, kde_test=kde_test, kde_cal=kde_cal, random_state=0
        )
        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )
        self._pointwise_cal = (cal_dataset, cal_embeddings)
        return cal_model, test_dataset, test_embeddings, kde_test, kde_cal

    def test_forward_without_embeddings_warns_and_uses_fixed_threshold(self):
        """forward() without test_embeddings must warn that it's only
        approximating Corollary 1 (mean calibration weight standing in for
        each test point's own w(x)), and must use the single fixed
        threshold computed at calibrate() time."""
        cal_model, test_dataset, _, _, _ = self._build_pointwise_setup()
        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.no_grad():
                cal_model(**batch)
        self.assertTrue(
            any("approximation of Corollary 1" in str(w.message) for w in caught)
        )

    def test_forward_with_embeddings_uses_per_point_weight(self):
        """forward(test_embeddings=...) must recompute the threshold per
        test point using that point's own likelihood ratio w(x) (Corollary
        1 of Tibshirani et al. 2019), not the calibrate()-time mean-weight
        approximation.

        Verified by spying on _query_weighted_quantile during a real
        forward() call and checking it is invoked once per test point with
        that exact point's own weight -- directly verifying the claim
        ("forward uses per-point weight") rather than asserting the
        resulting *threshold values* differ between two points.

        The latter was tried first and is not a reliable test: a test
        point's likelihood-ratio weight is drawn from the same KDE-derived
        distribution as the calibration weights, so it can never be more
        than a small fraction of the total calibration weight mass by
        construction -- whether prepending it shifts _query_weighted_
        quantile's selected order-statistic index depends on exactly where
        the alpha-quantile boundary falls relative to the (data-dependent,
        effectively random given the model's unseeded init) distribution
        of calibration weights along the sorted-score axis. That made the
        old assertion fail whenever the boundary happened to fall in a
        region insensitive to a perturbation of that size -- confirmed
        directly: it failed deterministically for several concrete seeds,
        not just intermittently, so it wasn't simply "rare bad luck."
        """
        cal_model, test_dataset, test_embeddings, kde_test, kde_cal = (
            self._build_pointwise_setup()
        )
        weights = _compute_likelihood_ratio(kde_test, kde_cal, test_embeddings)
        self.assertGreater(
            len(set(np.round(weights, 3))), 1, "test setup must have varying weights"
        )

        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))

        module = "pyhealth.calib.predictionset.covariate.covariate_label"
        with patch(
            f"{module}._query_weighted_quantile",
            wraps=_query_weighted_quantile,
        ) as spy:
            with torch.no_grad():
                cal_model(test_embeddings=test_embeddings, **batch)

        self.assertEqual(spy.call_count, len(weights))
        called_test_weights = [call.args[3] for call in spy.call_args_list]
        np.testing.assert_allclose(
            sorted(called_test_weights), sorted(float(w) for w in weights)
        )

    def test_query_weighted_quantile_test_weight_changes_result(self):
        """Direct, hand-computed check that test_weight actually changes
        _query_weighted_quantile's output -- the algorithmic property the
        forward()-level test above relies on, isolated from any KDE/model
        randomness. A large enough test_weight must push p_test >= alpha,
        forcing the documented -inf fallback (not enough calibration mass
        to reach the target coverage without dipping into the test point's
        own reserved mass); test_weight=0 must not.
        """
        scores = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
        weights = np.full(5, 2.0)  # total calibration weight = 10.0
        alpha = 0.4

        t_low = _query_weighted_quantile(scores, alpha, weights, test_weight=0.0)
        self.assertNotEqual(t_low, -np.inf)

        # p_test = test_weight / (10 + test_weight) >= 0.4 requires
        # test_weight >= 10 * 0.4 / 0.6 ≈ 6.67; 100 clears it by a wide,
        # seed-independent margin.
        t_high = _query_weighted_quantile(scores, alpha, weights, test_weight=100.0)
        self.assertEqual(t_high, -np.inf)
        self.assertNotEqual(t_low, t_high)

    def test_forward_raises_without_kde_for_pointwise(self):
        """test_embeddings requires KDEs (to score a new point's w(x));
        calibrate() with custom cal_weights has no way to do that, so
        forward() must raise rather than silently ignore test_embeddings."""
        cal_model, test_dataset, test_embeddings, _, _ = self._build_pointwise_setup()
        cal_model.kde_test = None
        cal_model.kde_cal = None

        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))
        with self.assertRaises(ValueError):
            with torch.no_grad():
                cal_model(test_embeddings=test_embeddings, **batch)

    def test_forward_with_embeddings_builds_sets_from_per_point_thresholds(self):
        """y_predset must follow each test point's own threshold. A point with
        a huge weight holds more than alpha of the mass, so every class is kept;
        a point with a negligible weight gets the calibration-only threshold."""
        alpha = 0.4
        cal_model, test_dataset, test_embeddings, _, _ = self._build_pointwise_setup(
            alpha=alpha
        )
        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))
        n = len(test_embeddings)
        weights = np.where(np.arange(n) % 2 == 0, 1e9, 1e-9)
        cal_model.kde_test = lambda data: weights
        cal_model.kde_cal = lambda data: np.ones(len(data))

        with torch.no_grad():
            out = cal_model(test_embeddings=test_embeddings, **batch)

        # threshold for a negligible test weight, computed independently: the
        # largest calibration score with at most alpha of the weight below it
        scores = cal_model._cal_conformity_scores
        cal_w = cal_model._cal_likelihood_ratios
        threshold = max(
            s for s in scores if cal_w[scores < s].sum() / cal_w.sum() <= alpha
        )
        predset = out["y_predset"].cpu().numpy()
        probs = out["y_prob"].cpu().numpy()
        self.assertTrue(predset[0::2].all())
        np.testing.assert_array_equal(
            predset[1::2], probs[1::2] >= np.float32(threshold)
        )
        self.assertLess(predset[1::2].sum(), predset[1::2].size)

    def test_custom_cal_weights_reject_test_embeddings(self):
        """Pre-fitted KDE ratios and custom cal_weights are on different
        scales. calibrate(cal_weights=...) itself succeeds; the later
        forward(test_embeddings=...) must raise instead of returning sets."""
        cal_model, test_dataset, test_embeddings, _, _ = self._build_pointwise_setup()
        cal_dataset, cal_embeddings = self._pointwise_cal
        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))

        cal_model.calibrate(cal_dataset=cal_dataset, cal_weights=np.ones(30))
        with self.assertRaisesRegex(ValueError, "cal_weights"):
            with torch.no_grad():
                cal_model(test_embeddings=test_embeddings, **batch)

        # the fixed-threshold path still works, without advising embeddings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with torch.no_grad():
                cal_model(**batch)
        messages = " ".join(str(w.message) for w in caught)
        self.assertIn("approximation of Corollary 1", messages)
        self.assertNotIn("pass test_embeddings", messages)

        # calibrating again from the KDEs makes per-point thresholds available
        cal_model.calibrate(cal_dataset=cal_dataset, cal_embeddings=cal_embeddings)
        with torch.no_grad():
            cal_model(test_embeddings=test_embeddings, **batch)

    def test_forward_with_embeddings_per_class_alpha(self):
        """With one alpha per class, each (test point, class) threshold comes
        from that class's calibration scores and that point's weight. A class
        with no calibration example is always included."""
        alpha = [0.1, 0.4, 0.4]
        cal_model, test_dataset, test_embeddings, _, _ = self._build_pointwise_setup(
            alpha=alpha
        )
        cal_dataset, cal_embeddings = self._pointwise_cal
        labels = np.array([int(sample["label"]) for sample in cal_dataset])
        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        batch = next(iter(test_loader))
        weights = np.resize([1e-9, 3.3, 1e9], len(test_embeddings))
        cal_model.kde_test = lambda data: weights
        cal_model.kde_cal = lambda data: np.ones(len(data))

        with torch.no_grad():
            out = cal_model(test_embeddings=test_embeddings, **batch)
        probs = out["y_prob"].cpu().numpy()
        predset = out["y_predset"].cpu().numpy()

        def threshold(scores, cal_w, test_w, level):
            total = cal_w.sum() + test_w
            if test_w / total > level:
                return -np.inf
            return max(
                s for s in scores
                if (test_w + cal_w[scores < s].sum()) / total <= level
            )

        expected = np.zeros_like(predset)
        for k in range(3):
            scores = cal_model._cal_conformity_scores[labels == k]
            cal_w = cal_model._cal_likelihood_ratios[labels == k]
            for i, test_w in enumerate(weights):
                t = threshold(scores, cal_w, test_w, alpha[k])
                expected[i, k] = probs[i, k] >= np.float32(t)
        np.testing.assert_array_equal(predset, expected)
        self.assertLess(predset.sum(), predset.size)

        # no calibration example of class 2: it cannot be excluded
        keep = [i for i, label in enumerate(labels) if label != 2]
        cal_model.kde_test = lambda data: np.ones(len(data))
        cal_model.calibrate(
            cal_dataset=cal_dataset.subset(keep),
            cal_embeddings=cal_embeddings[keep],
        )
        with torch.no_grad():
            out = cal_model(test_embeddings=test_embeddings, **batch)
        self.assertTrue(out["y_predset"][:, 2].all())

    def test_fit_kde_and_calibrate_from_embeddings(self):
        """fit_kde returns the mean kernel value over each embedding set, and
        calibrate() builds its likelihood ratios from those two densities."""
        rng = np.random.default_rng(0)
        cal = rng.normal(size=(20, 4)).astype(np.float32)
        test = rng.normal(0.5, 1.0, size=(12, 4)).astype(np.float32)
        query = rng.normal(size=(5, 4)).astype(np.float32)

        def mean_kernel(x, reference, h):
            squared = ((x[:, None, :] - reference[None, :, :]) ** 2).sum(axis=-1)
            return np.exp(-squared / (reference.shape[1] * h)).mean(axis=1)

        kde_cal, kde_test = fit_kde(cal, test, bandwidth=0.5)
        np.testing.assert_allclose(kde_cal(query), mean_kernel(query, cal, 0.5), rtol=1e-5)
        np.testing.assert_allclose(kde_test(query), mean_kernel(query, test, 0.5), rtol=1e-5)
        # a single embedding and a tensor are accepted too
        np.testing.assert_allclose(kde_cal(query[0]), mean_kernel(query[:1], cal, 0.5), rtol=1e-5)
        np.testing.assert_allclose(kde_test(query[0]), mean_kernel(query[:1], test, 0.5), rtol=1e-5)
        np.testing.assert_allclose(
            kde_test(torch.from_numpy(query)), mean_kernel(query, test, 0.5), rtol=1e-5
        )

        # default "scott" bandwidth: n ** (-1 / (d + 4)), from each set's own size
        kde_cal, kde_test = fit_kde(cal, test)
        np.testing.assert_allclose(
            kde_cal(query), mean_kernel(query, cal, 20 ** (-1 / 8)), rtol=1e-5
        )
        np.testing.assert_allclose(
            kde_test(query), mean_kernel(query, test, 12 ** (-1 / 8)), rtol=1e-5
        )
        with self.assertRaisesRegex(ValueError, "rbf"):
            fit_kde(cal, test, kernel="laplacian")
        with self.assertRaisesRegex(ValueError, "bandwidth"):
            fit_kde(cal, test, bandwidth="silverman")

        setup_model, test_dataset, test_embeddings, _, _ = self._build_pointwise_setup()
        cal_dataset, cal_embeddings = self._pointwise_cal
        cal_model = CovariateLabel(model=setup_model.model, alpha=0.4, random_state=0)
        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )
        kde_cal, kde_test = fit_kde(cal_embeddings, test_embeddings)
        np.testing.assert_allclose(
            cal_model._cal_likelihood_ratios,
            kde_test(cal_embeddings) / (kde_cal(cal_embeddings) + 1e-10),
            rtol=1e-5,
        )
        test_loader = get_dataloader(test_dataset, batch_size=30, shuffle=False)
        with torch.no_grad():
            out = cal_model(test_embeddings=test_embeddings, **next(iter(test_loader)))
        self.assertEqual(tuple(out["y_predset"].shape), (30, 3))

    def test_weighted_quantile_edge_cases(self):
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _query_weighted_quantile,
        )

        scores = np.array([3.0, 1.0, 2.0])
        # no weight at all: no finite threshold exists
        self.assertEqual(_query_weighted_quantile(scores, 0.5, np.zeros(3), 0.0), -np.inf)
        # a level of 1 keeps every score, so the threshold is the smallest one
        self.assertEqual(_query_weighted_quantile(scores, 1.0, np.ones(3), 1.0), 3.0)

    def test_calibrate_checks_its_inputs(self):
        cal_model, _, _, _, _ = self._build_pointwise_setup()
        cal_dataset, _ = self._pointwise_cal
        with self.assertRaisesRegex(ValueError, "cal_weights must have length"):
            cal_model.calibrate(cal_dataset=cal_dataset, cal_weights=np.ones(5))
        bare = CovariateLabel(model=cal_model.model, alpha=0.4)
        with self.assertRaises(ValueError):  # no weights, densities or embeddings
            bare.calibrate(cal_dataset=cal_dataset)
        with self.assertRaises(NotImplementedError):  # densities, but no embeddings
            cal_model.calibrate(cal_dataset=cal_dataset)
        with self.assertRaises(ValueError):
            CovariateLabel(model=cal_model.model, alpha=0.4, score_type="bogus")

    def test_forward_checks_calibration_and_embedding_rows(self):
        cal_model, test_dataset, test_embeddings, kde_test, kde_cal = (
            self._build_pointwise_setup()
        )
        batch = next(iter(get_dataloader(test_dataset, batch_size=30, shuffle=False)))
        with self.assertRaisesRegex(ValueError, "rows but the batch has"):
            cal_model(test_embeddings=test_embeddings[:5], **batch)
        fresh = CovariateLabel(
            model=cal_model.model, alpha=0.4, kde_test=kde_test, kde_cal=kde_cal
        )
        with self.assertRaisesRegex(RuntimeError, "calibrate"):
            fresh(test_embeddings=test_embeddings, **batch)

    def test_weighted_quantile_function(self):
        """Test the weighted quantile helper function."""
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _query_weighted_quantile,
        )

        scores = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        weights = np.array([0.1, 0.2, 0.3, 0.2, 0.2])
        alpha = 0.5

        # Default test_weight=0.0 preserves the old (uncorrected) behavior
        # for any direct caller that doesn't opt into the finite-sample
        # correction.
        quantile = _query_weighted_quantile(scores, alpha, weights)

        self.assertIsInstance(quantile, (float, np.floating))
        self.assertGreaterEqual(quantile, scores.min())
        self.assertLessEqual(quantile, scores.max())

    def test_weighted_quantile_reserves_test_point_mass(self):
        """The finite-sample correction should recover the standard (N+1)
        reserved-mass fraction in the no-shift limit (uniform weights,
        test_weight = mean of calibration weights)."""
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _query_weighted_quantile,
        )

        N = 6
        weights = np.ones(N)
        test_weight = float(np.mean(weights))
        p_test = test_weight / (np.sum(weights) + test_weight)

        self.assertAlmostEqual(p_test, 1.0 / (N + 1), places=10)

    def test_weighted_quantile_small_calibration_set_is_conservative(self):
        """With very few calibration examples relative to the requested
        alpha, the corrected quantile should fall back to -inf (maximally
        permissive / safe) rather than returning an overconfident finite
        threshold, since there isn't enough calibration mass to support the
        target coverage without dipping into the reserved test-point mass."""
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _query_weighted_quantile,
        )

        scores = np.array([0.4, 0.6])  # N=2
        weights = np.array([1.1, 1.1])
        test_weight = float(np.mean(weights))

        # 1/(N+1) = 1/3 ~= 0.333 > alpha=0.3, so there isn't enough
        # calibration mass to safely support this target.
        result = _query_weighted_quantile(scores, 0.3, weights, test_weight)
        self.assertEqual(result, -np.inf)

        # A larger, adequately-sized calibration set at the same alpha
        # should NOT hit the same fallback.
        scores_large = np.linspace(0.0, 1.0, 50)
        weights_large = np.ones(50)
        test_weight_large = float(np.mean(weights_large))
        result_large = _query_weighted_quantile(
            scores_large, 0.3, weights_large, test_weight_large
        )
        self.assertTrue(np.isfinite(result_large))

    def test_weighted_quantile_matches_corollary_1(self):
        """The finite-sample correction must match Corollary 1 of Tibshirani,
        Barber, Candes, and Ramdas, "Conformal Prediction Under Covariate
        Shift" (NeurIPS 2019): the reserved test-point mass is an actual
        point in the weighted empirical distribution (at -inf, under this
        codebase's higher-is-better conformity convention), not merely a
        term folded into the normalizing denominator.

        With scores=[0.1,0.3,0.5,0.7,0.9], uniform weights=1, test_weight=1,
        alpha=0.3: total_weight=6, p_test=1/6 (< alpha, so not the -inf
        fallback). Correctly inserting the reserved mass as the first point
        of the augmented (n+1)-point distribution gives cumulative
        fractions [2/6, 3/6, 4/6, 5/6, 6/6] = [.333,.5,.667,.833,1.0], so the
        alpha=0.3 quantile lands at the first real point: 0.1.

        Before this fix, the reserved mass was only added to the
        denominator (cumulative fractions [1/6,2/6,3/6,4/6,5/6]), which
        incorrectly returned 0.3 instead -- a stricter, LESS permissive
        threshold that under-covers relative to the target.
        """
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _query_weighted_quantile,
        )

        scores = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        weights = np.ones(5)
        result = _query_weighted_quantile(scores, 0.3, weights, test_weight=1.0)
        self.assertAlmostEqual(result, 0.1, places=10)

    def test_weighted_quantile_uniform_weights_match_split_conformal(self):
        """With equal weights (test_weight = 1, no shift), the threshold must
        be exactly standard split conformal's: the floor(alpha*(n+1))-th
        smallest conformity score, i.e. BaseConformal/LABEL's
        ceil((1-alpha)*(n+1))-th smallest nonconformity score. Includes
        n where alpha*(n+1) is an integer (9, 19, 49, 99), where a
        side="left" search would pick one rank too low (n=19: coverage
        0.95 instead of 0.90)."""
        from pyhealth.calib.predictionset.base_conformal import _query_quantile

        rng = np.random.default_rng(0)
        alpha = 0.1
        for n in [9, 19, 20, 49, 99, 100]:
            with self.subTest(n=n):
                scores = rng.uniform(size=n)
                result = _query_weighted_quantile(
                    scores, alpha, np.ones(n), test_weight=1.0
                )
                expected = np.sort(scores)[int(np.floor(alpha * (n + 1))) - 1]
                self.assertAlmostEqual(result, expected, places=12)
                split = 1.0 - _query_quantile(1.0 - scores, alpha)
                self.assertAlmostEqual(result, split, places=12)

        # n=19: threshold is the 2nd smallest score, so 18 of 20
        # exchangeable points are covered (0.90), not 19 of 20 (0.95).
        scores = np.arange(1.0, 20.0)
        self.assertEqual(
            _query_weighted_quantile(scores, alpha, np.ones(19), test_weight=1.0),
            2.0,
        )

    def test_likelihood_ratio_function(self):
        """Test the likelihood ratio computation."""
        from pyhealth.calib.predictionset.covariate.covariate_label import (
            _compute_likelihood_ratio,
        )

        # Create dummy data
        data = np.array([["a", "b"], ["c", "d"]])

        # Define simple KDEs
        def kde1(x):
            return np.ones(len(x)) * 2.0

        def kde2(x):
            return np.ones(len(x)) * 1.0

        ratios = _compute_likelihood_ratio(kde1, kde2, data)

        self.assertEqual(len(ratios), 2)
        self.assertTrue(np.all(ratios > 0))
        # Should be approximately 2.0 / 1.0 = 2.0
        np.testing.assert_allclose(ratios, 2.0, rtol=1e-5)

    def test_edge_case_empty_class(self):
        """Test calibration with a class that has no samples."""
        # This tests the edge case handling in class-conditional calibration
        alpha_per_class = [0.1, 0.2, 0.3]
        cal_model = CovariateLabel(
            model=self.model,
            alpha=alpha_per_class,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Use subset that doesn't have all classes
        cal_indices = [0, 1]  # Only classes 0 and 1
        cal_dataset = self.dataset.subset(cal_indices)

        # Extract embeddings
        cal_embeddings = self._get_embeddings(cal_dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=cal_dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

    def test_model_device_handling(self):
        """Test that the calibrator handles device correctly."""
        # This test assumes CPU; modify if GPU is available
        device = self.model.device

        cal_model = CovariateLabel(
            model=self.model,
            alpha=0.2,
            kde_test=self.kde_test,
            kde_cal=self.kde_cal,
        )

        # Extract embeddings
        cal_embeddings = self._get_embeddings(self.dataset)
        test_embeddings = self._get_embeddings(self.dataset)

        cal_model.calibrate(
            cal_dataset=self.dataset,
            cal_embeddings=cal_embeddings,
            test_embeddings=test_embeddings,
        )

        # Check that threshold is on the same device as the model
        self.assertEqual(cal_model.t.device.type, device.type)
        self.assertEqual(cal_model.device.type, device.type)


if __name__ == "__main__":
    unittest.main()
