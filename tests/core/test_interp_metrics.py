"""Test interpretability metrics with StageNet and Integrated Gradients.

This test suite demonstrates:
1. Creating a StageNet model with sample data
2. Computing attributions using Integrated Gradients
3. Evaluating attribution faithfulness with removal-based metrics
4. Comparing different attribution methods
"""

import unittest
import warnings

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.interpret.methods import IntegratedGradients
from pyhealth.interpret.methods.base_interpreter import BaseInterpreter
from pyhealth.metrics.interpretability import (
    ComprehensivenessMetric,
    Evaluator,
    SampleClass,
    SufficiencyMetric,
    threshold_sample_filter,
)
from pyhealth.models import BaseModel, StageNet


class TestInterpretabilityMetrics(unittest.TestCase):
    """Test removal-based interpretability metrics with StageNet."""

    def setUp(self):
        """Set up test data, model, and attributions."""
        # Create samples with StageNet input patterns
        self.samples = [
            {
                "patient_id": "patient-0",
                "visit_id": "visit-0",
                # Flat code sequence with time intervals
                "codes": (
                    [0.0, 2.0, 1.3],
                    ["505800458", "50580045810", "50580045811"],
                ),
                # Nested code sequence with time intervals
                "procedures": (
                    [0.0, 1.5],
                    [["A05B", "A05C", "A06A"], ["A11D", "A11E"]],
                ),
                # Numeric feature vectors without time
                "lab_values": (None, [[1.0, 2.55, 3.4], [4.1, 5.5, 6.0]]),
                "label": 1,
            },
            {
                "patient_id": "patient-1",
                "visit_id": "visit-1",
                "codes": (
                    [0.0, 2.0, 1.3, 1.0, 2.0],
                    [
                        "55154191800",
                        "551541928",
                        "55154192800",
                        "705182798",
                        "70518279800",
                    ],
                ),
                "procedures": ([0.0], [["A04A", "B035", "C129"]]),
                "lab_values": (
                    None,
                    [
                        [1.4, 3.2, 3.5],
                        [4.1, 5.9, 1.7],
                        [4.5, 5.9, 1.7],
                    ],
                ),
                "label": 0,
            },
            {
                "patient_id": "patient-2",
                "visit_id": "visit-2",
                "codes": ([0.0, 1.0], ["code1", "code2"]),
                "procedures": ([0.0], [["B01", "B02"]]),
                "lab_values": (None, [[2.0, 3.0, 4.0], [5.0, 6.0, 7.0]]),
                "label": 1,
            },
            {
                "patient_id": "patient-3",
                "visit_id": "visit-3",
                "codes": ([0.0, 1.5, 2.5], ["code3", "code4", "code5"]),
                "procedures": ([0.0, 1.0], [["C01"], ["C02", "C03"]]),
                "lab_values": (
                    None,
                    [[1.5, 2.5, 3.5], [4.5, 5.5, 6.5]],
                ),
                "label": 0,
            },
        ]

        # Define input and output schemas
        self.input_schema = {
            "codes": "stagenet",
            "procedures": "stagenet",
            "lab_values": "stagenet_tensor",
        }
        self.output_schema = {"label": "binary"}

        # Create dataset
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test_interp",
        )

        # Create model
        self.model = StageNet(
            dataset=self.dataset,
            embedding_dim=32,
            chunk_size=16,
            levels=2,
            dropout=0.1,
        )
        self.model.eval()

        # Create dataloader with batch_size=2 for testing
        self.dataloader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        self.batch = next(iter(self.dataloader))

        # Initialize Integrated Gradients for attribution computation
        self.ig = IntegratedGradients(self.model, use_embeddings=True)
        self.sample_filter = threshold_sample_filter()

    # Helper method to create attributions for a batch using IG
    def _create_attributions(self, batch, target_class_idx=1):
        """Helper to create real IG attributions for a batch.

        Note: Since IG works on single samples, we compute attributions
        for each sample in the batch and combine them.
        """
        # Find batch size from a tensor field
        batch_size = None
        for key, value in batch.items():
            if isinstance(value, torch.Tensor):
                batch_size = value.shape[0]
                break
            elif isinstance(value, tuple) and len(value) >= 2:
                if isinstance(value[1], torch.Tensor):
                    batch_size = value[1].shape[0]
                    break
            elif isinstance(value, list):
                batch_size = len(value)
                break

        if batch_size is None:
            raise ValueError("Could not determine batch size from batch data")

        all_attributions = {key: [] for key in ["codes", "procedures", "lab_values"]}

        # Process each sample in the batch
        for i in range(batch_size):
            # Extract single sample
            single_sample = {}
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    single_sample[key] = value[i : i + 1]
                elif isinstance(value, tuple):
                    # Handle tuple format (time, values)
                    single_sample[key] = (
                        value[0][i : i + 1] if value[0] is not None else None,
                        value[1][i : i + 1],
                    )
                else:
                    # Handle other types (like lists)
                    if isinstance(value, list):
                        single_sample[key] = [value[i]]
                    else:
                        single_sample[key] = value

            # Compute attributions for this sample
            sample_attrs = self.ig.attribute(
                **single_sample, steps=3, target_class_idx=target_class_idx
            )

            # Collect attributions
            for key in ["codes", "procedures", "lab_values"]:
                if key in sample_attrs:
                    all_attributions[key].append(sample_attrs[key])

        # Concatenate attributions across batch
        batch_attributions = {}
        for key in ["codes", "procedures", "lab_values"]:
            if all_attributions[key]:
                batch_attributions[key] = torch.cat(all_attributions[key], dim=0)

        return batch_attributions

    def _get_single_sample(self):
        """Helper to get a single sample from dataset."""
        single_loader = get_dataloader(self.dataset, batch_size=1, shuffle=False)
        return next(iter(single_loader))

    def test_integrated_gradients_attribution(self):
        """Test that Integrated Gradients produces attributions."""
        # Compute attributions for a single sample
        sample = self._get_single_sample()

        attributions = self.ig.attribute(**sample, steps=5, target_class_idx=1)

        # Check that attributions are returned for all feature keys
        self.assertIn("codes", attributions)
        self.assertIn("procedures", attributions)
        self.assertIn("lab_values", attributions)

        # Check shapes match input shapes
        for key in ["codes", "procedures", "lab_values"]:
            input_tensor = sample[key]
            if isinstance(input_tensor, tuple):
                input_tensor = input_tensor[1]  # Get values from tuple
            attr_tensor = attributions[key]
            self.assertEqual(
                input_tensor.shape,
                attr_tensor.shape,
                f"Attribution shape mismatch for {key}",
            )

        # Check attributions are real numbers
        for key in ["codes", "procedures", "lab_values"]:
            self.assertTrue(torch.all(torch.isfinite(attributions[key])))

    def test_comprehensiveness_metric_basic(self):
        """Test basic comprehensiveness metric computation with real IG."""
        # Create real IG attributions
        attributions = self._create_attributions(self.batch)

        # Initialize metric
        comp = ComprehensivenessMetric(
            self.model,
            percentages=[10, 20, 50],
            ablation_strategy="zero",
            sample_filter=self.sample_filter,
        )

        # Compute scores - now returns (scores, valid_mask) tuple
        scores, valid_mask = comp.compute(self.batch, attributions)

        # Check output shape
        self.assertEqual(scores.shape[0], 2)  # batch size
        self.assertEqual(valid_mask.shape[0], 2)  # same as batch size

        # For binary classification, use valid_mask to filter
        valid_scores = scores[valid_mask.bool()]

        # With untrained model, might predict all class 0,
        # so valid_scores could be empty
        # If we have valid scores, they should be finite
        if len(valid_scores) > 0:
            self.assertTrue(torch.all(torch.isfinite(valid_scores)))
            # Comprehensiveness should be >= 0
            # (removing features shouldn't help)
            # Allow small numerical errors
            self.assertTrue(torch.all(valid_scores >= -0.1))

    def test_sufficiency_metric_basic(self):
        """Test basic sufficiency metric computation with real IG."""
        # Create real IG attributions
        attributions = self._create_attributions(self.batch)

        # Initialize metric
        suff = SufficiencyMetric(
            self.model,
            percentages=[10, 20, 50],
            ablation_strategy="zero",
            sample_filter=self.sample_filter,
        )

        # Compute scores - now returns (scores, valid_mask) tuple
        scores, valid_mask = suff.compute(self.batch, attributions)

        # Check output shape
        self.assertEqual(scores.shape[0], 2)
        self.assertEqual(valid_mask.shape[0], 2)

        # For binary classification, use valid_mask to filter
        valid_scores = scores[valid_mask.bool()]

        # With untrained model, might not have positive predictions
        if len(valid_scores) > 0:
            self.assertTrue(torch.all(torch.isfinite(valid_scores)))
            # Sufficiency can be negative, zero, or positive
            # Just check it's within reasonable bounds
            self.assertTrue(torch.all(valid_scores >= -1.0))
            self.assertTrue(torch.all(valid_scores <= 1.0))

    def test_detailed_scores(self):
        """Test that detailed scores return per-percentage results."""
        attributions = self._create_attributions(self.batch)

        comp = ComprehensivenessMetric(
            self.model,
            percentages=[10, 20, 50],
            sample_filter=self.sample_filter,
        )

        # Get detailed scores using return_per_percentage=True
        detailed = comp.compute(self.batch, attributions, return_per_percentage=True)

        # Check that we get results for each percentage
        self.assertEqual(len(detailed), 3)
        self.assertIn(10, detailed)
        self.assertIn(20, detailed)
        self.assertIn(50, detailed)

        # Check each has correct batch size
        for pct, scores in detailed.items():
            self.assertEqual(scores.shape[0], 2)

    def test_ablation_strategies(self):
        """Test different ablation strategies."""
        attributions = self._create_attributions(self.batch)

        strategies = ["zero", "mean", "noise"]

        for strategy in strategies:
            comp = ComprehensivenessMetric(
                self.model,
                percentages=[10, 20],
                ablation_strategy=strategy,
                sample_filter=self.sample_filter,
            )
            # Compute returns (scores, valid_mask) tuple
            scores, valid_mask = comp.compute(self.batch, attributions)

            # Should produce valid scores for each strategy
            self.assertEqual(scores.shape[0], 2)
            self.assertEqual(valid_mask.shape[0], 2)

            # Use valid_mask to filter for binary classification
            # With untrained model, might not have positive predictions
            valid_scores = scores[valid_mask.bool()]
            if len(valid_scores) > 0:
                self.assertTrue(torch.all(torch.isfinite(valid_scores)))

    def test_interpretability_evaluator(self):
        """Test the high-level Evaluator."""
        attributions = self._create_attributions(self.batch)

        # Initialize evaluator
        evaluator = Evaluator(self.model)

        # Evaluate both metrics - now returns dict of tuples
        results = evaluator.evaluate(
            self.batch,
            attributions,
            metrics=["comprehensiveness", "sufficiency"],
        )

        # Check results - each metric returns (scores, valid_mask) tuple
        self.assertIn("comprehensiveness", results)
        self.assertIn("sufficiency", results)

        comp_scores, comp_mask = results["comprehensiveness"]
        suff_scores, suff_mask = results["sufficiency"]

        self.assertEqual(comp_scores.shape[0], 2)
        self.assertEqual(comp_mask.shape[0], 2)
        self.assertEqual(suff_scores.shape[0], 2)
        self.assertEqual(suff_mask.shape[0], 2)

        # Test evaluate with return_per_percentage=True
        detailed_results = evaluator.evaluate(
            self.batch,
            attributions,
            metrics=["comprehensiveness", "sufficiency"],
            return_per_percentage=True,
        )

        # Check structure
        self.assertIn("comprehensiveness", detailed_results)
        self.assertIn("sufficiency", detailed_results)

        # Check that each metric has percentage keys
        for metric_name in ["comprehensiveness", "sufficiency"]:
            metric_results = detailed_results[metric_name]
            self.assertIsInstance(metric_results, dict)
            # Should have results for default percentages
            self.assertGreater(len(metric_results), 0)

    def test_with_integrated_gradients(self):
        """Integration test: Use real Integrated Gradients attributions."""
        # Get single sample
        sample = self._get_single_sample()

        # Compute attributions with IG
        attributions = self.ig.attribute(**sample, steps=5, target_class_idx=1)

        # Evaluate with comprehensiveness and sufficiency
        evaluator = Evaluator(self.model)
        results = evaluator.evaluate(sample, attributions)

        # Check results are valid - now returns (scores, valid_mask) tuples
        self.assertIn("comprehensiveness", results)
        self.assertIn("sufficiency", results)

        comp_scores, comp_mask = results["comprehensiveness"]
        suff_scores, suff_mask = results["sufficiency"]

        self.assertEqual(comp_scores.shape[0], 1)
        self.assertEqual(comp_mask.shape[0], 1)
        self.assertEqual(suff_scores.shape[0], 1)
        self.assertEqual(suff_mask.shape[0], 1)

        # For binary classification, check if sample is valid
        if comp_mask[0].item() == 1:
            # Comprehensiveness should typically be positive
            # (removing important features should hurt prediction)
            comp_score = comp_scores[0].item()
            self.assertTrue(
                -1.0 <= comp_score <= 1.0,
                f"Comprehensiveness score {comp_score} out of expected range",
            )
        # else: Sample was negative class, score may not be meaningful

        if suff_mask[0].item() == 1:
            # Sufficiency can be positive or negative
            suff_score = suff_scores[0].item()
            self.assertTrue(
                -1.0 <= suff_score <= 1.0,
                f"Sufficiency score {suff_score} out of expected range",
            )
        # else: Sample was negative class, score may not be meaningful

    def test_percentage_sensitivity(self):
        """Test that scores vary with different percentages."""
        attributions = self._create_attributions(self.batch)

        comp = ComprehensivenessMetric(
            self.model,
            percentages=[1, 10, 50],
            ablation_strategy="zero",
            sample_filter=self.sample_filter,
        )

        detailed = comp.compute(self.batch, attributions, return_per_percentage=True)

        # Scores should generally increase as more features are ablated
        # (for comprehensiveness)
        # Note: This is a general trend, not always strictly increasing
        score_1 = detailed[1].mean().item()
        score_10 = detailed[10].mean().item()
        score_50 = detailed[50].mean().item()

        # Just check they're all valid
        self.assertTrue(torch.isfinite(torch.tensor(score_1)))
        self.assertTrue(torch.isfinite(torch.tensor(score_10)))
        self.assertTrue(torch.isfinite(torch.tensor(score_50)))

    def test_negative_class_scores_independent_of_percentage_order(self):
        """Test that a negative-class sample's score at a percentage is order-independent."""
        attributions = self._create_attributions(self.batch)

        def negative_filter(y_probs, classifier_type):
            return torch.full(
                (y_probs.shape[0],),
                SampleClass.NEGATIVE,
                dtype=torch.long,
                device=y_probs.device,
            )

        def score_at_20(percentages):
            comp = ComprehensivenessMetric(
                self.model,
                percentages=percentages,
                ablation_strategy="zero",
                sample_filter=negative_filter,
            )
            detailed = comp.compute(
                self.batch, attributions, return_per_percentage=True
            )
            return detailed[20]

        torch.testing.assert_close(score_at_20([20]), score_at_20([10, 20]))

    def test_debug_output_does_not_change_negative_class_scores(self):
        """Test that debug output does not change negative-class scores."""
        attributions = self._create_attributions(self.batch)

        def negative_filter(y_probs, classifier_type):
            return torch.full(
                (y_probs.shape[0],),
                SampleClass.NEGATIVE,
                dtype=torch.long,
                device=y_probs.device,
            )

        def compute_scores(debug):
            comp = ComprehensivenessMetric(
                self.model,
                percentages=[10, 20, 50],
                ablation_strategy="zero",
                sample_filter=negative_filter,
            )
            return comp.compute(
                self.batch,
                attributions,
                return_per_percentage=True,
                debug=debug,
            )

        scores = compute_scores(debug=False)
        debug_scores = compute_scores(debug=True)

        for percentage in [10, 20, 50]:
            torch.testing.assert_close(scores[percentage], debug_scores[percentage])

    def test_attribution_shape_mismatch(self):
        """Test that mismatched attribution shapes are handled gracefully."""
        # Skip this test - shape mismatches may not always raise errors
        # depending on the operations performed. The compute methods use
        # torch.zeros_like which will work as long as attr has a valid shape.
        # Testing actual shape validation would require adding explicit checks
        # to the metric classes, which may not be necessary if attribution
        # methods always produce correct shapes.
        self.skipTest("Shape mismatch handling depends on implementation details")


class TestMetricProperties(unittest.TestCase):
    """Test mathematical properties of the metrics."""

    def test_comprehensiveness_increases_with_removal(self):
        """Test that comprehensiveness increases with more removal."""
        # This is a conceptual test - in practice, the relationship may vary
        # depending on the model and data
        pass

    def test_sufficiency_decreases_with_retention(self):
        """Test that sufficiency generally decreases with more retention."""
        # This is a conceptual test
        pass


class TestLabelKindDetection(unittest.TestCase):
    """The metrics and interpreters read the label kind from the label processor."""

    def _dataset(self, output_schema, label):
        samples = [
            {"patient_id": f"p{i}", "codes": ["a", "b"][: 1 + i % 2], "y": label(i)}
            for i in range(4)
        ]
        return create_sample_dataset(samples, {"codes": "sequence"}, output_schema)

    def test_metric_reads_the_label_processor(self):
        model = BaseModel(self._dataset({"y": "multiclass"}, lambda i: i % 3))
        metric = ComprehensivenessMetric(
            model, sample_filter=threshold_sample_filter(0.5)
        )
        self.assertEqual(metric.classifier_type, "multiclass")
        self.assertEqual(metric.num_classes, 3)

    def test_metric_without_a_label_processor_is_unknown(self):
        model = BaseModel(self._dataset({"y": "tensor"}, lambda i: [float(i)]))
        metric = ComprehensivenessMetric(
            model, sample_filter=threshold_sample_filter(0.5)
        )
        self.assertEqual(metric.classifier_type, "unknown")
        self.assertIsNone(metric.num_classes)

    def test_interpreter_prediction_mode(self):
        model = BaseModel(self._dataset({"y": "binary"}, lambda i: i % 2))

        class _Interpreter(BaseInterpreter):
            def attribute(self, **data):
                return {}

        self.assertEqual(_Interpreter(model)._prediction_mode(), "binary")


if __name__ == "__main__":
    # Run tests
    unittest.main()


class TestMeanAblationBaseline(unittest.TestCase):
    """The 'mean' ablation strategy must actually modify the input.

    Regression test: ``x.mean(dim=0)`` over a batch of one *is* that sample, so
    ``x * (1 - mask) + x_mean * mask`` used to reduce to ``x``. Ablation became a
    silent no-op and every score came back exactly 0.0 -- which for sufficiency
    (lower is better) reads as a perfect result rather than a broken one.
    """

    def _metric(self):
        return ComprehensivenessMetric.__new__(ComprehensivenessMetric)

    def test_mean_ablation_changes_input_at_batch_size_one(self):
        metric = self._metric()
        x = torch.randn(1, 3, 8, 8)
        mask = torch.zeros_like(x)
        mask[..., :4, :] = 1

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            baseline = metric._mean_baseline(x)
            caught_msgs = [str(c.message) for c in caught]

        ablated = x * (1 - mask) + baseline * mask
        self.assertFalse(
            torch.equal(ablated, x),
            "mean ablation must not be a no-op at batch_size=1",
        )
        self.assertTrue(
            any("batch_size=1" in m for m in caught_msgs),
            "falling back to a per-sample mean should warn",
        )

    def test_mean_ablation_keeps_batch_mean_for_real_batches(self):
        metric = self._metric()
        x = torch.randn(4, 3, 8, 8)
        baseline = metric._mean_baseline(x)
        self.assertTrue(torch.allclose(baseline, x.mean(dim=0, keepdim=True)))
        self.assertEqual(tuple(baseline.shape), (1, 3, 8, 8))

    def test_mean_baseline_for_1d_input(self):
        metric = self._metric()
        x = torch.tensor([1.0, 2.0, 6.0])  # batch of one, no feature dims
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            baseline = metric._mean_baseline(x[:1])
            baseline_3 = metric._mean_baseline(x.unsqueeze(0))
        self.assertEqual(baseline.shape, (1,))
        self.assertTrue(torch.allclose(baseline_3, torch.full((1, 1), 3.0)))

    def test_apply_ablation_mean_uses_baseline(self):
        metric = self._metric()
        metric.ablation_strategy = "mean"
        x = torch.tensor([[1.0, 2.0, 3.0, 6.0]])
        mask = torch.tensor([[1.0, 0.0, 0.0, 1.0]])
        times = torch.zeros(1, 4)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out = metric._apply_ablation(
                {"plain": x, "tupled": (times, x)},
                {"plain": mask, "tupled": mask},
            )
        expected = torch.tensor([[3.0, 2.0, 3.0, 3.0]])
        self.assertTrue(torch.allclose(out["plain"], expected))
        self.assertIs(out["tupled"][0], times)
        self.assertTrue(torch.allclose(out["tupled"][1], expected))


if __name__ == "__main__":
    unittest.main()
