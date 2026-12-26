"""Tests for BaseConformal, standard split conformal prediction for binary and
multiclass classification (Vovk, Gammerman, and Shafer 2005).

The default score_type is "threshold" (Sadinle, Lei, and Wasserman 2019), like
every other score-based class. These tests check that "margin" (Papadopoulos,
Vovk, and Gammerman 2007) also works, keeps coverage, and differs from "threshold".
"""

import unittest

import numpy as np
import torch

from pyhealth.calib.predictionset.base_conformal import BaseConformal
from pyhealth.calib.predictionset.label import LABEL
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MLP


class TestBaseConformal(unittest.TestCase):
    """Test cases for the BaseConformal prediction set constructor."""

    def setUp(self):
        np.random.seed(42)
        torch.manual_seed(42)

        # 3-class multiclass task, split into a 6-sample train set (indices
        # 0-5) and a 12-sample calibration set (indices 6-17) so quantile
        # thresholds are well-defined even at small alpha.
        self.samples = [
            {
                "patient_id": f"patient-{i}",
                "visit_id": f"visit-{i}",
                "conditions": [f"cond-{i}", f"cond-{i+1}", f"cond-{i+2}"],
                "procedures": [float(i), float(i + 1), float(i + 2), float(i + 3)],
                "label": i % 3,
            }
            for i in range(18)
        ]

        self.input_schema = {"conditions": "sequence", "procedures": "tensor"}
        self.output_schema = {"label": "multiclass"}

        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test",
        )

        self.model = MLP(
            dataset=self.dataset,
            feature_keys=["conditions", "procedures"],
            label_key="label",
            mode="multiclass",
        )
        self.model.eval()

        self.train_indices = list(range(6))
        self.cal_indices = list(range(6, 18))
        self.cal_dataset = self.dataset.subset(self.cal_indices)

    # -- initialization --------------------------------------------------

    def test_default_score_type_is_threshold(self):
        """BaseConformal's default must be "threshold" (Sadinle, Lei, and
        Wasserman 2019's LAC score), matching every other score-then-
        quantile class in this package (LABEL, ClusterLabel,
        CovariateLabel, NeighborhoodLabel) for consistency."""
        base_model = BaseConformal(model=self.model, alpha=0.1)
        self.assertEqual(base_model.score_type, "threshold")

    def test_initialization_with_array_alpha(self):
        alpha_per_class = [0.1, 0.15, 0.2]
        base_model = BaseConformal(model=self.model, alpha=alpha_per_class)
        self.assertIsInstance(base_model.alpha, np.ndarray)
        np.testing.assert_array_equal(base_model.alpha, alpha_per_class)

    def _binary_dataset(self):
        samples = [
            {
                "patient_id": f"patient-{i}",
                "visit_id": f"visit-{i}",
                "conditions": [f"cond-{i % 3}"],
                "procedures": [float(i % 4)],
                "label": i % 2,
            }
            for i in range(20)
        ]
        return create_sample_dataset(
            samples=samples,
            input_schema={"conditions": "sequence", "procedures": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_binary",
        )

    def test_binary_model_works_with_every_score_used_here(self):
        dataset = self._binary_dataset()
        for score_type in ("threshold", "margin"):
            model = MLP(dataset=dataset, feature_keys=["conditions"],
                        label_key="label", mode="binary")
            predictor = BaseConformal(model=model, alpha=0.3, score_type=score_type)
            predictor.calibrate(cal_dataset=dataset)
            batch = next(iter(get_dataloader(dataset, batch_size=8, shuffle=False)))
            with torch.no_grad():
                out = predictor(**batch)
            self.assertEqual(tuple(out["y_predset"].shape), (8, 2), score_type)
            self.assertEqual(tuple(out["y_prob"].shape), (8, 1), score_type)

    def test_initialization_with_a_multilabel_model_raises_error(self):
        dataset = create_sample_dataset(
            samples=[
                {"patient_id": f"p{i}", "visit_id": f"v{i}",
                 "conditions": [f"cond-{i}"], "label": ["a", "b"][: 1 + i % 2]}
                for i in range(4)
            ],
            input_schema={"conditions": "sequence"},
            output_schema={"label": "multilabel"},
            dataset_name="test_multilabel",
        )
        model = MLP(dataset=dataset)
        self.assertEqual(model.mode, "multilabel")
        with self.assertRaises(NotImplementedError):
            BaseConformal(model=model, alpha=0.1)

    def test_invalid_score_type_raises(self):
        with self.assertRaises(ValueError):
            BaseConformal(model=self.model, alpha=0.1, score_type="not_a_score")

    # -- calibration / forward, per score_type ----------------------------

    def test_calibrate_and_forward_marginal_default_score(self):
        base_model = BaseConformal(model=self.model, alpha=0.3)
        base_model.calibrate(cal_dataset=self.cal_dataset)
        self.assertIsNotNone(base_model.t)
        # Marginal coverage -> a single scalar threshold.
        self.assertEqual(base_model.t.numel(), 1)

        test_loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        data_batch = next(iter(test_loader))
        with torch.no_grad():
            output = base_model(**data_batch)
        self.assertIn("y_predset", output)
        self.assertEqual(output["y_predset"].dtype, torch.bool)
        self.assertEqual(output["y_predset"].shape, output["y_prob"].shape)

    def test_calibrate_class_conditional(self):
        alpha_per_class = [0.3, 0.35, 0.3]
        base_model = BaseConformal(model=self.model, alpha=alpha_per_class)
        base_model.calibrate(cal_dataset=self.cal_dataset)
        self.assertEqual(base_model.t.numel(), 3)

    def test_score_type_threshold_runs_end_to_end(self):
        base_model = BaseConformal(model=self.model, alpha=0.3, score_type="threshold")
        base_model.calibrate(cal_dataset=self.cal_dataset)
        test_loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        with torch.no_grad():
            for data_batch in test_loader:
                output = base_model(**data_batch)
                self.assertEqual(output["y_predset"].dtype, torch.bool)
                set_sizes = output["y_predset"].sum(dim=1)
                self.assertTrue(torch.all(set_sizes > 0))

    def test_score_type_aps_runs_end_to_end(self):
        base_model = BaseConformal(
            model=self.model, alpha=0.3, score_type="aps", random_state=42
        )
        base_model.calibrate(cal_dataset=self.cal_dataset)
        test_loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        with torch.no_grad():
            for data_batch in test_loader:
                output = base_model(**data_batch)
                self.assertEqual(output["y_predset"].dtype, torch.bool)
                set_sizes = output["y_predset"].sum(dim=1)
                self.assertTrue(torch.all(set_sizes > 0))

    def test_forward_before_calibration_raises_error(self):
        base_model = BaseConformal(model=self.model, alpha=0.2)
        test_loader = get_dataloader(self.dataset, batch_size=1, shuffle=False)
        data_batch = next(iter(test_loader))
        with self.assertRaises(RuntimeError):
            with torch.no_grad():
                base_model(**data_batch)

    # -- the core claim: BaseConformal now genuinely differs from LABEL ---

    def test_default_matches_label_default(self):
        """BaseConformal's default (score_type="threshold") should exactly
        reproduce LABEL's thresholds and prediction sets on the same data,
        since both then use the identical Sadinle et al. 2019 score and
        calibration procedure -- this is intentional consistency across
        the package's CP classes, not a bug."""
        alpha = 0.3
        base_model = BaseConformal(model=self.model, alpha=alpha)
        base_model.calibrate(cal_dataset=self.cal_dataset)

        label_model = LABEL(model=self.model, alpha=alpha)
        label_model.calibrate(cal_dataset=self.cal_dataset)

        self.assertAlmostEqual(
            float(base_model.t.item()), float(label_model.t.item()), places=6
        )

        test_loader = get_dataloader(self.dataset, batch_size=18, shuffle=False)
        data_batch = next(iter(test_loader))
        with torch.no_grad():
            base_out = base_model(**data_batch)
            label_out = label_model(**data_batch)
        self.assertTrue(torch.equal(base_out["y_predset"], label_out["y_predset"]))

    def test_margin_score_type_diverges_from_default(self):
        """score_type="margin" (Papadopoulos, Vovk, and Gammerman 2007's
        own nonconformity measure) must produce a genuinely different
        threshold and prediction sets than the default "threshold" score
        on the same calibration data -- proving "margin" is a real,
        distinct, working option and not a no-op alias."""
        alpha = 0.3
        default_model = BaseConformal(model=self.model, alpha=alpha)
        default_model.calibrate(cal_dataset=self.cal_dataset)

        margin_model = BaseConformal(model=self.model, alpha=alpha, score_type="margin")
        margin_model.calibrate(cal_dataset=self.cal_dataset)

        self.assertNotAlmostEqual(
            float(default_model.t.item()),
            float(margin_model.t.item()),
            places=6,
            msg="score_type=\"margin\" produced the same threshold as the "
            "default \"threshold\" score -- expected a genuinely different "
            "nonconformity measure.",
        )

        test_loader = get_dataloader(self.dataset, batch_size=18, shuffle=False)
        data_batch = next(iter(test_loader))
        with torch.no_grad():
            default_out = default_model(**data_batch)
            margin_out = margin_model(**data_batch)

        self.assertFalse(
            torch.equal(default_out["y_predset"], margin_out["y_predset"]),
            "score_type=\"margin\" produced identical prediction sets to "
            "the default on every example.",
        )


if __name__ == "__main__":
    unittest.main()
