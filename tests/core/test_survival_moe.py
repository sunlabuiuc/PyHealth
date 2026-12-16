"""Synthetic correctness tests for SurvivalMoE.

Author: Shuxian Xu (NetID: sx30).
Paper: `Let the Experts Speak: Improving Survival Prediction & Calibration
via Mixture-of-Experts Heads <https://proceedings.mlr.press/v297/morrill26a.html>`_.
"""

import math
import unittest

import torch
from torch.utils.data import DataLoader

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import SurvivalMoE, SurvivalMoEModel
from pyhealth.trainer import Trainer


class SurvivalMoETest(unittest.TestCase):
    @staticmethod
    def _known_pmf_model():
        model = SurvivalMoE(
            input_dim=1,
            num_time_bins=3,
            hidden_dim=2,
            num_experts=2,
        )
        with torch.no_grad():
            # Equal routing mixes these two PMFs into [0.2, 0.3, 0.5].
            model.router.weight.zero_()
            model.expert_logits.copy_(
                torch.tensor([[0.1, 0.2, 0.7], [0.3, 0.4, 0.3]]).log()
            )
        return model

    def test_event_nll_matches_known_pmf_by_hand(self):
        model = self._known_pmf_model()
        for bin_index, event_mass in enumerate((0.2, 0.3, 0.5)):
            with self.subTest(bin_index=bin_index):
                output = model(
                    torch.zeros(1, 1),
                    torch.tensor([bin_index]),
                    torch.tensor([True]),
                )
                torch.testing.assert_close(
                    output["pmf"],
                    torch.tensor([[0.2, 0.3, 0.5]]),
                )
                self.assertAlmostEqual(
                    output["nll"].item(), -math.log(event_mass), places=6
                )

    def test_censored_nll_uses_inclusive_tail_by_hand(self):
        model = self._known_pmf_model()
        # The inclusive tails are [0.2 + 0.3 + 0.5, 0.3 + 0.5, 0.5].
        for bin_index, survival_mass in enumerate((1.0, 0.8, 0.5)):
            with self.subTest(bin_index=bin_index):
                output = model(
                    torch.zeros(1, 1),
                    torch.tensor([bin_index]),
                    torch.tensor([False]),
                )
                torch.testing.assert_close(
                    output["survival"],
                    torch.tensor([[1.0, 0.8, 0.5]]),
                )
                self.assertAlmostEqual(
                    output["nll"].item(),
                    -math.log(survival_mass),
                    places=6,
                )

    def test_mixed_event_and_censoring_nll_is_mean_by_hand(self):
        model = self._known_pmf_model()
        output = model(
            torch.zeros(2, 1),
            torch.tensor([1, 1]),
            torch.tensor([True, False]),
        )
        # Event likelihood is 0.3; censoring likelihood is 0.3 + 0.5 = 0.8.
        expected_nll = -(math.log(0.3) + math.log(0.8)) / 2
        self.assertAlmostEqual(output["nll"].item(), expected_nll, places=6)

    def test_pyhealth_base_model_forward_and_trainer(self):
        samples = [
            {
                "features": [float(index), 1.0, -1.0],
                "duration_bin": index % 4,
                "event": index % 2,
            }
            for index in range(4)
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"features": "tensor"},
            output_schema={
                "duration_bin": ("tensor", {"dtype": torch.int64}),
                "event": ("tensor", {"dtype": torch.int64}),
            },
            in_memory=True,
        )
        model = SurvivalMoEModel(
            dataset=dataset,
            input_dim=3,
            num_time_bins=4,
            hidden_dim=8,
            num_experts=2,
            time_grid=[10.0, 20.0, 30.0, 40.0],
        )
        batch = next(iter(DataLoader(dataset, batch_size=4)))
        output = model(**batch)

        self.assertIsNone(model.mode)
        self.assertEqual(tuple(output["pmf"].shape), (4, 4))
        self.assertEqual(tuple(output["y_prob"].shape), (4, 4))
        self.assertEqual(tuple(output["y_true"].shape), (4, 2))
        self.assertTrue(torch.isfinite(output["loss"]))
        torch.testing.assert_close(
            model.time_grid,
            torch.tensor([10.0, 20.0, 30.0, 40.0]),
        )

        trainer = Trainer(model, device="cpu", enable_logging=False)
        trainer.train(DataLoader(dataset, batch_size=4), epochs=1)

    def test_pmf_and_survival_shapes_and_constraints(self):
        model = SurvivalMoE(
            input_dim=6,
            num_time_bins=12,
            hidden_dim=15,
            num_experts=4,
            expert_type="fixed",
        )
        output = model(torch.randn(5, 6))

        self.assertEqual(tuple(output["pmf"].shape), (5, 12))
        self.assertEqual(tuple(output["survival"].shape), (5, 12))
        self.assertEqual(tuple(output["routing"].shape), (5, 4))
        torch.testing.assert_close(
            output["pmf"].sum(dim=1),
            torch.ones(5),
        )
        self.assertTrue(torch.all(output["pmf"] > 0))
        self.assertTrue(
            torch.all(output["survival"][:, :-1] >= output["survival"][:, 1:])
        )

    def test_censored_and_uncensored_loss_backpropagates(self):
        for top_k in (None, 1, 2):
            model = SurvivalMoE(
                input_dim=4,
                num_time_bins=9,
                hidden_dim=12,
                num_experts=3,
                top_k=top_k,
            )
            output = model(
                torch.randn(6, 4),
                torch.tensor([0, 1, 3, 5, 6, 8]),
                torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.bool),
            )

            self.assertTrue(torch.isfinite(output["loss"]))
            self.assertTrue(torch.isfinite(output["nll"]))
            output["loss"].backward()
            self.assertTrue(
                any(
                    parameter.grad is not None and torch.isfinite(parameter.grad).all()
                    for parameter in model.parameters()
                )
            )

    def test_top_k_router_uses_only_selected_experts(self):
        model = SurvivalMoE(
            input_dim=5,
            num_time_bins=10,
            hidden_dim=16,
            num_experts=4,
            expert_type="fixed",
            top_k=2,
        )
        routing = model(torch.randn(7, 5))["routing"]

        self.assertTrue(torch.all((routing > 0).sum(dim=1) <= 2))
        torch.testing.assert_close(routing.sum(dim=1), torch.ones(7))

    def test_top_one_router_keeps_a_training_gradient(self):
        model = SurvivalMoE(
            input_dim=5,
            num_time_bins=10,
            hidden_dim=16,
            num_experts=4,
            expert_type="fixed",
            top_k=1,
        )
        output = model(
            torch.randn(7, 5),
            torch.tensor([0, 1, 2, 3, 4, 5, 6]),
            torch.tensor([True, False, True, False, True, False, True]),
        )
        output["loss"].backward()

        self.assertIsNotNone(model.router.weight.grad)
        self.assertTrue(torch.any(model.router.weight.grad != 0))

    def test_removed_modes_point_to_existing_model(self):
        for expert_type in ("personalized", "mtlr"):
            with (
                self.subTest(expert_type=expert_type),
                self.assertRaisesRegex(ValueError, "Use PersonalizedSurvivalMoE"),
            ):
                SurvivalMoE(input_dim=4, num_time_bins=3, expert_type=expert_type)

    @staticmethod
    def _dataset(input_keys=("features",), output_keys=("duration_bin", "event")):
        return create_sample_dataset(
            samples=[
                {
                    **{key: [0.0, 1.0] for key in input_keys},
                    **{key: 0 for key in output_keys},
                }
            ],
            input_schema={key: "tensor" for key in input_keys},
            output_schema={
                key: ("tensor", {"dtype": torch.int64}) for key in output_keys
            },
            in_memory=True,
        )

    def test_wrapper_rejects_incompatible_schema(self):
        cases = (
            (self._dataset(input_keys=()), {}, "must define a feature"),
            (self._dataset(input_keys=("features", "other")), {}, "exactly one"),
            (self._dataset(), {"feature_key": "unknown"}, "Unknown feature_key"),
            (self._dataset(output_keys=("event",)), {}, "must include 'duration_bin'"),
            (self._dataset(output_keys=("duration_bin",)), {}, "must include 'event'"),
        )
        for dataset, kwargs, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                SurvivalMoEModel(dataset, input_dim=2, num_time_bins=3, **kwargs)

    def test_wrapper_rejects_invalid_time_grid(self):
        dataset = self._dataset()
        for grid in (
            [1.0, 2.0],
            [[1.0, 2.0, 3.0]],
            [1.0, 1.0, 3.0],
            [3.0, 2.0, 1.0],
            [1.0, float("nan"), 3.0],
            [1.0, 2.0, float("inf")],
        ):
            with (
                self.subTest(grid=grid),
                self.assertRaisesRegex(ValueError, "time_grid"),
            ):
                SurvivalMoEModel(
                    dataset,
                    input_dim=2,
                    num_time_bins=3,
                    time_grid=grid,
                )

    def test_wrapper_validates_batch_inputs(self):
        model = SurvivalMoEModel(self._dataset(), input_dim=2, num_time_bins=3)
        features = torch.zeros(2, 2)
        labels = torch.zeros(2, dtype=torch.int64)
        cases = (
            ({}, ValueError, "Missing feature batch"),
            ({"features": [[0.0, 1.0]]}, TypeError, "dense feature batch"),
            ({"features": features, "duration_bin": labels}, ValueError, "together"),
            ({"features": features, "event": labels}, ValueError, "together"),
            (
                {"features": features, "duration_bin": [0, 1], "event": labels},
                TypeError,
                "Survival labels",
            ),
            (
                {"features": features, "duration_bin": labels, "event": [0, 1]},
                TypeError,
                "Survival labels",
            ),
        )
        for batch, exception, message in cases:
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(exception, message),
            ):
                model(**batch)

        output = model(features=(features,))
        self.assertNotIn("loss", output)
        torch.testing.assert_close(output["y_prob"], output["survival"])

    def test_fixed_expert_distributions_are_shared_across_patients(self):
        model = SurvivalMoE(input_dim=2, num_time_bins=3, num_experts=2)
        with torch.no_grad():
            model.expert_logits.copy_(
                torch.tensor([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]])
            )
        output = model(torch.tensor([[0.0, 1.0], [3.0, -2.0]]))
        expected = output["routing"] @ model.expert_logits.softmax(-1)
        torch.testing.assert_close(output["pmf"], expected)


if __name__ == "__main__":
    unittest.main()
