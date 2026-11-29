"""Analytical tests for the Neural Fine-Gray ablation variants.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html

Covers cause-specific (Non-Competing) training, the positive-weight
parameterizations, the log-time input and the DeepHit ranking penalty.
"""

import math
import tempfile
import unittest
from pathlib import Path

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import NeuralFineGray
from pyhealth.models.neural_fine_gray import WEIGHT_TRANSFORMS, PositiveLinear
from pyhealth.trainer import Trainer


def constant_hazard_model(hazards: tuple[float, ...], **kwargs) -> NeuralFineGray:
    """Zero every parameter and set each head to a constant hazard."""
    model = NeuralFineGray(
        None, 1, num_risks=len(hazards), hidden_dims=(), survival_dims=(), **kwargs
    )
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        for head, hazard in zip(model.outcome, hazards):
            head[0].bias.fill_(math.log(math.expm1(hazard)))
    return model


class TestWeightTransforms(unittest.TestCase):
    def test_same_initial_effective_weights_and_positivity(self) -> None:
        layers = []
        for transform in WEIGHT_TRANSFORMS:
            torch.manual_seed(3)
            layers.append(PositiveLinear(5, 4, transform))
        for layer in layers[1:]:
            torch.testing.assert_close(
                layer.weight, layers[0].weight, atol=1e-5, rtol=0
            )
            torch.testing.assert_close(layer.bias, layers[0].bias)
        features = torch.randn(3, 5)
        for layer in layers:
            self.assertTrue((layer.weight >= 0).all())
            layer(features).sum().backward()
            self.assertTrue(torch.isfinite(layer.raw_weight.grad).all())
            with torch.no_grad():
                layer.raw_weight.sub_(100 * layer.raw_weight.grad)
            self.assertTrue((layer.weight >= 0).all())
        with self.assertRaises(ValueError):
            PositiveLinear(5, 4, "abs")

    def test_models_start_identical_and_stay_monotonic(self) -> None:
        features = torch.tensor([[0.3, -1.0, 0.5], [1.5, 0.2, -0.7]])
        horizons = torch.linspace(0.0, 3.0, 7)
        curves = []
        for transform in WEIGHT_TRANSFORMS:
            torch.manual_seed(11)
            model = NeuralFineGray(
                None,
                3,
                hidden_dims=(4,),
                survival_dims=(4,),
                weight_transform=transform,
            ).eval()
            self.assertEqual(model.weight_transform, transform)
            with torch.no_grad():
                curve = model.predict_cif(features, horizons)
            self.assertTrue((torch.diff(curve, dim=1) >= -1e-10).all())
            self.assertTrue((curve.sum(2) <= 1 + 1e-10).all())
            curves.append(curve)
            output = model(features, torch.tensor([0.4, 1.2]), [1, 2])
            output["loss"].backward()
            for parameter in model.parameters():
                if parameter.numel():
                    self.assertTrue(torch.isfinite(parameter.grad).all())
        torch.testing.assert_close(curves[1], curves[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(curves[2], curves[0], atol=1e-5, rtol=0)
        with self.assertRaises(ValueError):
            NeuralFineGray(None, 3, weight_transform="abs")


class TestCauseSpecific(unittest.TestCase):
    def test_analytical_constant_hazards(self) -> None:
        model = constant_hazard_model((2.0, 3.0), cause_specific=True)
        self.assertIsNone(model.balance)
        times = torch.tensor([0.0, 0.4, 0.7], dtype=torch.float64)
        output = model([[0.0]] * 3, times, [0, 1, 2])
        cumulative = times[:, None] * torch.tensor([2.0, 3.0], dtype=torch.float64)
        torch.testing.assert_close(output["cif"], -torch.expm1(-cumulative))
        torch.testing.assert_close(output["survival"], torch.exp(-cumulative.sum(1)))
        # Sum of cause-specific log-likelihoods, each cause censoring the other.
        expected = (
            -(
                (-(2.0 + 3.0) * 0.0)
                + (math.log(2.0) - (2.0 + 3.0) * 0.4)
                + (math.log(3.0) - (2.0 + 3.0) * 0.7)
            )
            / 3
        )
        self.assertAlmostEqual(float(output["loss"]), expected, places=12)
        self.assertAlmostEqual(float(output["nll"]), expected, places=12)
        output["loss"].backward()
        self.assertTrue(torch.isfinite(model.outcome[0][0].bias.grad).all())

    def test_fewer_parameters_and_density_finite_difference(self) -> None:
        torch.manual_seed(5)
        joint = NeuralFineGray(None, 3, hidden_dims=(4,), survival_dims=(4,))
        torch.manual_seed(5)
        model = NeuralFineGray(
            None, 3, hidden_dims=(4,), survival_dims=(4,), cause_specific=True
        ).eval()
        count = lambda m: sum(p.numel() for p in m.parameters())
        self.assertLess(count(model), count(joint))
        features = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.1]])
        times = torch.tensor([0.2, 0.7], dtype=torch.float64)
        epsilon = 1e-5
        before = model(features, times - epsilon)["cif"]
        after = model(features, times + epsilon)["cif"]
        density = (after - before) / (2 * epsilon)
        survival = model(features, times)["survival"]
        # Event of cause 1: density f_1 = h_1 S_1 and the other cause's S_2,
        # so log f_1 - t m_2 = log(dF_1/dt / (1 - F_1)) + log S.
        expected = -(
            (density[:, 0] / (1 - model(features, times)["cif"][:, 0])).log()
            + survival.log()
        ).mean()
        actual = model(features, times, [1, 1])["loss"]
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_trainer_and_checkpoint(self) -> None:
        samples = [
            {
                "patient_id": f"fake-{i}",
                "features": [0.1 * i, 0.2, -0.3],
                "time": 0.2 + i / 10,
                "event": event,
            }
            for i, event in enumerate((0, 1, 2, 0))
        ]
        dataset = create_sample_dataset(
            samples, {"features": "raw"}, {"time": "raw", "event": "raw"}
        )
        model = NeuralFineGray(
            dataset, 3, hidden_dims=(4,), survival_dims=(4,), cause_specific=True
        )
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        scores = Trainer(model, device="cpu", enable_logging=False).evaluate(loader)
        self.assertTrue(math.isfinite(scores["loss"]))
        model.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pt"
            torch.save(model.state_dict(), path)
            restored = NeuralFineGray(
                None, 3, hidden_dims=(4,), survival_dims=(4,), cause_specific=True
            ).eval()
            restored.load_state_dict(torch.load(path, weights_only=True))
            features = [[0.1, 0.2, -0.3]]
            torch.testing.assert_close(
                restored.predict_cif(features, [0.5]),
                model.predict_cif(features, [0.5]),
            )


class TestLogTime(unittest.TestCase):
    def test_constant_hazard_is_unchanged_and_curves_monotonic(self) -> None:
        model = constant_hazard_model((2.0,), log_time=True)
        times = torch.tensor([0.0, 0.5, 2.0], dtype=torch.float64)
        output = model([[0.0]] * 3, times, [0, 1, 1])
        torch.testing.assert_close(output["cif"][:, 0], -torch.expm1(-2.0 * times))
        expected = -((-2.0 * 0.0) + 2 * math.log(2.0) - 2.0 * 0.5 - 2.0 * 2.0) / 3
        self.assertAlmostEqual(float(output["loss"]), expected, places=12)
        torch.manual_seed(2)
        model = NeuralFineGray(
            None, 3, hidden_dims=(4,), survival_dims=(4,), log_time=True
        ).eval()
        features = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.1]])
        curves = model.predict_cif(features, torch.linspace(0.0, 5.0, 11))
        self.assertTrue((torch.diff(curves, dim=1) >= -1e-10).all())
        self.assertTrue((curves[:, 0] == 0).all())
        times = torch.tensor([0.2, 0.7], dtype=torch.float64)
        epsilon = 1e-5
        before = model(features, times - epsilon)["cif"][:, 0]
        after = model(features, times + epsilon)["cif"][:, 0]
        expected = -((after - before) / (2 * epsilon)).log().mean()
        torch.testing.assert_close(
            model(features, times, [1, 1])["loss"], expected, atol=1e-7, rtol=1e-5
        )


class TestRankingPenalty(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = NeuralFineGray(
            None,
            3,
            hidden_dims=(4,),
            survival_dims=(4,),
            ranking_weight=0.5,
            ranking_sigma=0.1,
        ).eval()
        self.features = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.1], [1.0, 0, 0]])
        self.times = torch.tensor([0.2, 0.7, 0.5], dtype=torch.float64)

    def test_penalty_matches_pairwise_definition(self) -> None:
        output = self.model(self.features, self.times, [1, 0, 2])
        self.assertIn("ranking_penalty", output)
        with torch.no_grad():
            # Acceptable pairs: subject 0 (cause 1, t=0.2) against subjects 1 and 2
            # (later); subject 2 (cause 2, t=0.5) against subject 1 (later).
            at_first = self.model.predict_cif(self.features, [0.2])[:, 0]
            at_third = self.model.predict_cif(self.features, [0.5])[:, 0]
            terms = [
                torch.exp(-(at_first[0, 0] - at_first[1, 0]) / 0.1),
                torch.exp(-(at_first[0, 0] - at_first[2, 0]) / 0.1),
                torch.exp(-(at_third[2, 1] - at_third[1, 1]) / 0.1),
            ]
            expected = torch.stack(terms).mean()
        torch.testing.assert_close(output["ranking_penalty"], expected)
        torch.testing.assert_close(
            output["loss"], output["nll"] + 0.5 * output["ranking_penalty"]
        )
        output["loss"].backward()
        for parameter in self.model.parameters():
            if parameter.numel():
                self.assertTrue(torch.isfinite(parameter.grad).all())

    def test_zero_pairs_and_zero_weight(self) -> None:
        output = self.model(self.features, self.times, [0, 0, 0])
        self.assertEqual(float(output["ranking_penalty"]), 0.0)
        torch.testing.assert_close(output["loss"], output["nll"])
        plain = NeuralFineGray(None, 3, hidden_dims=(4,), survival_dims=(4,))
        result = plain(self.features, self.times, [1, 0, 2])
        self.assertNotIn("ranking_penalty", result)
        torch.testing.assert_close(result["loss"], result["nll"])
        for kwargs in (
            {"ranking_weight": -1.0},
            {"ranking_sigma": 0.0},
            {"ranking_weight": float("nan")},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NeuralFineGray(None, 3, **kwargs)

    def test_no_grad_validation_matches_training_loss(self) -> None:
        output = self.model(self.features, self.times, [1, 0, 2])
        with torch.no_grad():
            validation = self.model(self.features, self.times, [1, 0, 2])
        torch.testing.assert_close(output["loss"].detach(), validation["loss"])
        self.assertFalse(validation["loss"].requires_grad)


if __name__ == "__main__":
    unittest.main()
