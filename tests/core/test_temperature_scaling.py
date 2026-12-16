"""Unit tests for TemperatureScaling mult_temp Parameter registration and label-free forward."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from pyhealth.calib.calibration.temperature_scale import TemperatureScaling
from pyhealth.datasets import create_sample_dataset


class _StubModel(nn.Module):
    def __init__(self, mode: str = "multiclass", num_classes: int = 3):
        super().__init__()
        self.mode = mode
        self.num_classes = num_classes
        self.linear = nn.Linear(num_classes, num_classes)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self._dummy = nn.Parameter(torch.empty(0))
        if mode == "multiclass":
            self.label_processor = SimpleNamespace(
                activation=lambda x: torch.softmax(x, dim=-1),
                loss=nn.functional.cross_entropy,
            )
        else:
            self.label_processor = SimpleNamespace(
                activation=torch.sigmoid,
                loss=nn.functional.binary_cross_entropy_with_logits,
            )

    @property
    def device(self):
        return self._dummy.device

    def forward(self, x, label=None, **kwargs):
        if isinstance(x, list):
            x = torch.stack(x)
        x = x.to(self.device, dtype=torch.float32)
        logits = self.linear(x)
        out = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        if label is not None:
            if isinstance(label, list):
                label = torch.stack(label)
            out["y_true"] = label.to(self.device)
            out["loss"] = self.label_processor.loss(logits, out["y_true"])
        return out


class TestTemperatureScaling(unittest.TestCase):
    def test_multilabel_mult_temp_registers_parameter_in_state_dict(self):
        rng = np.random.default_rng(0)
        samples = [
            {
                "patient_id": f"p{i}",
                "x": torch.tensor(rng.normal(0.0, 1.0, size=3), dtype=torch.float32),
                "label": [str(i % 3)],
            }
            for i in range(18)
        ]
        ds = create_sample_dataset(
            samples=samples,
            input_schema={"x": "raw"},
            output_schema={"label": "multilabel"},
        )
        base = _StubModel(mode="multilabel", num_classes=3)
        cal = TemperatureScaling(base)
        cal.calibrate(ds, max_iter=5, mult_temp=True)

        self.assertIsInstance(cal.temperature, nn.Parameter)
        self.assertEqual(tuple(cal.temperature.shape), (3,))
        self.assertIn("temperature", cal.state_dict())
        self.assertEqual(tuple(cal.state_dict()["temperature"].shape), (3,))

        # Label-free inference does not raise KeyError on missing y_true
        out = cal(x=torch.randn(2, 3))
        self.assertNotIn("loss", out)
        self.assertEqual(tuple(out["y_prob"].shape), (2, 3))

        # Labeled forward computes loss
        out_labeled = cal(
            x=torch.randn(2, 3),
            label=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        )
        self.assertIn("loss", out_labeled)
        self.assertTrue(torch.isfinite(out_labeled["loss"]))

    def test_multiclass_calibrate_and_forward(self):
        rng = np.random.default_rng(1)
        samples = [
            {
                "patient_id": f"p{i}",
                "x": torch.tensor(rng.normal(0.0, 1.0, size=3), dtype=torch.float32),
                "label": i % 3,
            }
            for i in range(18)
        ]
        ds = create_sample_dataset(
            samples=samples,
            input_schema={"x": "raw"},
            output_schema={"label": "multiclass"},
        )
        base = _StubModel(mode="multiclass", num_classes=3)
        cal = TemperatureScaling(base)
        cal.calibrate(ds, max_iter=5)

        out = cal(x=torch.randn(2, 3), label=torch.tensor([0, 2], dtype=torch.long))
        self.assertTrue(torch.isfinite(out["loss"]))
        torch.testing.assert_close(
            out["y_prob"].sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5
        )


if __name__ == "__main__":
    unittest.main()
