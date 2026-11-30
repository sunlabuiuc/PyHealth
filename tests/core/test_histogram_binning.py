"""Unit tests for HistogramBinning calibration and forward-pass safety."""

import unittest

import numpy as np
import torch
from torch import nn

from pyhealth.calib.calibration.hb import HistogramBinning
from pyhealth.datasets import create_sample_dataset


class _StubModel(nn.Module):
    def __init__(self, mode: str = "multiclass", num_classes: int = 3, include_logit: bool = True):
        super().__init__()
        self.mode = mode
        self.num_classes = num_classes
        self.include_logit = include_logit
        self.linear = nn.Linear(num_classes, num_classes)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self._dummy = nn.Parameter(torch.empty(0))

    @property
    def device(self):
        return self._dummy.device

    def forward(self, x, label=None, **kwargs):
        if isinstance(x, list):
            x = torch.stack(x)
        x = x.to(self.device, dtype=torch.float32)
        logits = self.linear(x)
        if self.mode == "multiclass":
            y_prob = torch.softmax(logits, dim=-1)
        else:
            y_prob = torch.sigmoid(logits)
        out = {"y_prob": y_prob}
        if self.include_logit:
            out["logit"] = logits
        if label is not None:
            if isinstance(label, list):
                label = torch.stack(label)
            out["y_true"] = label.to(self.device)
            out["loss"] = torch.tensor(0.0, device=self.device)
        return out


class TestHistogramBinning(unittest.TestCase):
    def _make_multiclass_dataset(self, n: int = 30):
        rng = np.random.default_rng(0)
        samples = []
        for i in range(n):
            cls = i % 3
            vec = rng.normal(0.0, 0.5, size=3).astype(np.float32)
            vec[cls] += 2.0
            samples.append({"patient_id": f"p{i}", "x": torch.tensor(vec), "label": cls})
        return create_sample_dataset(
            samples=samples,
            input_schema={"x": "raw"},
            output_schema={"label": "multiclass"},
        )

    def test_calibrate_and_forward_handles_grad_tensor_and_label_free_inference(self):
        ds = self._make_multiclass_dataset(n=30)
        base = _StubModel(mode="multiclass", num_classes=3, include_logit=False)
        hb = HistogramBinning(base, num_bins=3)
        hb.calibrate(ds)

        # Call forward with grad-enabled input tensor and no y_true / no logit
        x = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], requires_grad=True)
        out = hb(x=x)
        self.assertNotIn("logit", out)
        self.assertNotIn("loss", out)
        self.assertTrue(torch.isfinite(out["y_prob"]).all())
        torch.testing.assert_close(
            out["y_prob"].sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5
        )

        # With labels present, loss is computed cleanly
        out_labeled = hb(x=x, label=torch.tensor([0, 1], dtype=torch.long))
        self.assertIn("loss", out_labeled)
        self.assertTrue(torch.isfinite(out_labeled["loss"]))

    def test_zero_sum_row_falls_back_to_uniform_without_nan(self):
        ds = self._make_multiclass_dataset(n=30)
        base = _StubModel(mode="multiclass", num_classes=3)
        hb = HistogramBinning(base, num_bins=3)
        hb.calibrate(ds)

        # Force every class bin estimator to output 0.0
        for calib in hb.calib:
            calib.predict_proba = lambda scores: np.zeros_like(scores, dtype=float)

        out = hb(x=torch.zeros(2, 3))
        self.assertTrue(torch.isfinite(out["y_prob"]).all())
        torch.testing.assert_close(
            out["y_prob"], torch.full((2, 3), 1.0 / 3.0), atol=1e-5, rtol=1e-5
        )

    def test_multilabel_mode(self):
        rng = np.random.default_rng(1)
        samples = [
            {
                "patient_id": f"p{i}",
                "x": torch.tensor(rng.normal(0.0, 1.0, size=2), dtype=torch.float32),
                "label": [str(i % 2)],
            }
            for i in range(20)
        ]
        ds = create_sample_dataset(
            samples=samples,
            input_schema={"x": "raw"},
            output_schema={"label": "multilabel"},
        )
        base = _StubModel(mode="multilabel", num_classes=2)
        hb = HistogramBinning(base, num_bins=2)
        hb.calibrate(ds)
        out = hb(x=torch.zeros(2, 2), label=torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        self.assertTrue(torch.isfinite(out["y_prob"]).all())
        self.assertTrue(torch.isfinite(out["loss"]))


if __name__ == "__main__":
    unittest.main()
