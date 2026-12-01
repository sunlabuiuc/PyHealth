"""Regression tests for HistogramBinning's bin-count setting.

Author: Shenqi Zhou
"""

import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from pyhealth.calib.calibration import HistogramBinning
from pyhealth.datasets import create_sample_dataset


class _CalibrationModel(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.device = torch.device("cpu")


class TestHistogramBinning(unittest.TestCase):
    def _calibrate(self, mode, n_samples, nbins=None, one_hot=False):
        positive_prob = np.linspace(0.1, 0.9, n_samples)
        labels = (positive_prob > 0.5).astype(int)
        if mode == "binary":
            y_prob = positive_prob[:, None]
            y_true = labels[:, None]
        else:
            y_prob = np.column_stack([1 - positive_prob, positive_prob])
            y_true = labels
            if mode == "multilabel" or one_hot:
                y_true = np.column_stack([1 - labels, labels])

        calibrator = HistogramBinning(_CalibrationModel(mode))
        # Supply model outputs directly; fitting still uses real HB_binary objects.
        with patch(
            "pyhealth.calib.calibration.hb.prepare_numpy_dataset",
            return_value={"y_prob": y_prob, "y_true": y_true},
        ):
            if nbins is None:
                calibrator.calibrate(cal_dataset=[])
            else:
                calibrator.calibrate(cal_dataset=[], nbins=nbins)
        return calibrator

    def test_two_bins_with_fewer_than_fifteen_samples(self):
        for mode, one_hot in [
            ("binary", False),
            ("multiclass", False),
            ("multiclass", True),
            ("multilabel", False),
        ]:
            with self.subTest(mode=mode, one_hot=one_hot):
                calibrator = self._calibrate(
                    mode, n_samples=8, nbins=2, one_hot=one_hot
                )
                for fitted in calibrator.calib:
                    self.assertEqual(fitted.mean_pred_values.shape, (2,))
                    self.assertEqual(fitted.num_calibration_examples_in_bin.sum(), 8)
                    np.testing.assert_allclose(
                        fitted.predict_proba(np.array([0.15, 0.85])),
                        [0.0, 1.0],
                        atol=1e-8,
                    )

    def test_custom_bin_count_above_default(self):
        for mode in ("binary", "multiclass", "multilabel"):
            with self.subTest(mode=mode):
                calibrator = self._calibrate(mode, n_samples=24, nbins=20)
                for fitted in calibrator.calib:
                    self.assertEqual(fitted.mean_pred_values.shape, (20,))
                    self.assertEqual(fitted.num_calibration_examples_in_bin.sum(), 24)

    def test_default_is_fifteen_bins_in_all_modes(self):
        for mode in ("binary", "multiclass", "multilabel"):
            with self.subTest(mode=mode):
                calibrator = self._calibrate(mode, n_samples=18)
                for fitted in calibrator.calib:
                    self.assertEqual(fitted.mean_pred_values.shape, (15,))
                    self.assertEqual(fitted.num_calibration_examples_in_bin.sum(), 18)


class _StubModel(nn.Module):
    def __init__(
        self,
        mode: str = "multiclass",
        num_classes: int = 3,
        include_logit: bool = True,
    ):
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


class TestHistogramBinningForwardSafety(unittest.TestCase):
    def _make_multiclass_dataset(self, n: int = 30):
        rng = np.random.default_rng(0)
        samples = []
        for i in range(n):
            cls = i % 3
            vec = rng.normal(0.0, 0.5, size=3).astype(np.float32)
            vec[cls] += 2.0
            samples.append(
                {"patient_id": f"p{i}", "x": torch.tensor(vec), "label": cls}
            )
        return create_sample_dataset(
            samples=samples,
            input_schema={"x": "raw"},
            output_schema={"label": "multiclass"},
        )

    def test_forward_handles_grad_tensor_and_label_free_inference(self):
        ds = self._make_multiclass_dataset(n=30)
        base = _StubModel(mode="multiclass", num_classes=3, include_logit=False)
        hb = HistogramBinning(base)
        hb.calibrate(ds, nbins=3)

        x = torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]], requires_grad=True)
        out = hb(x=x)
        self.assertNotIn("logit", out)
        self.assertNotIn("loss", out)
        self.assertTrue(torch.isfinite(out["y_prob"]).all())
        torch.testing.assert_close(
            out["y_prob"].sum(dim=1), torch.ones(2), atol=1e-5, rtol=1e-5
        )

        out_labeled = hb(x=x, label=torch.tensor([0, 1], dtype=torch.long))
        self.assertIn("loss", out_labeled)
        self.assertTrue(torch.isfinite(out_labeled["loss"]))

    def test_zero_sum_row_falls_back_to_uniform_without_nan(self):
        ds = self._make_multiclass_dataset(n=30)
        base = _StubModel(mode="multiclass", num_classes=3)
        hb = HistogramBinning(base)
        hb.calibrate(ds, nbins=3)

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
                "x": torch.tensor(
                    rng.normal(0.0, 1.0, size=2), dtype=torch.float32
                ),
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
        hb = HistogramBinning(base)
        hb.calibrate(ds, nbins=2)
        out = hb(
            x=torch.zeros(2, 2), label=torch.tensor([[1.0, 0.0], [0.0, 1.0]])
        )
        self.assertTrue(torch.isfinite(out["y_prob"]).all())
        self.assertTrue(torch.isfinite(out["loss"]))


if __name__ == "__main__":
    unittest.main()
