"""Unit tests for the TPC model (pyhealth.models.tpc).

Contributors: Avni Mohan (UIUC NetID: avnim2), Pawel Kostadinow
(UIUC NetID: pawel2) and Surabhi Pathak (UIUC NetID: pathak5).

Paper: Rocheteau, Lio & Hyland, "Temporal Pointwise Convolutional Networks for
Length of Stay Prediction in the Intensive Care Unit", CHIL 2021.
https://arxiv.org/abs/2007.09483

Fast tests on small synthetic data (never MIMIC): instantiation, forward
pass, output shapes, gradients, ablation options, causality, padding
handling and saving/loading weights.

Run: python -m pytest tests/core/test_tpc.py -q
"""

import os
import tempfile
import unittest
from datetime import datetime, timedelta

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import TPC
from pyhealth.models.tpc import MaskedNorm1d, TPCLayer


def _make_patient(pid, hours, label, rng, n_features=5):
    """One synthetic patient: sparse random values on an hourly grid.

    Like the real task data, a missing lab is 0 and every hour has at least
    one measured lab.
    """
    t0 = datetime(2020, 1, 1)
    times = [t0 + timedelta(hours=h) for h in range(hours)]
    values = rng.normal(100, 20, size=(hours, n_features))
    values[rng.random(values.shape) < 0.6] = 0.0  # most labs unmeasured
    # At least one lab per hour, so no real hour looks like padding.
    values[np.arange(hours), rng.integers(0, n_features, size=hours)] = 50.0
    return {"patient_id": pid, "labs": (times, values), "mortality": label}


class TestTPC(unittest.TestCase):
    """Test cases for the TPC model."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        # Two patients of different lengths, so the batch is padded.
        samples = [
            _make_patient("patient-0", 12, 1, rng),
            _make_patient("patient-1", 5, 0, rng),
        ]
        cls.dataset = create_sample_dataset(
            samples=samples,
            input_schema={"labs": "timeseries"},
            output_schema={"mortality": "binary"},
            dataset_name="test_tpc",
        )
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=2)))

    def test_model_initialization(self):
        """The model reads feature and label keys from the dataset."""
        model = TPC(dataset=self.dataset, num_layers=2)
        self.assertEqual(list(model.feature_keys), ["labs"])
        self.assertEqual(model.label_key, "mortality")
        self.assertEqual(model.dilations, [1, 2])
        self.assertEqual(model.num_features, 5)

    def test_model_forward(self):
        """Forward returns loss, y_prob, y_true and logit with right shapes."""
        model = TPC(dataset=self.dataset, num_layers=2)
        out = model(**self.batch)
        for key in ("loss", "y_prob", "y_true", "logit"):
            self.assertIn(key, out)
        self.assertEqual(tuple(out["logit"].shape), (2, 1))
        self.assertEqual(tuple(out["y_prob"].shape), (2, 1))
        self.assertEqual(out["loss"].dim(), 0)
        self.assertTrue(torch.all((out["y_prob"] >= 0) & (out["y_prob"] <= 1)))

    def test_model_backward(self):
        """Every trainable parameter receives a finite gradient."""
        model = TPC(dataset=self.dataset, num_layers=2)
        model(**self.batch)["loss"].backward()
        for name, param in model.named_parameters():
            if param.numel() == 0:  # BaseModel's placeholder parameter
                continue
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_ablation_flags(self):
        """Each option (use_temporal, use_pointwise, ...) runs fwd and bwd."""
        configs = [
            dict(use_temporal=False),
            dict(use_pointwise=False),
            dict(use_skips=False),
            dict(use_temporal=False, use_skips=False),
            dict(use_pointwise=False, use_skips=False),
            dict(share_weights=True),
            dict(dilation="exponential"),
        ]
        for cfg in configs:
            with self.subTest(**cfg):
                model = TPC(dataset=self.dataset, num_layers=3, **cfg)
                out = model(**self.batch)
                self.assertEqual(tuple(out["logit"].shape), (2, 1))
                out["loss"].backward()
                self.assertTrue(torch.isfinite(out["loss"]))

    def test_invalid_arguments(self):
        """Bad configurations raise ValueError."""
        bad = [
            dict(use_temporal=False, use_pointwise=False),
            dict(num_layers=0),
            dict(dilation="bogus"),
            dict(dropout=1.0),
            dict(kernel_size=0),
        ]
        for cfg in bad:
            with self.subTest(**cfg):
                with self.assertRaises(ValueError):
                    TPC(dataset=self.dataset, **cfg)

    def test_receptive_field(self):
        """5 linear layers with kernel_size 4 see 46 hours."""
        model = TPC(dataset=self.dataset, num_layers=5, kernel_size=4)
        self.assertEqual(model.receptive_field, 46)
        no_temp = TPC(dataset=self.dataset, num_layers=5, use_temporal=False)
        self.assertEqual(no_temp.receptive_field, 1)
        exp = TPC(
            dataset=self.dataset, num_layers=3, kernel_size=3, dilation="exponential"
        )
        self.assertEqual(exp.receptive_field, 1 + 2 * (1 + 2 + 4))

    def test_padding_does_not_change_prediction(self):
        """A padded patient gets the same output as when run alone (eval)."""
        model = TPC(dataset=self.dataset, num_layers=2)
        model.eval()
        with torch.no_grad():
            together = model(**self.batch)["logit"]
            loader = get_dataloader(self.dataset, batch_size=1)
            alone = torch.cat([model(**b)["logit"] for b in loader])
        torch.testing.assert_close(together, alone, atol=1e-5, rtol=1e-4)

    def test_embed_output(self):
        """embed=True also returns one patient vector per sample."""
        model = TPC(dataset=self.dataset, num_layers=2)
        out = model(**self.batch, embed=True)
        self.assertIn("embed", out)
        self.assertEqual(
            tuple(out["embed"].shape), (2, model.layers[-1].out_channels)
        )

    def test_save_and_load(self):
        """Weights saved to a temp folder load into a new model unchanged."""
        torch.manual_seed(0)
        model = TPC(dataset=self.dataset, num_layers=2)
        model.eval()
        with torch.no_grad():
            before = model(**self.batch)["logit"]

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "tpc.pt")
            torch.save(model.state_dict(), path)
            self.assertTrue(os.path.exists(path))

            torch.manual_seed(1)  # different starting weights
            loaded = TPC(dataset=self.dataset, num_layers=2)
            loaded.load_state_dict(torch.load(path))
        # The temp folder and the saved file are cleaned up.
        self.assertFalse(os.path.exists(tmpdir))

        loaded.eval()
        with torch.no_grad():
            after = loaded(**self.batch)["logit"]
        torch.testing.assert_close(before, after)


class TestTPCLayer(unittest.TestCase):
    """Test cases for a single TPC layer."""

    def _layer(self):
        return TPCLayer(
            num_features=3,
            temp_channels=2,
            point_size=4,
            kernel_size=2,
            dilation=1,
            dropout=0.0,
        )

    def test_output_channels(self):
        """Output is raw F + F * temp_channels + point_size channels."""
        layer = self._layer()
        out = layer(torch.randn(2, 3, 6), torch.ones(2, 6, dtype=torch.bool))
        self.assertEqual(tuple(out.shape), (2, 3 + 3 * 2 + 4, 6))
        self.assertEqual(layer.out_channels, 13)

    def test_causal(self):
        """Changing later hours never changes the outputs for earlier hours."""
        torch.manual_seed(0)
        layer = self._layer()
        layer.eval()  # use running statistics, so hours do not mix via the norm
        mask = torch.ones(1, 10, dtype=torch.bool)
        x = torch.randn(1, 3, 10)
        x_future = x.clone()
        x_future[:, :, 5:] = torch.randn(1, 3, 5) * 10  # change hours 5..9

        with torch.no_grad():
            out = layer(x, mask)
            out_future = layer(x_future, mask)
        torch.testing.assert_close(out[:, :, :5], out_future[:, :, :5])
        self.assertFalse(torch.allclose(out[:, :, 5:], out_future[:, :, 5:]))


class TestMaskedNorm1d(unittest.TestCase):
    """Test cases for the padding-aware normalization."""

    def test_ignores_padding(self):
        """Statistics use real steps only and padded steps stay zero."""
        torch.manual_seed(0)
        norm = MaskedNorm1d(3)
        norm.train()
        x = torch.randn(2, 3, 6)
        mask = torch.tensor([[True] * 6, [True] * 2 + [False] * 4])
        x_garbage = x.clone()
        x_garbage[1, :, 2:] = 99.0  # junk in the padded steps

        out = norm(x_garbage, mask)

        self.assertTrue(torch.all(out[1, :, 2:] == 0))  # padded steps are zero
        real = torch.cat([out[0], out[1, :, :2]], dim=1)  # [3, 8] real steps
        torch.testing.assert_close(real.mean(dim=1), torch.zeros(3), atol=1e-5, rtol=0)
        torch.testing.assert_close(
            real.var(dim=1, unbiased=False), torch.ones(3), atol=1e-3, rtol=0
        )
        # The junk in padded steps did not influence the real outputs.
        torch.testing.assert_close(out, norm(x, mask))

    def test_eval_uses_running_stats(self):
        """In eval mode the stored statistics are used and not updated."""
        norm = MaskedNorm1d(3)
        norm.train()
        mask = torch.ones(2, 6, dtype=torch.bool)
        norm(torch.randn(2, 3, 6) * 5 + 2, mask)  # one training step
        mean, var = norm.running_mean.clone(), norm.running_var.clone()

        norm.eval()
        x = torch.randn(2, 3, 6)
        out = norm(x, mask)
        expected = (x - mean[None, :, None]) / torch.sqrt(
            var[None, :, None] + norm.eps
        )
        torch.testing.assert_close(out, expected)
        torch.testing.assert_close(norm.running_mean, mean)
        torch.testing.assert_close(norm.running_var, var)

    def test_all_padding_batch(self):
        """A batch with no real hours gives zeros, not NaNs."""
        norm = MaskedNorm1d(3)
        norm.train()
        mask = torch.zeros(2, 4, dtype=torch.bool)
        out = norm(torch.randn(2, 3, 4), mask)
        self.assertTrue(torch.all(out == 0))
        torch.testing.assert_close(norm.running_mean, torch.zeros(3))
        torch.testing.assert_close(norm.running_var, torch.ones(3))


if __name__ == "__main__":
    unittest.main()
