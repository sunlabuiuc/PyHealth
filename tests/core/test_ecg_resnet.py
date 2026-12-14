# Author: Sathvik Ganti
# NetID: sgant6
# Paper: In-depth Benchmarking of Deep Neural Network Architectures for ECG Diagnosis
#        (https://proceedings.mlr.press/v149/nonaka21a.html)
# Description: Unit tests for ECGResNet architectures, forward passes, gradients,
#              input validation, processor loss delegation, and state loading.

import os
import tempfile
import unittest

import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models.ecg_resnet import ECGResNet


class TestECGResNet(unittest.TestCase):
    """Unit tests for the 1D ECGResNet model."""

    def setUp(self) -> None:
        self.samples = [
            {
                "patient_id": "p1",
                "record_id": "r1",
                "signal": torch.randn(12, 128),
                "labels": ["NORM", "MI"],
            },
            {
                "patient_id": "p2",
                "record_id": "r2",
                "signal": torch.randn(12, 128),
                "labels": ["STTC"],
            },
            {
                "patient_id": "p3",
                "record_id": "r3",
                "signal": torch.randn(12, 128),
                "labels": ["CD", "HYP"],
            },
            {
                "patient_id": "p4",
                "record_id": "r4",
                "signal": torch.randn(12, 128),
                "labels": ["NORM"],
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"signal": "tensor"},
            output_schema={"labels": "multilabel"},
            dataset_name="synthetic_ecg",
        )

    def _make_batch(self, batch_size: int = 2, seq_len: int = 128) -> dict:
        num_classes = len(self.dataset.output_processors["labels"].label_vocab)
        return {
            "signal": torch.randn(batch_size, 12, seq_len),
            "labels": torch.randint(0, 2, (batch_size, num_classes)).float(),
        }

    def test_all_architectures_forward(self) -> None:
        batch = self._make_batch()
        for arch in ("resnet18", "resnet34", "resnet50", "se_resnet50"):
            model = ECGResNet(dataset=self.dataset, architecture=arch)
            out = model(**batch)
            self.assertEqual(out["logit"].shape, batch["labels"].shape)
            self.assertEqual(out["y_prob"].shape, batch["labels"].shape)
            self.assertIn("loss", out)
            self.assertIn("y_true", out)

    def test_reference_architecture_details(self) -> None:
        resnet = ECGResNet(dataset=self.dataset, architecture="resnet18")
        self.assertEqual(resnet.head[0].in_features, 256)
        self.assertEqual(resnet.head[0].out_features, 128)
        self.assertEqual(resnet.head[2].num_features, 128)
        self.assertAlmostEqual(resnet.head[3].p, 0.25)
        self.assertEqual(resnet.head[4].in_features, 128)
        self.assertEqual(
            [
                len(resnet.layer1),
                len(resnet.layer2),
                len(resnet.layer3),
                len(resnet.layer4),
            ],
            [2, 2, 2, 2],
        )
        self.assertEqual(resnet.stem[3].padding, 1)
        self.assertFalse(resnet.stem[3].ceil_mode)

        se_resnet = ECGResNet(dataset=self.dataset, architecture="se_resnet50")
        self.assertEqual(se_resnet.stem[3].padding, 0)
        self.assertTrue(se_resnet.stem[3].ceil_mode)
        self.assertEqual(se_resnet.layer2[0].conv1.stride, (2,))
        self.assertEqual(se_resnet.layer2[0].conv2.stride, (1,))
        self.assertIsNotNone(se_resnet.layer1[0].se.fc[0].bias)
        self.assertIsNotNone(se_resnet.layer1[0].se.fc[2].bias)

    def test_gradients_reach_stem_and_se(self) -> None:
        batch = self._make_batch()
        model = ECGResNet(dataset=self.dataset, architecture="se_resnet50")
        out = model(**batch)
        out["loss"].backward()

        stem_grad = model.stem[0].weight.grad
        se_grad = model.layer1[0].se.fc[0].weight.grad
        self.assertIsNotNone(stem_grad)
        self.assertIsNotNone(se_grad)
        self.assertTrue(torch.isfinite(stem_grad).all())
        self.assertTrue(torch.isfinite(se_grad).all())
        self.assertGreater(stem_grad.abs().sum().item(), 0.0)
        self.assertGreater(se_grad.abs().sum().item(), 0.0)

    def test_inference_without_labels(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        model.eval()
        out = model(signal=torch.randn(2, 12, 128))
        self.assertIn("logit", out)
        self.assertIn("y_prob", out)
        self.assertNotIn("loss", out)
        self.assertNotIn("y_true", out)

    def test_processor_loss_delegation(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        called = {"flag": False}

        def custom_loss(logits: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
            called["flag"] = True
            return torch.nn.functional.binary_cross_entropy_with_logits(
                logits, y_true.float()
            ) * 2.0

        original_loss = getattr(model._output_processor, "loss", None)
        model._output_processor.loss = custom_loss
        try:
            out = model(**self._make_batch())
            self.assertTrue(called["flag"])
            self.assertTrue(torch.isfinite(out["loss"]))
        finally:
            if original_loss is None:
                delattr(model._output_processor, "loss")
            else:
                model._output_processor.loss = original_loss

    def test_channel_last_input(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        batch = self._make_batch()
        batch["signal"] = batch["signal"].transpose(1, 2)
        out = model(**batch)
        self.assertEqual(out["logit"].shape, batch["labels"].shape)

    def test_wrong_channel_count_raises(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        with self.assertRaises(ValueError):
            model(signal=torch.randn(2, 8, 128))

    def test_invalid_architecture_raises(self) -> None:
        with self.assertRaises(ValueError):
            ECGResNet(dataset=self.dataset, architecture="invalid_net")

    def test_unsupported_dataset_schema_raises(self) -> None:
        bad_samples = [
            {
                "patient_id": "p1",
                "record_id": "r1",
                "sig1": torch.randn(12, 128),
                "sig2": torch.randn(12, 128),
                "labels": ["NORM"],
            }
        ]
        bad_dataset = create_sample_dataset(
            samples=bad_samples,
            input_schema={"sig1": "tensor", "sig2": "tensor"},
            output_schema={"labels": "multilabel"},
            dataset_name="bad_ecg",
        )
        with self.assertRaises(ValueError):
            ECGResNet(dataset=bad_dataset, architecture="resnet18")

    def test_save_and_load_state(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        model.eval()
        batch = self._make_batch()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "ecg_resnet.pt")
            torch.save(model.state_dict(), path)

            loaded = ECGResNet(dataset=self.dataset, architecture="resnet18")
            loaded.load_state_dict(torch.load(path, weights_only=True))
            loaded.eval()

            with torch.no_grad():
                out1 = model(**batch)["logit"]
                out2 = loaded(**batch)["logit"]
            self.assertTrue(torch.allclose(out1, out2))


if __name__ == "__main__":
    unittest.main()