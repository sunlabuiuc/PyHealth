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

    def test_forward_and_backward_resnet18(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        batch = self._make_batch()
        out = model(**batch)

        self.assertIn("loss", out)
        self.assertIn("y_prob", out)
        self.assertIn("y_true", out)
        self.assertIn("logit", out)
        self.assertEqual(out["logit"].shape, batch["labels"].shape)
        self.assertEqual(out["y_prob"].shape, batch["labels"].shape)

        out["loss"].backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum().item() > 0
            for p in model.parameters()
        )
        self.assertTrue(has_grad)

    def test_forward_se_resnet50(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="se_resnet50")
        batch = self._make_batch()
        out = model(**batch)
        self.assertEqual(out["logit"].shape, batch["labels"].shape)

    def test_channel_last_input(self) -> None:
        model = ECGResNet(dataset=self.dataset, architecture="resnet18")
        batch = self._make_batch()
        batch["signal"] = batch["signal"].transpose(1, 2)
        out = model(**batch)
        self.assertEqual(out["logit"].shape, batch["labels"].shape)

    def test_invalid_architecture_raises(self) -> None:
        with self.assertRaises(ValueError):
            ECGResNet(dataset=self.dataset, architecture="invalid_net")

    def test_save_and_load_state(self) -> None:
        import os
        import tempfile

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