"""EEG models run without labels at inference time and still compute a loss with them."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BIOT, ContraWR, SparcNet


def _dataset(n_channels=2, length=256, name="eeg_label_optional"):
    rng = np.random.RandomState(0)
    samples = [
        {
            "patient_id": f"p{i}",
            "visit_id": "v0",
            "signal": rng.randn(n_channels, length).astype(np.float32),
            "label": i % 2,
        }
        for i in range(4)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"signal": "tensor"},
        output_schema={"label": "multiclass"},
        dataset_name=name,
    )


class LabelOptionalMixin:
    def build(self):
        raise NotImplementedError

    def setUp(self):
        self.dataset, self.model = self.build()
        self.model.eval()
        loader = get_dataloader(self.dataset, batch_size=4, shuffle=False)
        self.batch = next(iter(loader))

    def test_forward_without_label(self):
        features = {"signal": self.batch["signal"]}
        with torch.no_grad():
            out = self.model(**features)
        self.assertEqual(set(out) & {"loss", "y_true"}, set())
        self.assertEqual(out["y_prob"].shape[0], 4)
        self.assertTrue(torch.allclose(out["y_prob"].sum(dim=1), torch.ones(4), atol=1e-5))

    def test_forward_with_label_returns_loss(self):
        with torch.no_grad():
            out = self.model(**self.batch)
        self.assertEqual(out["loss"].dim(), 0)
        self.assertTrue(torch.equal(out["y_true"].cpu(), self.batch["label"].cpu()))

    def test_probabilities_do_not_depend_on_label(self):
        with torch.no_grad():
            with_label = self.model(**self.batch)
            without = self.model(signal=self.batch["signal"])
        self.assertTrue(torch.allclose(with_label["y_prob"], without["y_prob"]))
        self.assertTrue(torch.allclose(with_label["logit"], without["logit"]))

    def test_embedding_without_label(self):
        with torch.no_grad():
            out = self.model(signal=self.batch["signal"], embed=True)
        if "embed" in out:
            self.assertEqual(out["embed"].shape[0], 4)

    def test_training_step_still_backpropagates(self):
        self.model.train()
        out = self.model(**self.batch)
        out["loss"].backward()
        grads = [p.grad for p in self.model.parameters() if p.grad is not None]
        self.assertTrue(grads)


class TestBIOTLabelOptional(LabelOptionalMixin, unittest.TestCase):
    def build(self):
        dataset = _dataset(n_channels=2, length=256, name="biot_optional")
        model = BIOT(dataset=dataset, emb_size=32, heads=2, depth=1, n_fft=64,
                     hop_length=32, n_channels=2)
        return dataset, model


class TestContraWRLabelOptional(LabelOptionalMixin, unittest.TestCase):
    def build(self):
        dataset = _dataset(n_channels=2, length=200, name="contrawr_optional")
        dataset.input_schema  # fixture sanity
        return dataset, ContraWR(dataset=dataset, n_fft=32)


class TestSparcNetLabelOptional(LabelOptionalMixin, unittest.TestCase):
    def build(self):
        dataset = _dataset(n_channels=2, length=256, name="sparcnet_optional")
        return dataset, SparcNet(dataset=dataset)


if __name__ == "__main__":
    unittest.main()
