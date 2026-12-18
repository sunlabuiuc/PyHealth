"""BIOT returns embeddings when asked, as other PyHealth models do."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BIOT


class TestBIOTEmbed(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        samples = [
            {"patient_id": f"p{i}", "signal": torch.randn(4, 600).tolist(), "label": i % 3}
            for i in range(3)
        ]
        dataset = create_sample_dataset(samples, {"signal": "tensor"}, {"label": "multiclass"})
        self.model = BIOT(dataset, emb_size=32, heads=4, depth=2, n_channels=4).eval()
        self.batch = next(iter(get_dataloader(dataset, 3, shuffle=False)))

    def test_embed(self):
        with torch.no_grad():
            plain = self.model(signal=self.batch["signal"])
            out = self.model(signal=self.batch["signal"], embed=True)
        self.assertNotIn("embed", plain)
        self.assertEqual(tuple(out["embed"].shape), (3, 32))
        torch.testing.assert_close(out["logit"], plain["logit"])
        # the embedding is what the classification head reads
        with torch.no_grad():
            torch.testing.assert_close(self.model.biot.classifier(out["embed"]), out["logit"])

    def test_labels_still_give_a_loss(self):
        with torch.no_grad():
            out = self.model(**self.batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("embed", out)


if __name__ == "__main__":
    unittest.main()
