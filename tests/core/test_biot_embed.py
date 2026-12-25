"""BIOT returns embeddings when asked, as other PyHealth models do."""

import os
import tempfile
import unittest

import numpy as np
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

    def test_get_embeddings_and_a_missing_signal(self):
        with torch.no_grad():
            emb = self.model.get_embeddings(signal=self.batch["signal"])["embeddings"]
            out = self.model(signal=self.batch["signal"], embed=True)
        torch.testing.assert_close(emb, out["embed"])
        for call in (self.model, self.model.get_embeddings):
            with self.assertRaisesRegex(ValueError, "signal"):
                call(label=self.batch["label"])

    def test_pretrained_weights_load_from_each_checkpoint_layout(self):
        state = {k: torch.full_like(v, 0.5) if v.is_floating_point() else v for k, v in self.model.biot.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            for name, checkpoint in (("plain", state), ("a", {"model_state_dict": state}), ("b", {"state_dict": state})):
                path = os.path.join(directory, f"{name}.pt")
                torch.save(checkpoint, path)
                for value in self.model.biot.parameters():
                    if value.is_floating_point():
                        value.data.zero_()
                self.model.load_pretrained_weights(path, strict=True)
                torch.testing.assert_close(self.model.biot.classifier.clshead[1].weight, state["classifier.clshead.1.weight"])

    def test_the_bare_classifier_and_time_step_perturbation(self):
        signal = self.batch["signal"]
        with torch.no_grad():
            logits = self.model.biot(signal)
            torch.testing.assert_close(logits, self.model(signal=signal)["logit"])
            np.random.seed(0)
            perturbed = self.model.biot.biot(signal, perturb=True)
        self.assertEqual(tuple(perturbed.shape), (3, 32))


if __name__ == "__main__":
    unittest.main()
