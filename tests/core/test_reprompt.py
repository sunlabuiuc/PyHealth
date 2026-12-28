import unittest
import torch
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RePrompT


class TestRePrompT(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "visit_id": "v0", "conditions": ["I50", "N18", "E11"], "labs": [[1.2, 0.8], [1.4, 0.9]], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "conditions": ["J06", "R51"], "labs": [[0.2, 0.3], [0.25, 0.35]], "label": 0},
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"conditions": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_reprompt",
        )
        self.model = RePrompT(dataset=self.dataset, embedding_dim=32, hidden_dim=32, num_prompts=4, num_heads=4)

    def test_forward_backward_and_interpretability(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertEqual(out["embed"].shape, (2, 32))
        out["loss"].backward()

        self.model.eval()
        with torch.no_grad():
            o1 = self.model(**batch)
            embs = self.model.embedding_model({k: batch[k] for k in self.model.feature_keys})
            o2 = self.model.forward_from_embedding(embs, **batch)
        self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
