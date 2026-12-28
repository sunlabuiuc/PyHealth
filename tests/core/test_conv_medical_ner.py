import unittest
import torch
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ConvolutionMedicalNer


class TestConvolutionMedicalNer(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "visit_id": "v0", "entities": ["sepsis", "hypotension", "lactate_high", "vasopressor"], "vitals": [[1.0, 2.0], [1.5, 2.5], [1.2, 2.1]], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "entities": ["headache", "mild_fever"], "vitals": [[0.2, 0.4], [0.3, 0.5], [0.25, 0.45]], "label": 0},
            {"patient_id": "p2", "visit_id": "v2", "entities": ["pneumonia", "hypoxia", "intubation"], "vitals": [[1.4, 2.8], [1.6, 2.9], [1.5, 2.7]], "label": 1},
            {"patient_id": "p3", "visit_id": "v3", "entities": ["stable", "routine_check"], "vitals": [[0.1, 0.2], [0.15, 0.25], [0.1, 0.2]], "label": 0},
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"entities": "sequence", "vitals": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_conv_ner",
        )
        self.model = ConvolutionMedicalNer(dataset=self.dataset, embedding_dim=32, num_filters=16, ts_hidden_dim=32)

    def test_forward_backward_and_embed(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("y_prob", out)
        self.assertIn("embed", out)
        self.assertEqual(out["y_prob"].shape[0], 2)
        out["loss"].backward()

    def test_forward_from_embedding_matches_forward(self):
        self.model.eval()
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            o1 = self.model(**batch)
            embs = self.model.embedding_model({k: batch[k] for k in self.model.feature_keys})
            o2 = self.model.forward_from_embedding(embs, **batch)
        self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
