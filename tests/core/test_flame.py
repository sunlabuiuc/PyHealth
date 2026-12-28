import unittest
import torch
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import FLAME


class TestFLAME(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "visit_id": "v0", "conditions": ["I10", "E11"], "procedures": ["38.93"], "drugs": ["metformin", "lisinopril"]},
            {"patient_id": "p1", "visit_id": "v1", "conditions": ["I50", "J44"], "procedures": ["96.71"], "drugs": ["furosemide", "albuterol"]},
            {"patient_id": "p2", "visit_id": "v2", "conditions": ["E11"], "procedures": ["38.93"], "drugs": ["metformin"]},
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"conditions": "sequence", "procedures": "sequence"},
            output_schema={"drugs": "multilabel"},
            dataset_name="test_flame",
        )
        self.model = FLAME(dataset=self.dataset, embedding_dim=32, hidden_dim=32, num_heads=4)

    def test_multilabel_listwise_forward_backward(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("listwise_loss", out)
        self.assertEqual(out["y_prob"].shape[0], 2)
        out["loss"].backward()


if __name__ == "__main__":
    unittest.main()
