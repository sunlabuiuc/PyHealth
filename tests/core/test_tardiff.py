import unittest
import torch
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import TarDiff


class TestTarDiff(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "visit_id": "v0", "vitals": [[1.0, 2.0], [1.1, 2.1], [1.2, 2.2]], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "vitals": [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4]], "label": 0},
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"vitals": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_tardiff",
        )
        self.model = TarDiff(dataset=self.dataset, embedding_dim=16, hidden_dim=32, num_diffusion_steps=10)

    def test_train_step_and_generate(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("diffusion_loss", out)
        out["loss"].backward()

        syn = self.model.generate(num_samples=3, seq_len=5, target_condition=torch.tensor([[1.0], [0.0], [1.0]]))
        self.assertEqual(syn.shape, (3, 5, 16))
        self.assertTrue(torch.isfinite(syn).all())


if __name__ == "__main__":
    unittest.main()
