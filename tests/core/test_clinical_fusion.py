import unittest
import torch
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ClinicalFusion


class TestClinicalFusion(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "visit_id": "v0", "codes": ["I50", "E11"], "notes": ["shortness", "of", "breath", "edema"], "labs": [[1.0, 2.0], [1.2, 2.3]], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "codes": ["J06"], "notes": ["stable", "discharge", "home"], "labs": [[0.1, 0.2], [0.2, 0.3]], "label": 0},
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"codes": "sequence", "notes": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_clinical_fusion",
        )

    def test_all_three_fusion_modes(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        for mode in ("early", "late", "gated"):
            model = ClinicalFusion(dataset=self.dataset, embedding_dim=24, hidden_dim=24, fusion_mode=mode)
            out = model(**batch, embed=True)
            self.assertIn("loss", out)
            self.assertEqual(out["y_prob"].shape[0], 2)
            out["loss"].backward()

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            ClinicalFusion(dataset=self.dataset, fusion_mode="invalid")


if __name__ == "__main__":
    unittest.main()
