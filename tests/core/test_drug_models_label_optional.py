"""Drug recommendation and surgical aggregation models predict without labels."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GAMENet, MICRON, MoleRec, SafeDrug, SurgicalAggregationModel


def drug_dataset():
    samples = [
        {
            "patient_id": f"p{i}",
            "visit_id": f"v{i}",
            "conditions": [["A01", "B02"], ["C03", f"D0{i % 3}"]],
            "procedures": [["P1"], ["P2", f"P{i % 4}"]],
            "drugs_hist": [["N02B", "A10A"], []],
            "drugs": ["N02B", "A10A"] if i % 2 else ["B01A", "C07A"],
        }
        for i in range(4)
    ]
    return create_sample_dataset(
        samples,
        input_schema={
            "conditions": "nested_sequence",
            "procedures": "nested_sequence",
            "drugs_hist": "nested_sequence",
        },
        output_schema={"drugs": "multilabel"},
    )


class TestDrugModelsWithoutLabels(unittest.TestCase):
    def check(self, model, batch, label):
        model.eval()
        torch.manual_seed(0)
        with torch.no_grad():
            labelled = model(**batch)
            torch.manual_seed(0)
            blind = model(**{k: v for k, v in batch.items() if k != label})
        self.assertIn("loss", labelled)
        self.assertNotIn("loss", blind)
        self.assertNotIn("y_true", blind)
        # the labels must not influence the predictions
        torch.testing.assert_close(blind["y_prob"], labelled["y_prob"])
        flipped = {**batch, label: 1 - batch[label]}
        with torch.no_grad():
            torch.testing.assert_close(model(**flipped)["y_prob"], labelled["y_prob"])
        torch.testing.assert_close(labelled["y_true"], batch[label].to(labelled["y_true"].dtype))

    def test_drug_recommendation_models(self):
        dataset = drug_dataset()
        batch = next(iter(get_dataloader(dataset, 4, shuffle=False)))
        for cls in (GAMENet, SafeDrug, MICRON, MoleRec):
            with self.subTest(model=cls.__name__):
                torch.manual_seed(0)
                self.check(cls(dataset), batch, "drugs")

    def test_molerec_fallback_without_molecules(self):
        dataset = drug_dataset()
        batch = next(iter(get_dataloader(dataset, 4, shuffle=False)))
        torch.manual_seed(0)
        model = MoleRec(dataset)
        if model.has_valid_smiles:
            model.has_valid_smiles = False
            model.simple_predictor = torch.nn.Linear(model.hidden_dim * 2, model.label_size)
        self.check(model, batch, "drugs")
        self.assertFalse(model.has_valid_smiles)


class TestSurgicalAggregationWithoutLabels(unittest.TestCase):
    def test_predicts_without_labels(self):
        samples = [
            {"patient_id": f"p{i}", "image": torch.rand(3, 32, 32).tolist(), "labels": ["a"] if i % 2 else ["b"]}
            for i in range(4)
        ]
        dataset = create_sample_dataset(samples, {"image": "tensor"}, {"labels": "multilabel"})
        torch.manual_seed(0)
        model = SurgicalAggregationModel(dataset, model_name="resnet18", model_config={"weights": None}).eval()
        batch = next(iter(get_dataloader(dataset, 4, shuffle=False)))
        with torch.no_grad():
            labelled = model(**batch)
            blind = model(image=batch["image"])
        self.assertEqual(sorted(blind), ["logit", "y_prob"])
        torch.testing.assert_close(blind["y_prob"], labelled["y_prob"])


if __name__ == "__main__":
    unittest.main()
