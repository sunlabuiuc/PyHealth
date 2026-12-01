"""Tests for the T3A model (test-time classifier adjustment).

Author: Yicheng Shen (NetID shen71). All data is small and synthetic.
"""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import T3A


def _make_dataset(n_samples: int = 20, width: int = 8, n_classes: int = 3):
    generator = torch.Generator().manual_seed(0)
    samples = [
        {
            "patient_id": f"patient-{i}",
            "features": torch.randn(width, generator=generator).tolist(),
            "label": i % n_classes,
        }
        for i in range(n_samples)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"features": "tensor"},
        output_schema={"label": "multiclass"},
        dataset_name="t3a_test",
    )


class TestT3A(unittest.TestCase):
    """Unit tests for T3A on synthetic dense features."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = _make_dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=8)))

    def setUp(self):
        torch.manual_seed(0)
        self.model = T3A(dataset=self.dataset, hidden_dim=16, filter_k=2)

    def test_initialization(self):
        self.assertIsInstance(self.model, T3A)
        self.assertEqual(self.model.input_dim, 8)
        self.assertEqual(self.model.n_classes, 3)
        self.assertEqual(self.model.label_key, "label")
        self.assertEqual(self.model.classifier.weight.shape, (3, 16))
        self.assertFalse(self.model.is_adapting)
        self.assertEqual(self.model.num_supports, 0)

    def test_forward_output_shapes(self):
        out = self.model(**self.batch)
        for key in ["logit", "y_prob", "loss", "y_true"]:
            self.assertIn(key, out)
        self.assertEqual(out["logit"].shape, (8, 3))
        self.assertEqual(out["y_prob"].shape, (8, 3))
        self.assertEqual(out["y_true"].shape, (8,))
        self.assertEqual(out["loss"].dim(), 0)
        torch.testing.assert_close(out["y_prob"].sum(dim=1), torch.ones(8))

    def test_forward_without_labels_and_embed(self):
        out = self.model(features=self.batch["features"], embed=True)
        self.assertNotIn("loss", out)
        self.assertEqual(out["embed"].shape, (8, 16))

    def test_backward_computes_gradients(self):
        self.model.train()
        self.model(**self.batch)["loss"].backward()
        for name, param in self.model.named_parameters():
            if name == "_dummy_param":
                continue
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_adaptation_is_off_in_train_mode(self):
        self.model.train()
        self.model.enable_adaptation()
        self.model(**self.batch)
        self.assertEqual(self.model.num_supports, 0)

    def test_adaptation_filters_memory_per_class(self):
        self.model.eval()
        self.model.enable_adaptation()
        with torch.no_grad():
            out = self.model(**self.batch)
        self.assertEqual(out["logit"].shape, (8, 3))
        # At most filter_k = 2 supports per class are kept.
        self.assertLessEqual(self.model.num_supports, 2 * 3)
        counts = torch.bincount(self.model._pseudo_labels, minlength=3)
        self.assertTrue((counts <= 2).all())

    def test_select_keeps_lowest_entropy_supports(self):
        # Six supports with known pseudo-labels and entropies; row i has id i.
        self.model._supports = torch.arange(6.0).unsqueeze(1).repeat(1, 16)
        self.model._pseudo_labels = torch.tensor([0, 0, 0, 1, 1, 2])
        self.model._entropies = torch.tensor([0.9, 0.1, 0.5, 0.3, 0.2, 0.7])
        self.model._select()  # filter_k = 2
        kept = self.model._supports[:, 0].long()
        labels = self.model._pseudo_labels
        # Class 0 drops row 0 (highest entropy); classes 1 and 2 keep all.
        self.assertEqual(set(kept[labels == 0].tolist()), {1, 2})
        self.assertEqual(set(kept[labels == 1].tolist()), {3, 4})
        self.assertEqual(set(kept[labels == 2].tolist()), {5})
        self.assertTrue(
            torch.equal(self.model._entropies, torch.tensor([0.1, 0.5, 0.2, 0.3, 0.7]))
        )

    def test_keep_all_supports(self):
        model = T3A(dataset=self.dataset, hidden_dim=16, filter_k=-1).eval()
        model.enable_adaptation()
        with torch.no_grad():
            model(**self.batch)
            model(**self.batch)
        # 3 weight rows plus two batches of 8.
        self.assertEqual(model.num_supports, 3 + 16)

    def test_adaptation_changes_no_parameter(self):
        before = {k: v.clone() for k, v in self.model.state_dict().items()}
        self.model.eval()
        self.model.enable_adaptation()
        with torch.no_grad():
            self.model(**self.batch)
        for key, value in self.model.state_dict().items():
            torch.testing.assert_close(value, before[key])

    def test_adjusted_logits_match_manual_templates(self):
        model = T3A(dataset=self.dataset, hidden_dim=16, filter_k=-1).eval()
        model.enable_adaptation()
        x = self.batch["features"]
        with torch.no_grad():
            z = model.featurizer(x)
            weights = model.classifier.weight
            supports = torch.cat([weights, z])
            labels = torch.cat(
                [model.classifier(weights).argmax(1), model.classifier(z).argmax(1)]
            )
            one_hot = torch.nn.functional.one_hot(labels, 3).float()
            normed = torch.nn.functional.normalize(supports, dim=1)
            templates = torch.nn.functional.normalize(normed.T @ one_hot, dim=0)
            expected = z @ templates
            out = model(features=x)
        torch.testing.assert_close(out["logit"], expected)

    def test_reset_and_disable(self):
        self.model.eval()
        self.model.enable_adaptation()
        with torch.no_grad():
            self.model(**self.batch)
        self.assertGreater(self.model.num_supports, 0)
        self.model.reset_adaptation()
        self.assertEqual(self.model.num_supports, 0)
        self.model.disable_adaptation()
        with torch.no_grad():
            plain = self.model(**self.batch)["logit"]
            expected = self.model.classifier(
                self.model.featurizer(self.batch["features"])
            )
        torch.testing.assert_close(plain, expected)
        self.assertEqual(self.model.num_supports, 0)

    def test_enable_without_reset_keeps_memory(self):
        self.model.eval()
        self.model.enable_adaptation()
        with torch.no_grad():
            self.model(**self.batch)
        kept = self.model.num_supports
        self.model.disable_adaptation()
        self.model.enable_adaptation(reset=False)
        self.assertTrue(self.model.is_adapting)
        self.assertEqual(self.model.num_supports, kept)
        self.model.enable_adaptation()
        self.assertEqual(self.model.num_supports, 0)

    def test_non_float_feature_raises(self):
        codes = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "codes": ["a", "b"], "label": 0},
                {"patient_id": "p1", "codes": ["b", "c"], "label": 1},
                {"patient_id": "p2", "codes": ["c", "a"], "label": 2},
            ],
            input_schema={"codes": "sequence"},
            output_schema={"label": "multiclass"},
        )
        with self.assertRaises(ValueError):
            T3A(dataset=codes)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            T3A(dataset=self.dataset, filter_k=0)
        binary = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "features": [0.0, 1.0], "label": 0},
                {"patient_id": "p1", "features": [1.0, 0.0], "label": 1},
            ],
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
        )
        with self.assertRaises(ValueError):
            T3A(dataset=binary)


if __name__ == "__main__":
    unittest.main()
