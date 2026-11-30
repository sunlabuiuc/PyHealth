"""Tests for the RobustSHy incomplete-history extension."""

import unittest
from unittest.mock import patch

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RobustSHy, SHy


ANCESTORS = {
    "4280": ["428", "390-459"],
    "4019": ["401", "390-459"],
    "25000": ["250", "240-279"],
    "2724": ["272", "240-279"],
    "5849": ["584", "580-629"],
}

SAMPLES = [
    {
        "patient_id": "p0",
        "conditions": [["4280", "25000"], ["4019", "2724"]],
        "next_conditions": ["4280"],
    },
    {
        "patient_id": "p1",
        "conditions": [["2724"], ["25000", "5849"]],
        "next_conditions": ["4019"],
    },
]

SMALL = {
    "code_ancestors": ANCESTORS,
    "dim_per_level": 4,
    "num_levels": 3,
    "hgnn_dim": 8,
    "num_heads": 2,
    "emb_dim": 8,
    "num_phenotypes": 2,
    "num_cos_heads": 2,
    "hidden_dim": 8,
    "key_dim": 8,
    "num_attention_heads": 2,
    "add_ratio": 0.0,
    "stochastic_eval": False,
}


class TestRobustSHy(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = create_sample_dataset(
            samples=SAMPLES,
            input_schema={"conditions": "nested_sequence"},
            output_schema={"next_conditions": "multilabel"},
            dataset_name="robust_shy_test",
        )
        cls.batch = next(
            iter(get_dataloader(cls.dataset, batch_size=2))
        )

    def make_model(self, **overrides):
        kwargs = dict(SMALL)
        kwargs.update(overrides)
        return RobustSHy(self.dataset, **kwargs)

    def test_instantiation(self):
        model = self.make_model(history_dropout=0.25)
        self.assertIsInstance(model, RobustSHy)
        self.assertEqual(model.history_dropout, 0.25)

    def test_invalid_history_dropout(self):
        with self.assertRaises(ValueError):
            self.make_model(history_dropout=-0.1)

        with self.assertRaises(ValueError):
            self.make_model(history_dropout=1.1)

    def test_forward_applies_dropout_only_during_training(self):
        model = self.make_model(history_dropout=1.0)
        original_conditions = self.batch["conditions"]

        with patch.object(
            SHy,
            "forward",
            autospec=True,
            return_value={},
        ) as shy_forward:
            model.train()
            model(**self.batch)

            training_conditions = shy_forward.call_args.kwargs["conditions"]

            self.assertEqual(
                int((training_conditions > 0).sum()),
                0,
            )

            shy_forward.reset_mock()

            model.eval()
            model(**self.batch)

            eval_conditions = shy_forward.call_args.kwargs["conditions"]

            torch.testing.assert_close(
                eval_conditions,
                original_conditions,
            )

    def test_history_dropout_rate_with_fixed_seed(self):
        model = self.make_model(history_dropout=0.25)

        conditions = torch.ones(
            (100, 10, 10),
            dtype=torch.long,
        )

        torch.manual_seed(0)
        dropped = model._drop_history(conditions)

        dropped_fraction = float((dropped == 0).sum()) / conditions.numel()

        self.assertAlmostEqual(
            dropped_fraction,
            0.25,
            delta=0.02,
        )

    def test_training_with_full_history_dropout_is_finite(self):
        model = self.make_model(history_dropout=1.0)
        model.train()

        out = model(**self.batch)

        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertTrue(bool(torch.isfinite(out["y_prob"]).all()))
        out["loss"].backward()


if __name__ == "__main__":
    unittest.main()
