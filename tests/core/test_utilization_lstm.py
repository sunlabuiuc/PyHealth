"""Tests for the healthcare-utilization LSTM.

Uses two synthetic patients and tiny hidden sizes. No external dataset.
"""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import UtilizationLSTM
from pyhealth.models.utilization_lstm import EmbeddingConvolution


def _nested_samples() -> list[dict]:
    return [
        {
            "patient_id": "p0",
            "visits": [["E11", "I10"], ["E11"], ["N18", "I10"]],
            "visit_count": 4.0,
        },
        {
            "patient_id": "p1",
            "visits": [["I10"], ["E11", "N18"]],
            "visit_count": 9.0,
        },
    ]


class TestEmbeddingConvolution(unittest.TestCase):
    """Shape and gradient checks for the intra-visit convolution."""

    def test_forward_shape(self) -> None:
        layer = EmbeddingConvolution(in_channels=4, inter_channels=8, dropout=0.0)
        visits = torch.randn(2, 4, 3, 16)
        output = layer(visits)
        self.assertEqual(output.shape, (2, 3, 16))
        self.assertTrue(torch.isfinite(output).all())

    def test_backward(self) -> None:
        layer = EmbeddingConvolution(in_channels=3, inter_channels=4, dropout=0.0)
        visits = torch.randn(2, 3, 2, 8)
        layer(visits).sum().backward()
        grads = [p.grad is not None for p in layer.parameters() if p.requires_grad]
        self.assertTrue(any(grads))

    def test_rejects_wrong_width(self) -> None:
        layer = EmbeddingConvolution(in_channels=2, inter_channels=4)
        with self.assertRaises(ValueError):
            layer(torch.randn(2, 3, 2, 4))


class TestUtilizationLSTM(unittest.TestCase):
    """Forward, backward, and configuration checks on synthetic visits."""

    def setUp(self) -> None:
        self.dataset = create_sample_dataset(
            samples=_nested_samples(),
            input_schema={"visits": "nested_sequence"},
            output_schema={"visit_count": "regression"},
            dataset_name="util_test",
        )
        self.model = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
            conv_channels=4,
            fc_dim=4,
        )

    def _batch(self) -> dict:
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        return next(iter(loader))

    def test_initialization(self) -> None:
        self.assertIsInstance(self.model, UtilizationLSTM)
        self.assertEqual(self.model.feature_keys, ["visits"])
        self.assertEqual(self.model.label_key, "visit_count")
        self.assertEqual(self.model.mode, "regression")
        self.assertIn("visits", self.model.convs)
        self.assertIn("visits", self.model.attentions)

    def test_forward_shapes(self) -> None:
        self.model.eval()
        with torch.no_grad():
            output = self.model(**self._batch())
        self.assertEqual(output["logit"].shape, (2, 1))
        self.assertEqual(output["y_prob"].shape, (2, 1))
        self.assertEqual(output["y_true"].shape, (2, 1))
        self.assertEqual(output["loss"].shape, ())
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_backward(self) -> None:
        output = self.model(**self._batch())
        output["loss"].backward()
        has_grad = any(
            param.grad is not None
            for param in self.model.parameters()
            if param.requires_grad
        )
        self.assertTrue(has_grad)

    def test_embed_flag(self) -> None:
        batch = self._batch()
        batch["embed"] = True
        self.model.eval()
        with torch.no_grad():
            output = self.model(**batch)
        self.assertEqual(output["embed"].shape, (2, self.model.hidden_dim))

    def test_nonnegative_regression(self) -> None:
        model = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
            conv_channels=4,
            nonnegative=True,
        )
        model.eval()
        with torch.no_grad():
            output = model(**self._batch())
        self.assertTrue(torch.all(output["y_prob"] >= 0))

    def test_sum_aggregator_and_mean_pool(self) -> None:
        model = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=2,
            dropout=0.0,
            num_heads=2,
            use_conv=False,
            pool="mean",
            combine="sum",
        )
        self.assertEqual(len(model.convs), 0)
        model.eval()
        with torch.no_grad():
            output = model(**self._batch())
        self.assertEqual(output["logit"].shape, (2, 1))

    def test_no_attention(self) -> None:
        model = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
            use_attention=False,
        )
        self.assertEqual(len(model.attentions), 0)
        output = model(**self._batch())
        output["loss"].backward()
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_smooth_l1_loss(self) -> None:
        model = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
            conv_channels=4,
            robust_loss=True,
        )
        output = model(**self._batch())
        output["loss"].backward()
        self.assertEqual(output["loss"].shape, ())

    def test_flat_sequence(self) -> None:
        dataset = create_sample_dataset(
            samples=[
                {
                    "patient_id": "p0",
                    "codes": ["E11", "I10", "N18"],
                    "visit_count": 2.0,
                },
                {
                    "patient_id": "p1",
                    "codes": ["I10", "E11"],
                    "visit_count": 5.0,
                },
            ],
            input_schema={"codes": "sequence"},
            output_schema={"visit_count": "regression"},
            dataset_name="flat_util",
        )
        model = UtilizationLSTM(
            dataset=dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
        )
        self.assertNotIn("codes", model.convs)
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        output = model(**next(iter(loader)))
        self.assertEqual(output["y_prob"].shape, (2, 1))

    def test_state_dict_roundtrip(self) -> None:
        batch = self._batch()
        self.model.eval()
        with torch.no_grad():
            before = self.model(**batch)["logit"].clone()
        rebuilt = UtilizationLSTM(
            dataset=self.dataset,
            embedding_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            num_heads=2,
            conv_channels=4,
            fc_dim=4,
        )
        rebuilt.load_state_dict(self.model.state_dict())
        rebuilt.eval()
        with torch.no_grad():
            after = rebuilt(**batch)["logit"]
        self.assertTrue(torch.allclose(before, after))

    def test_rejects_bad_heads(self) -> None:
        with self.assertRaises(ValueError):
            UtilizationLSTM(
                dataset=self.dataset,
                hidden_dim=8,
                num_heads=3,
            )

    def test_prediction_without_label(self) -> None:
        batch = self._batch()
        del batch["visit_count"]
        self.model.eval()
        with torch.no_grad():
            output = self.model(**batch)
        self.assertNotIn("loss", output)
        self.assertEqual(output["y_prob"].shape, (2, 1))


if __name__ == "__main__":
    unittest.main()
