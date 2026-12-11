"""Tests for the DuETT model on small synthetic data."""

import unittest
import torch
from torch import Tensor
from torch.nn import functional as F
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.duett import DuETT

class TestDuETT(unittest.TestCase):
    """Unit tests for DuETT forward/backward passes, padding, and empty history."""
    @classmethod
    def setUpClass(cls) -> None:
        super().setUpClass()
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        rng = torch.Generator().manual_seed(42)
        samples = []
        for i, visits in enumerate((2, 0)):
            values = torch.randn(4, 2, generator=rng)
            counts = torch.randint(0, 4, (4, 2), generator=rng)
            ts = torch.cat((values.masked_fill(counts == 0, 0), counts), dim=-1)
            times = torch.arange(1, 5).float() / 16
            samples.append(
                {
                    "patient_id": f"p{i}",
                    "visit_id": f"v{i}",
                    "mortality": i,
                    "x_ts": ts,
                    "x_static": torch.tensor([0.1, 0.2]),
                    "times": times,
                    "history_ts": ts.repeat(visits, 1, 1),
                    "history_static": torch.ones(visits, 2),
                    "history_times": times.repeat(visits, 1),
                    "history_mask": torch.ones(visits, dtype=torch.bool),
                }
            )
        schema = {
            k: "tensor"
            for k in samples[0]
            if k not in {"patient_id", "visit_id", "mortality"}
        }
        cls.dataset = create_sample_dataset(samples, schema, {"mortality": "binary"})
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=2)))

    def make_model(self, kind: str, heads: int) -> DuETT:
        """Create a small DuETT model with a fixed seed for testing."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            return DuETT(
                self.dataset,
                n_features=2,
                static_dim=2,
                model_kind=kind,
                n_bins=4,
                embedding_dim=4,
                depth=1,
                ff_dim=16,
                dropout=0,
                hidden_dim=8,
                num_heads=heads,
                pos_frac=0.25,
            )

    def check_forward(self, kind: str, heads: int = 2) -> None:
        model = self.make_model(kind, heads)
        output = model(**self.batch)
        self.assertEqual(output["logit"].shape, (2, 1))
        torch.testing.assert_close(output["y_prob"], output["logit"].sigmoid())
        labels = self.batch["mortality"].float().reshape(2, 1)
        torch.testing.assert_close(output["y_true"], labels)
        expected = F.binary_cross_entropy_with_logits(
            output["logit"], labels, weight=torch.where(labels > 0, 2.0, 2 / 3)
        )
        torch.testing.assert_close(output["loss"], expected)
        output["loss"].backward()
        weights = [
            model.head[-1].weight,
            model.event_layers[0].qkv.weight,
            model.event_layers[0].output.weight,
            model.event_layers[0].feedforward[1].weight,
            model.time_layers[0].qkv.weight,
            model.time_layers[0].output.weight,
            model.time_layers[0].feedforward[1].weight,
        ]
        if kind != "baseline":
            weights.append(model.history_proj.weight)
        if kind == "attention":
            weights.append(model.attention.out_proj.weight)
        for weight in weights:
            self.assertIsNotNone(weight.grad)
            self.assertTrue(torch.isfinite(weight.grad).all())
            self.assertGreater(weight.grad.abs().sum().item(), 0)

    def test_baseline(self) -> None:
        self.check_forward("baseline")

    def test_pooling(self) -> None:
        self.check_forward("pooling")

    def test_attention_two_heads(self) -> None:
        self.check_forward("attention", 2)

    def test_attention_four_heads(self) -> None:
        self.check_forward("attention", 4)

    @torch.no_grad()
    def check_padding(self, kind: str) -> None:
        model = self.make_model(kind, 2).eval()
        batch = {
            k: v.clone()
            for k, v in self.batch.items()
            if isinstance(v, Tensor) and k != "mortality"
        }
        pred = model(**batch)
        self.assertEqual(set(pred), {"logit", "y_prob"})
        invalid = ~batch["history_mask"].bool()
        for key in ("history_ts", "history_static", "history_times"):
            batch[key][invalid] = float("nan")
        torch.testing.assert_close(model(**batch)["logit"], pred["logit"])
        batch["history_mask"].zero_()
        empty_logits = model(**batch)["logit"]
        for key in ("history_ts", "history_static", "history_times", "history_mask"):
            batch[key] = batch[key][:, :0]
        torch.testing.assert_close(model(**batch)["logit"], empty_logits)
        self.assertTrue(torch.isfinite(empty_logits).all())

    def test_pooling_padding_and_empty_history(self) -> None:
        self.check_padding("pooling")

    def test_attention_padding_and_empty_history(self) -> None:
        self.check_padding("attention")
