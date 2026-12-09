"""ShowTell report generator, on small synthetic feature and image datasets."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ShowTell

REPORTS = [
    ["<start>", "no", "effusion", ".", "<end>"],
    ["<start>", "small", "left", "effusion", ".", "<end>"],
    ["<start>", "heart", "is", "enlarged", ".", "<end>"],
]


def feature_dataset(dim: int = 6):
    torch.manual_seed(0)
    samples = [
        {
            "patient_id": f"p{i}",
            "image_features": torch.randn(dim).tolist(),
            "findings": REPORTS[i % len(REPORTS)],
        }
        for i in range(4)
    ]
    return create_sample_dataset(
        samples, {"image_features": "tensor"}, {"findings": "sequence"}
    )


def batch_of(dataset, size: int = 4) -> dict:
    return next(iter(get_dataloader(dataset, batch_size=size)))


class TestShowTellFeatures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = feature_dataset()
        cls.batch = batch_of(cls.dataset)

    def setUp(self):
        torch.manual_seed(0)
        self.model = ShowTell(self.dataset, embedding_dim=8, hidden_dim=16)

    def test_instantiation_reads_vocabulary_and_feature_size(self):
        self.assertEqual(self.model.feature_key, "image_features")
        self.assertEqual(self.model.report_key, "findings")
        self.assertEqual(self.model.feature_dim, 6)
        self.assertEqual(self.model.vocab_size, len(self.model.vocab))
        self.assertIsNone(self.model.image_encoder)

    def test_forward_output_shapes(self):
        output = self.model(**self.batch)
        steps = self.batch["findings"].shape[1] - 1
        self.assertEqual(
            tuple(output["logit"].shape), (4, steps, self.model.vocab_size)
        )
        self.assertEqual(tuple(output["y_true"].shape), (4, steps))
        self.assertEqual(output["loss"].dim(), 0)
        self.assertTrue(torch.isfinite(output["loss"]))

    def test_backward_reaches_every_layer(self):
        self.model(**self.batch)["loss"].backward()
        for name in ("image_projection", "embedding", "lstm", "output_layer"):
            grads = [p.grad for p in getattr(self.model, name).parameters()]
            self.assertTrue(all(g is not None for g in grads), name)
            self.assertTrue(any(g.abs().sum() > 0 for g in grads), name)

    def test_padding_is_ignored_by_the_loss(self):
        batch = dict(self.batch)
        padded = torch.nn.functional.pad(batch["findings"], (0, 3))
        loss = self.model(**batch)["loss"]
        batch["findings"] = padded
        self.assertAlmostEqual(
            self.model(**batch)["loss"].item(), loss.item(), places=5
        )

    def test_scheduled_sampling_trains(self):
        self.model.train()
        self.model.sampling_probability = 1.0
        output = self.model(**self.batch)
        output["loss"].backward()
        self.assertTrue(torch.isfinite(output["loss"]))
        self.assertIsNotNone(self.model.output_layer.weight.grad)

    def test_greedy_generation(self):
        reports = self.model.generate(max_length=7, **self.batch)
        self.assertEqual(len(reports), 4)
        for report in reports:
            self.assertLessEqual(len(report), 7)
            self.assertNotIn("<start>", report)
            self.assertNotIn("<end>", report)

    def test_beam_search_generation(self):
        self.model.train()
        reports = self.model.generate(beam_size=3, max_length=7, **self.batch)
        self.assertEqual(len(reports), 4)
        self.assertTrue(all(len(r) <= 7 for r in reports))
        self.assertTrue(self.model.training, "generate restores the training mode")

    def test_beam_size_one_matches_greedy(self):
        greedy = self.model.generate(max_length=6, **self.batch)
        self.assertEqual(
            self.model.generate(beam_size=1, max_length=6, **self.batch), greedy
        )

    def test_length_bonus_never_shortens_the_report(self):
        short = self.model.generate(beam_size=3, max_length=8, **self.batch)
        long = self.model.generate(
            beam_size=3, max_length=8, length_bonus=5.0, **self.batch
        )
        for a, b in zip(short, long):
            self.assertGreaterEqual(len(b), len(a))

    def test_training_lowers_the_loss(self):
        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.05)
        first = self.model(**self.batch)["loss"].item()
        for _ in range(15):
            optimizer.zero_grad()
            self.model(**self.batch)["loss"].backward()
            optimizer.step()
        self.assertLess(self.model(**self.batch)["loss"].item(), first)

    def test_sampling_schedule(self):
        self.assertEqual(ShowTell.sampling_schedule(15), 0.0)
        self.assertEqual(ShowTell.sampling_schedule(16), 0.05)
        self.assertEqual(ShowTell.sampling_schedule(63), 0.15)
        self.assertEqual(ShowTell.sampling_schedule(500, maximum=0.25), 0.25)


class TestShowTellImages(unittest.TestCase):
    def test_image_input_uses_the_encoder(self):
        samples = [
            {
                "patient_id": f"p{i}",
                "image": torch.rand(1, 8, 8),
                "findings": REPORTS[i % 3],
            }
            for i in range(2)
        ]
        dataset = create_sample_dataset(
            samples, {"image": "tensor"}, {"findings": "sequence"}
        )
        # A "tensor" field of shape (1, 8, 8) is flattened like features.
        model = ShowTell(dataset, embedding_dim=4, hidden_dim=4)
        self.assertEqual(model.feature_dim, 64)
        encoder = nn.Sequential(
            nn.Conv2d(1, 3, 3), nn.AdaptiveAvgPool2d(1), nn.Flatten()
        )
        model.image_encoder = encoder
        model.image_projection = nn.Linear(3, 4)
        output = model(**batch_of(dataset, 2))
        output["loss"].backward()
        self.assertIsNotNone(encoder[0].weight.grad)

    def test_default_encoder_adapts_densenet_to_grayscale_and_pools(self):
        # A stand-in for torchvision's densenet121 keeps the test fast.
        trunk = nn.Sequential()
        trunk.add_module("conv0", nn.Conv2d(3, 64, 7, stride=2, padding=3))
        trunk.add_module("norm", nn.BatchNorm2d(64))
        fake = type("FakeDenseNet", (), {"features": trunk})()
        with patch("torchvision.models.densenet121", return_value=fake):
            encoder = ShowTell.default_image_encoder(in_channels=1)
        self.assertEqual(encoder[0].conv0.in_channels, 1)
        self.assertEqual(tuple(encoder(torch.zeros(2, 1, 16, 16)).shape), (2, 64))


class TestShowTellErrors(unittest.TestCase):
    def test_missing_start_token_raises(self):
        samples = [{"patient_id": "p0", "x": [0.0], "findings": ["a", "b"]}]
        dataset = create_sample_dataset(
            samples, {"x": "tensor"}, {"findings": "sequence"}
        )
        with self.assertRaises(ValueError):
            ShowTell(dataset)

    def test_two_inputs_raise(self):
        samples = [{"patient_id": "p0", "x": [0.0], "y": [1.0], "findings": REPORTS[0]}]
        dataset = create_sample_dataset(
            samples, {"x": "tensor", "y": "tensor"}, {"findings": "sequence"}
        )
        with self.assertRaises(ValueError):
            ShowTell(dataset)


if __name__ == "__main__":
    unittest.main()
