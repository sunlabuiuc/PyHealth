"""SPESCNNTransformer on small synthetic samples shaped like the output of
SPESSOZLocalization: padded responses plus a token mask."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import SPESCNNTransformer
from pyhealth.models.spes_cnn_transformer import (
    ResBlock1D,
    SPESTokenEncoder,
)

TOKENS, TIME = 6, 128
N_VALID = (4, 3, 6, 2)  # tokens of each sample before padding


def _samples(labels=(1, 0, 1, 0)):
    rng = np.random.default_rng(0)
    samples = []
    for i, (n, label) in enumerate(zip(N_VALID, labels)):
        mask = np.zeros(TOKENS, np.float32)
        mask[:n] = 1
        signal = rng.standard_normal((TOKENS, TIME)).astype(np.float32)
        signal[n:] = 0
        samples.append(
            {
                "patient_id": f"p{i}",
                "signal": signal,
                "channel_mask": mask,
                "label": label,
            }
        )
    return samples


def _dataset(samples=None, label_type="binary"):
    return create_sample_dataset(
        samples or _samples(),
        input_schema={"signal": "tensor", "channel_mask": "tensor"},
        output_schema={"label": label_type},
    )


class TestSPESCNNTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset()
        self.model = SPESCNNTransformer(self.dataset)
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=4)))

    def _eval(self, model=None, **batch):
        model = model or self.model
        model.eval()
        with torch.no_grad():
            return model(**batch)

    def test_defaults_follow_the_paper(self):
        self.assertEqual(self.model.embedding_dim, 16)
        self.assertEqual(self.model.transformer.num_layers, 2)
        layer = self.model.transformer.layers[0]
        self.assertEqual(layer.self_attn.num_heads, 2)  # embedding_dim // 8
        self.assertAlmostEqual(layer.dropout.p, 0.46)

    def test_forward_outputs(self):
        out = self.model(**self.batch)
        self.assertEqual(set(out), {"logit", "y_prob", "loss", "y_true"})
        self.assertEqual(tuple(out["logit"].shape), (4, 1))
        self.assertEqual(tuple(out["y_prob"].shape), (4, 1))
        self.assertEqual(tuple(out["y_true"].shape), (4, 1))
        self.assertEqual(out["loss"].dim(), 0)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertTrue(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all())

    def test_forward_without_label(self):
        batch = {k: v for k, v in self.batch.items() if k != "label"}
        out = self.model(**batch)
        self.assertEqual(set(out), {"logit", "y_prob"})

    def test_embed(self):
        out = self.model(**self.batch, embed=True)
        self.assertEqual(tuple(out["embed"].shape), (4, 16))

    def test_backward_reaches_cnn_cls_and_head(self):
        out = self.model(**self.batch)
        out["loss"].backward()
        for name, param in self.model.named_parameters():
            if name.startswith(("encoder.branches.0.stem.0", "cls_token", "head.3")):
                self.assertIsNotNone(param.grad, name)
                self.assertTrue(torch.isfinite(param.grad).all(), name)

    def test_padding_values_do_not_matter(self):
        batch = dict(self.batch)
        noisy = batch["signal"].clone()
        pad = batch["channel_mask"] < 0.5
        noisy[pad] = torch.randn(int(pad.sum()), TIME) * 50
        a = self._eval(**batch)["logit"]
        b = self._eval(**dict(batch, signal=noisy))["logit"]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_extra_padding_tokens_do_not_matter(self):
        batch = dict(self.batch)
        extra = torch.zeros(4, 3, TIME)
        longer = dict(
            batch,
            signal=torch.cat([batch["signal"], extra], dim=1),
            channel_mask=torch.cat([batch["channel_mask"], torch.zeros(4, 3)], dim=1),
        )
        a = self._eval(**batch)["logit"]
        b = self._eval(**longer)["logit"]
        self.assertTrue(torch.allclose(a, b, atol=1e-5))

    def test_token_order_does_not_matter(self):
        batch = dict(self.batch)
        perm = torch.randperm(TOKENS)
        shuffled = dict(
            batch,
            signal=batch["signal"][:, perm],
            channel_mask=batch["channel_mask"][:, perm],
        )
        a = self._eval(**batch)["logit"]
        b = self._eval(**shuffled)["logit"]
        self.assertTrue(torch.allclose(a, b, atol=1e-4))

    def test_sample_without_tokens_gives_finite_output(self):
        batch = dict(self.batch, channel_mask=torch.zeros(4, TOKENS))
        out = self._eval(**batch)
        self.assertTrue(torch.isfinite(out["logit"]).all())
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_evaluation_is_deterministic(self):
        a = self._eval(**self.batch)["logit"]
        b = self._eval(**self.batch)["logit"]
        self.assertTrue(torch.equal(a, b))

    def test_augmentation_only_removes_tokens_and_keeps_one(self):
        model = SPESCNNTransformer(self.dataset, max_channel_dropout=0.9)
        model.train()
        valid = self.batch["channel_mask"] > 0.5
        for _ in range(50):
            _, kept = model._augment(self.batch["signal"], valid)
            self.assertTrue((kept & ~valid).sum() == 0)
            self.assertTrue((kept.sum(dim=1) >= 1).all())

    def test_augmentation_can_be_switched_off(self):
        model = SPESCNNTransformer(self.dataset, noise_std=0.0, max_channel_dropout=0.0)
        valid = self.batch["channel_mask"] > 0.5
        signal, kept = model._augment(self.batch["signal"], valid)
        self.assertTrue(torch.equal(signal, self.batch["signal"]))
        self.assertTrue(torch.equal(kept, valid))

    def test_pos_weight_raises_the_loss_of_positives(self):
        plain = self._eval(**self.batch)["loss"]
        weighted_model = SPESCNNTransformer(self.dataset, pos_weight=5.0)
        weighted_model.load_state_dict(self.model.state_dict(), strict=False)
        weighted = self._eval(weighted_model, **self.batch)["loss"]
        self.assertGreater(float(weighted), float(plain))

    def test_trains_on_a_tiny_batch(self):
        model = SPESCNNTransformer(
            self.dataset, dropout=0.0, noise_std=0.0, max_channel_dropout=0.0
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
        model.train()
        first = model(**self.batch)["loss"].item()
        for _ in range(40):
            optimizer.zero_grad()
            loss = model(**self.batch)["loss"]
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), first)

    def test_wrong_shapes_are_refused(self):
        with self.assertRaises(ValueError):
            self.model(**dict(self.batch, channel_mask=torch.ones(4, TOKENS + 1)))
        with self.assertRaises(ValueError):
            self.model(**dict(self.batch, signal=self.batch["signal"][:, 0]))

    def test_invalid_options(self):
        for kwargs in (
            {"kernel_sizes": (8,)},
            {"kernel_sizes": ()},
            {"num_heads": 3},
            {"num_layers": 0},
            {"dropout": 1.0},
            {"noise_std": -1.0},
            {"max_channel_dropout": 1.0},
            {"pos_weight": 0.0},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                SPESCNNTransformer(self.dataset, **kwargs)

    def test_needs_a_binary_label(self):
        samples = _samples(labels=(0, 1, 2, 1))
        dataset = _dataset(samples, label_type="multiclass")
        with self.assertRaises(ValueError):
            SPESCNNTransformer(dataset)


class TestBuildingBlocks(unittest.TestCase):
    def test_res_block_shapes(self):
        self.assertEqual(
            tuple(ResBlock1D(8, 16, 7, 2)(torch.randn(5, 8, 100)).shape), (5, 16, 50)
        )
        self.assertEqual(
            tuple(ResBlock1D(8, 8, 15, 1)(torch.randn(5, 8, 33)).shape), (5, 8, 33)
        )

    def test_token_encoder_shape(self):
        encoder = SPESTokenEncoder(embedding_dim=16)
        self.assertEqual(tuple(encoder(torch.randn(10, 1, 2029)).shape), (10, 16))

    def test_token_encoder_accepts_short_signals(self):
        encoder = SPESTokenEncoder(embedding_dim=8, kernel_sizes=(31,))
        self.assertEqual(tuple(encoder(torch.randn(2, 1, 40)).shape), (2, 8))


if __name__ == "__main__":
    unittest.main()
