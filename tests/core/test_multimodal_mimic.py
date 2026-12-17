"""Unit tests for MultimodalMIMIC (Zhang et al., ICML 2023)."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    CrossModalTransformerEncoder,
    GateMLP,
    MAGGate,
    MultimodalMIMIC,
    MultimodalMIMICLayer,
    MultiTimeAttention,
    OuterFusion,
    TimeEmbedding,
    UnimodalTransformerEncoder,
    forward_fill_impute,
)
from pyhealth.trainer import Trainer


class _DummyTextEncoder(nn.Module):
    """Minimal note encoder mimicking HuggingFace transformer outputs."""

    def __init__(self, vocab_size: int = 32, hidden_size: int = 16, return_obj: bool = True):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=hidden_size)
        self.emb = nn.Embedding(vocab_size, hidden_size)
        self.return_obj = return_obj

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None):
        hidden = self.emb(input_ids)
        if self.return_obj:
            return SimpleNamespace(last_hidden_state=hidden)
        return (hidden,)


def _make_multimodal_samples(multilabel: bool = False, include_reg_ts: bool = False):
    samples = []
    for idx in range(4):
        sample = {
            "patient_id": f"p{idx}",
            "ts": [
                [0.5 + 0.1 * idx, 1.0, 0.2, 0.4],
                [0.2, 0.0, 0.6, 0.1 * idx],
                [0.8, 1.2, 0.3, 0.5],
            ],
            "ts_mask": [
                [1.0, 1.0, 1.0, 1.0],
                [1.0, 0.0, 1.0, 1.0],
                [1.0, 1.0, 0.0, 1.0],
            ],
            "ts_tt": [0.1, 0.45, 0.85],
            "text": [
                [0.1 * (idx + 1)] * 8,
                [0.2 * (idx + 1)] * 8 if idx % 2 == 0 else [0.0] * 8,
            ],
            "text_tt": [0.2, 0.7 if idx % 2 == 0 else 0.0],
            "text_mask": [1.0, 1.0 if idx % 2 == 0 else 0.0],
            "label": (
                (["pheno_a", "pheno_b"] if idx % 2 == 0 else ["pheno_b", "pheno_c"])
                if multilabel
                else idx % 2
            ),
        }
        if include_reg_ts:
            sample["reg_ts"] = [[0.1] * 8 for _ in range(8)]
        samples.append(sample)
    return samples


class TestMultimodalMIMICComponents(unittest.TestCase):
    """Tests for individual MultimodalMIMIC building blocks."""

    def test_forward_fill_uses_chronological_order_with_stable_ties(self):
        values = torch.tensor(
            [
                [[20.0, 2.0], [10.0, 1.0], [30.0, 3.0]],
                [[10.0, 1.0], [20.0, 2.0], [30.0, 3.0]],
            ]
        )
        times = torch.tensor([[0.2, 0.1, 0.2], [0.1, 0.2, 0.2]])
        mask = torch.tensor(
            [
                [[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
                [[1.0, 1.0], [1.0, 1.0], [1.0, 0.0]],
            ]
        )
        result = forward_fill_impute(values, times, mask, tt_max=4)
        expected = torch.tensor([30.0, 2.0, 1.0, 1.0])
        torch.testing.assert_close(result[0, 0], expected)
        torch.testing.assert_close(result[1, 0], expected)
        torch.testing.assert_close(result[0], result[1])

    def test_forward_fill_impute(self):
        x_ts = torch.tensor([[[1.5, 0.0], [0.0, 2.5], [3.0, 4.0]]])
        ts_mask = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
        ts_tt = torch.tensor([[0.0, 0.5, 1.5]])  # 1.5 -> out of range (>= tt_max)

        reg = forward_fill_impute(x_ts, ts_tt, ts_mask, tt_max=4, normalized_time=True)
        self.assertEqual(reg.shape, (1, 4, 4))
        # Bin 0: feat0=1.5 observed, feat1=0.0 unobserved
        self.assertAlmostEqual(reg[0, 0, 0].item(), 1.5)
        self.assertAlmostEqual(reg[0, 0, 2].item(), 1.0)
        self.assertAlmostEqual(reg[0, 0, 3].item(), 0.0)
        # Bin 1: forward-filled feat0=1.5, mask=0
        self.assertAlmostEqual(reg[0, 1, 0].item(), 1.5)
        self.assertAlmostEqual(reg[0, 1, 2].item(), 0.0)
        # Bin 2: feat1=2.5 observed, feat0 still 1.5
        self.assertAlmostEqual(reg[0, 2, 0].item(), 1.5)
        self.assertAlmostEqual(reg[0, 2, 1].item(), 2.5)
        self.assertAlmostEqual(reg[0, 2, 3].item(), 1.0)
        # Bin 3: both forward-filled
        self.assertAlmostEqual(reg[0, 3, 1].item(), 2.5)

        # Raw (unnormalized) timestamps
        reg_raw = forward_fill_impute(
            x_ts[:, :2], torch.tensor([[0.0, 2.0]]), ts_mask[:, :2],
            tt_max=4, normalized_time=False,
        )
        self.assertTrue(torch.allclose(reg, reg_raw))

    def test_forward_fill_impute_keeps_end_of_window(self):
        x_ts = torch.tensor([[[1.0], [7.0]]])
        ts_mask = torch.ones(1, 2, 1)
        reg = forward_fill_impute(x_ts, torch.tensor([[0.0, 1.0]]), ts_mask, tt_max=4)
        # t == 1.0 lands in the last bin instead of being dropped.
        self.assertAlmostEqual(reg[0, 3, 0].item(), 7.0)
        self.assertAlmostEqual(reg[0, 3, 1].item(), 1.0)

    def test_time_embedding(self):
        te = TimeEmbedding(embed_time=16)
        out = te(torch.linspace(0.0, 1.0, 5).unsqueeze(0))
        self.assertEqual(out.shape, (1, 5, 16))
        with self.assertRaises(ValueError):
            TimeEmbedding(embed_time=1)

    def test_multi_time_attention_masks_and_validation(self):
        mta = MultiTimeAttention(input_dim=6, hidden_dim=16, embed_time=16, num_heads=4)
        q = torch.randn(1, 8, 16)
        k = torch.randn(2, 5, 16)
        v = torch.randn(2, 5, 6)

        # 3D per-feature mask including an all-zero feature row (no NaN)
        mask_3d = torch.ones(2, 5, 6)
        mask_3d[0, :, 0] = 0.0
        out_3d = mta(q, k, v, mask_3d)
        self.assertEqual(out_3d.shape, (2, 8, 16))
        self.assertTrue(torch.isfinite(out_3d).all())

        # 2D shared mask including an all-zero patient (no NaN)
        mask_2d = torch.ones(2, 5)
        mask_2d[1, :] = 0.0
        out_2d = mta(q, k, v, mask_2d)
        self.assertEqual(out_2d.shape, (2, 8, 16))
        self.assertTrue(torch.isfinite(out_2d).all())

        # Unmasked path
        out_none = mta(q, k, v, None)
        self.assertEqual(out_none.shape, (2, 8, 16))

        with self.assertRaises(ValueError):
            MultiTimeAttention(input_dim=6, hidden_dim=16, embed_time=15, num_heads=4)

    def test_fusion_modules(self):
        gate = GateMLP(input_dim=16, hidden_size=8, output_dim=1)
        g_out = gate(torch.randn(2, 16))
        self.assertEqual(g_out.shape, (2, 1))
        self.assertTrue(((g_out >= 0.0) & (g_out <= 1.0)).all())

        mag = MAGGate(inp1_size=16, inp2_size=16, dropout=0.1)
        self.assertEqual(mag(torch.randn(2, 16), torch.zeros(2, 16)).shape, (2, 16))

        outer = OuterFusion(inp1_size=8, inp2_size=8, n_neurons=16)
        self.assertEqual(outer(torch.randn(2, 8), torch.randn(2, 8)).shape, (2, 16))

        uni = UnimodalTransformerEncoder(
            embed_dim=16, num_heads=4, num_layers=1, q_seq_len=6, kv_seq_len=4
        )
        self.assertEqual(
            uni(torch.randn(6, 2, 16), torch.randn(4, 2, 16), torch.randn(4, 2, 16)).shape,
            (6, 2, 16),
        )

        cross = CrossModalTransformerEncoder(
            embed_dim=16, num_heads=4, num_layers=1, seq_len=6
        )
        h_txt, h_ts = cross(torch.randn(6, 2, 16), torch.randn(6, 2, 16))
        self.assertEqual(h_txt.shape, (6, 2, 16))
        self.assertEqual(h_ts.shape, (6, 2, 16))


class TestMultimodalMIMICLayer(unittest.TestCase):
    """Tests for MultimodalMIMICLayer modes, fusion strategies, and validation."""

    def setUp(self):
        self.x_ts = torch.randn(2, 5, 4)
        self.x_ts_mask = torch.ones(2, 5, 4)
        self.ts_tt = torch.linspace(0.0, 0.9, 5).unsqueeze(0).expand(2, -1)
        self.x_txt = torch.randn(2, 3, 8)
        self.text_tt = torch.linspace(0.1, 0.9, 3).unsqueeze(0).expand(2, -1)
        self.text_mask = torch.ones(2, 3)

    def test_all_cross_methods(self):
        for method in ("self_cross", "mult", "mag_gate", "outer", "concat"):
            layer = MultimodalMIMICLayer(
                ts_dim=4,
                text_dim=8,
                embed_dim=16,
                embed_time=16,
                num_time_heads=4,
                num_heads=4,
                num_layers=1,
                cross_layers=1,
                tt_max=6,
                cross_method=method,
                num_labels=2,
            )
            out = layer(
                self.x_ts,
                self.x_ts_mask,
                self.ts_tt,
                x_txt=self.x_txt,
                text_tt=self.text_tt,
                text_mask=self.text_mask,
            )
            self.assertEqual(out.shape, (2, 2), f"Failed for cross_method={method}")
            self.assertTrue(torch.isfinite(out).all())

    def test_all_mixup_levels_and_ts_branches(self):
        for level in ("batch", "batch_seq", "batch_seq_feature"):
            layer = MultimodalMIMICLayer(
                ts_dim=4,
                text_dim=8,
                embed_dim=16,
                embed_time=16,
                num_time_heads=4,
                num_heads=4,
                num_layers=1,
                cross_layers=1,
                tt_max=6,
                mixup_level=level,
            )
            out = layer(
                self.x_ts,
                self.x_ts_mask,
                self.ts_tt,
                x_txt=self.x_txt,
                text_tt=self.text_tt,
                text_mask=self.text_mask,
            )
            self.assertEqual(out.shape, (2, 1))

        # Irregular TS only + non-irregular text
        layer_irg = MultimodalMIMICLayer(
            ts_dim=4,
            text_dim=8,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            cross_layers=1,
            tt_max=6,
            use_reg_ts=False,
            use_irregular_text=False,
            text_seq_num=3,
        )
        out_irg = layer_irg(self.x_ts, self.x_ts_mask, self.ts_tt, x_txt=self.x_txt)
        self.assertEqual(out_irg.shape, (2, 1))

        # Regular TS only, TS-only model_type
        layer_reg = MultimodalMIMICLayer(
            ts_dim=4,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            tt_max=6,
            model_type="ts",
            use_irregular_ts=False,
            use_reg_ts=True,
        )
        out_reg = layer_reg(self.x_ts, self.x_ts_mask, self.ts_tt)
        self.assertEqual(out_reg.shape, (2, 1))

    def test_custom_text_encoder(self):
        for return_obj in (True, False):
            enc = _DummyTextEncoder(vocab_size=32, hidden_size=16, return_obj=return_obj)
            layer = MultimodalMIMICLayer(
                ts_dim=4,
                text_dim=16,
                embed_dim=16,
                embed_time=16,
                num_time_heads=4,
                num_heads=4,
                num_layers=1,
                cross_layers=1,
                tt_max=6,
                text_encoder=enc,
            )
            token_ids = torch.randint(0, 32, (2, 3, 5))
            attn_mask = torch.ones(2, 3, 5, dtype=torch.long)
            out = layer(
                self.x_ts,
                self.x_ts_mask,
                self.ts_tt,
                x_txt=token_ids,
                text_attn_mask=attn_mask if return_obj else None,
            )
            self.assertEqual(out.shape, (2, 1))

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            MultimodalMIMICLayer(ts_dim=4, model_type="invalid")
        with self.assertRaises(ValueError):
            MultimodalMIMICLayer(ts_dim=4, cross_method="invalid")
        with self.assertRaises(ValueError):
            MultimodalMIMICLayer(ts_dim=4, mixup_level="invalid")
        with self.assertRaises(ValueError):
            MultimodalMIMICLayer(ts_dim=4, use_irregular_ts=False, use_reg_ts=False)
        for kernel_size in (0, 2):
            with self.assertRaises(ValueError):
                MultimodalMIMICLayer(ts_dim=4, kernel_size=kernel_size)

        layer = MultimodalMIMICLayer(
            ts_dim=4,
            text_dim=8,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            cross_layers=1,
            tt_max=6,
        )
        with self.assertRaises(ValueError):
            layer(self.x_ts, self.x_ts_mask, self.ts_tt)


class TestMultimodalMIMIC(unittest.TestCase):
    """End-to-end PyHealth 2.0 tests for MultimodalMIMIC."""

    def _build_dataset(self, multilabel: bool = False, include_reg_ts: bool = False):
        input_schema = {
            "ts": "tensor",
            "ts_mask": "tensor",
            "ts_tt": "tensor",
            "text": "tensor",
            "text_tt": "tensor",
            "text_mask": "tensor",
        }
        if include_reg_ts:
            input_schema["reg_ts"] = "tensor"
        output_schema = {"label": "multilabel" if multilabel else "binary"}
        return create_sample_dataset(
            samples=_make_multimodal_samples(
                multilabel=multilabel, include_reg_ts=include_reg_ts
            ),
            input_schema=input_schema,
            output_schema=output_schema,
            dataset_name="mimic_irg_test",
        )

    def test_binary_forward_backward_and_trainer(self):
        dataset = self._build_dataset(multilabel=False, include_reg_ts=True)
        model = MultimodalMIMIC(
            dataset=dataset,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            cross_layers=1,
            tt_max=8,
        )
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        out = model(**batch)
        self.assertIn("loss", out)
        self.assertIn("logit", out)
        self.assertIn("y_prob", out)
        self.assertIn("y_true", out)
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertTrue(torch.isfinite(out["loss"]))

        out["loss"].backward()
        has_grad = any(
            p.grad is not None and p.grad.abs().sum() > 0
            for p in model.parameters()
            if p.requires_grad
        )
        self.assertTrue(has_grad)

        # Label-free inference
        batch_no_label = {k: v for k, v in batch.items() if k != "label"}
        with torch.no_grad():
            pred = model(**batch_no_label)
        self.assertNotIn("loss", pred)
        self.assertEqual(pred["y_prob"].shape, (2, 1))

        # Trainer integration
        trainer = Trainer(model=model, device="cpu")
        trainer.train(train_dataloader=loader, epochs=1)
        scores = trainer.evaluate(loader)
        self.assertIsInstance(scores, dict)

    def test_multilabel_phenotyping(self):
        dataset = self._build_dataset(multilabel=True)
        model = MultimodalMIMIC(
            dataset=dataset,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            cross_layers=1,
            tt_max=8,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (2, 3))
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_ts_only_and_inferred_masks_and_times(self):
        samples = [
            {
                "patient_id": "p0",
                "ts": [[1.0, float("nan")], [0.5, 0.2], [0.3, 0.4]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "ts": [[0.2, 0.3], [float("nan"), 0.6], [0.1, 0.8]],
                "label": 0,
            },
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"ts": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="ts_only_test",
        )
        model = MultimodalMIMIC(
            dataset=dataset,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            tt_max=6,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_inferred_mask_and_times_ignore_padding(self):
        samples = [
            {
                "patient_id": "p0",
                "ts": [[1.0, float("nan")], [0.5, 0.2], [0.3, 0.4], [0.6, 0.1]],
                "label": 1,
            },
            {"patient_id": "p1", "ts": [[0.2, 0.3], [0.1, 0.8]], "label": 0},
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"ts": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="ts_padding_test",
        )
        model = MultimodalMIMIC(
            dataset=dataset,
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            tt_max=6,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        x_ts, x_ts_mask, ts_tt = model._prepare_ts_inputs(batch)
        self.assertEqual(x_ts.shape, (2, 4, 2))
        # The two zero-padded steps of p1 are unobserved.
        self.assertTrue(torch.equal(x_ts_mask[1, 2:], torch.zeros(2, 2)))
        self.assertTrue(torch.equal(x_ts_mask[1, :2], torch.ones(2, 2)))
        self.assertEqual(x_ts_mask[0, 0, 1].item(), 0.0)
        # Each sample's inferred times span [0, 1] over its own length.
        self.assertTrue(torch.allclose(ts_tt[0], torch.tensor([0.0, 1 / 3, 2 / 3, 1.0])))
        self.assertTrue(torch.allclose(ts_tt[1], torch.tensor([0.0, 1.0, 0.0, 0.0])))
        out = model(**batch)
        self.assertTrue(torch.isfinite(out["loss"]))

    def test_text_encoder_through_model(self):
        samples = []
        for idx in range(2):
            samples.append(
                {
                    "patient_id": f"p{idx}",
                    "ts": [[0.5, 1.0], [0.2, 0.3], [0.8, 1.2]],
                    "ts_tt": [0.1, 0.5, 1.0],
                    # p1 has one note; the collate function pads in a second.
                    "text": [[3, 5, 7, 0], [4, 9, 0, 0]] if idx == 0 else [[2, 6, 0, 0]],
                    "text_attn_mask": [[1, 1, 1, 0], [1, 1, 0, 0]]
                    if idx == 0
                    else [[1, 1, 0, 0]],
                    "text_tt": [0.2, 0.7] if idx == 0 else [0.4],
                    "label": idx,
                }
            )
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={
                "ts": "tensor",
                "ts_tt": "tensor",
                "text": "tensor",
                "text_attn_mask": "tensor",
                "text_tt": "tensor",
            },
            output_schema={"label": "binary"},
            dataset_name="text_encoder_test",
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        self.assertEqual(batch["text"].dtype, torch.float32)
        for attn_key in ("text_attn_mask", None):
            model = MultimodalMIMIC(
                dataset=dataset,
                text_attn_mask_key=attn_key,
                text_encoder=_DummyTextEncoder(vocab_size=16, hidden_size=16),
                embed_dim=16,
                embed_time=16,
                num_time_heads=4,
                num_heads=4,
                num_layers=1,
                cross_layers=1,
                tt_max=6,
            )
            out = model(**batch)
            self.assertEqual(out["y_prob"].shape, (2, 1))
            self.assertTrue(torch.isfinite(out["loss"]))
            out["loss"].backward()

        class _NoConfigEncoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb = nn.Embedding(16, 12)

            def forward(self, input_ids, attention_mask=None):
                return self.emb(input_ids).mean(dim=1)

        model_kwargs = dict(
            embed_dim=16,
            embed_time=16,
            num_time_heads=4,
            num_heads=4,
            num_layers=1,
            cross_layers=1,
            tt_max=6,
        )
        with self.assertRaises(ValueError):
            MultimodalMIMIC(dataset=dataset, text_encoder=_NoConfigEncoder(), **model_kwargs)
        model = MultimodalMIMIC(
            dataset=dataset, text_encoder=_NoConfigEncoder(), text_dim=12, **model_kwargs
        )
        self.assertTrue(torch.isfinite(model(**batch)["loss"]))

    def test_note_padding_does_not_change_predictions(self):
        # p0 has two notes, p1 three; neither gives text_tt or text_mask, so
        # p0's notes are zero-padded to three when batched with p1.
        samples = [
            {
                "patient_id": f"p{idx}",
                "ts": [[0.5, 1.0], [0.2, 0.3], [0.8, 1.2]],
                "ts_tt": [0.1, 0.5, 1.0],
                "text": [[0.3 * (n + 1) + 0.1 * idx] * 8 for n in range(num_notes)],
                "label": idx,
            }
            for idx, num_notes in enumerate((2, 3))
        ]
        dataset = create_sample_dataset(
            samples=samples,
            input_schema={"ts": "tensor", "ts_tt": "tensor", "text": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="note_padding_test",
        )
        alone = next(iter(get_dataloader(dataset, batch_size=1, shuffle=False)))
        paired = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        self.assertEqual(paired["text"].shape[1], 3)
        for use_irregular_text in (True, False):
            for cross_method in ("self_cross", "mult", "mag_gate", "outer", "concat"):
                torch.manual_seed(0)
                model = MultimodalMIMIC(
                    dataset=dataset,
                    use_irregular_text=use_irregular_text,
                    cross_method=cross_method,
                    embed_dim=16,
                    embed_time=16,
                    num_time_heads=4,
                    num_heads=4,
                    num_layers=1,
                    cross_layers=1,
                    tt_max=6,
                ).eval()
                with torch.no_grad():
                    y_alone = model(**alone)["y_prob"][0]
                    y_paired = model(**paired)["y_prob"][0]
                self.assertTrue(
                    torch.allclose(y_alone, y_paired, atol=1e-5),
                    (use_irregular_text, cross_method, y_alone, y_paired),
                )

    def test_missing_ts_key_raises(self):
        dataset = self._build_dataset()
        with self.assertRaises(ValueError):
            MultimodalMIMIC(dataset=dataset, ts_key="missing_key")


if __name__ == "__main__":
    unittest.main()
