# Contributor: Ibrahim Rabiu (GitHub: @alhibb, alhibb01@gmail.com)
# Paper: Peng, Xueping, et al. "BiteNet: Bidirectional Temporal Encoder Network
# to Predict Medical Outcomes."
# IEEE International Conference on Data Mining (ICDM 2020): 412-421.

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BiteNet
from tests.core.bitenet_fixtures import (
    code_attention_example,
    combined_code_example,
    embedding_reference,
    encoder_reference,
    interval_dataset,
    pooling_reference,
    set_pooling_weights,
)
from pyhealth.models.bitenet import (
    AttentionPooling,
    BiteNetEncoder,
    BiteNetTemporalEncoding,
)


class TestBiteNet(unittest.TestCase):
    """Unit test suite for BiteNet architecture and components."""

    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": ["c1", "c2", "c3"],
                "procedures": ["p1", "p2"],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": ["c2", "c4"],
                "procedures": ["p2", "p3"],
                "label": 0,
            },
            {
                "patient_id": "p2",
                "visit_id": "v2",
                "conditions": ["c1", "c3", "c4"],
                "procedures": ["p1", "p3"],
                "label": 1,
            },
            {
                "patient_id": "p3",
                "visit_id": "v3",
                "conditions": ["c2"],
                "procedures": ["p2"],
                "label": 0,
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"conditions": "sequence", "procedures": "sequence"},
            output_schema={"label": "binary"},
            dataset_name="test_bitenet_ds",
        )
        self.model = BiteNet(
            dataset=self.dataset,
            embedding_dim=32,
            heads=2,
            num_layers=1,
            pooling="attention",
            interval_key=None,
            pos_encoding="sinusoidal",
        )

    def test_init(self):
        """Verifies initial configuration and module instantiation."""
        self.assertEqual(self.model.embedding_dim, 32)
        self.assertEqual(self.model.heads, 2)
        self.assertEqual(self.model.num_layers, 1)
        self.assertEqual(len(self.model.code_feature_keys), 2)
        self.assertEqual(self.model.pooling, "attention")

    def test_invalid_pooling_raises(self):
        """Ensures invalid pooling modes raise ValueError."""
        with self.assertRaises(ValueError):
            BiteNet(dataset=self.dataset, pooling="unsupported_pool")

    def test_embedding_dim_heads_divisibility_raises(self):
        """Ensures embedding_dim not divisible by heads raises ValueError."""
        with self.assertRaises(ValueError):
            BiteNet(dataset=self.dataset, embedding_dim=33, heads=2)

    def test_empty_code_features_raises(self):
        """Ensures initializing without code features raises ValueError."""
        dummy_ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "interval": [5], "label": 1},
                {"patient_id": "p1", "interval": [10], "label": 0},
            ],
            input_schema={"interval": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_empty_bitenet",
        )
        with self.assertRaises(ValueError):
            BiteNet(dataset=dummy_ds)

    def test_scalar_pooling_default(self):
        """Equations 6–10 share each token's weight across features."""
        model = BiteNet(self.dataset, embedding_dim=2, heads=1).eval()
        x = torch.tensor([[[1., 10.], [3., 30.]]])
        for name in ("intra_visit_pool", "forward_pool", "backward_pool"):
            with self.subTest(site=name), torch.no_grad():
                pool = getattr(model, name)
                self.assertEqual(pool.net[-1].out_features, 1)
                pool.net[-1].weight.zero_()
                torch.testing.assert_close(pool(x), torch.tensor([[2., 20.]]))

    def test_feature_wise_pooling_reference(self):
        """Each column selects a different code, at all three pooling sites."""
        model = BiteNet(
            dataset=self.dataset, embedding_dim=2, heads=1,
            feature_wise_pooling=True,
        ).double().eval()
        codes, weights, expected = pooling_reference()
        x = torch.from_numpy(codes).unsqueeze(0)
        target = torch.from_numpy(expected).unsqueeze(0)
        torch.testing.assert_close(target, x.new_tensor([[1.5, 25.0]]))
        for name in ("intra_visit_pool", "forward_pool", "backward_pool"):
            with self.subTest(site=name):
                pool = getattr(model, name)
                set_pooling_weights(pool)
                torch.testing.assert_close(
                    pool.net(x).softmax(dim=1)[0], torch.from_numpy(weights)
                )
                torch.testing.assert_close(pool(x), target)
                torch.testing.assert_close(pool(x.flip(1)), target)
        # Within visits, pool codes independently and retain the visit axis.
        visits = torch.stack((x, x.flip(1)), dim=1)
        torch.testing.assert_close(
            model._pool_embedding(visits), target.unsqueeze(1).expand(-1, 2, -1)
        )

    def test_feature_wise_pooling_padding_and_gradients(self):
        """Padded codes contribute neither values nor gradients."""
        pool = AttentionPooling(2, dropout=0, feature_wise=True)
        set_pooling_weights(pool)
        x = torch.tensor(
            [[[1., 10.], [3., 30.], [99., 99.]],
             [[4., 40.], [5., 50.], [6., 60.]]], requires_grad=True
        )
        mask = torch.tensor([[True, True, False], [False, False, False]])
        out = pool(x, mask)
        torch.testing.assert_close(out, x.new_tensor([[1.5, 25.], [0., 0.]]))
        out.sum().backward()
        for tensor in (x, *pool.parameters()):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertTrue(x.grad[mask].abs().sum() > 0)
        self.assertTrue((x.grad[~mask] == 0).all())

    def test_attention_pooling_standalone(self):
        """Verifies AttentionPooling forward pass and output shapes."""
        pool = AttentionPooling(embedding_dim=32)
        x = torch.randn(2, 6, 32)
        mask = torch.tensor(
            [[True, True, True, True, False, False], [True, True, False, False, False, False]],
            dtype=torch.bool,
        )
        out = pool(x, mask=mask)
        self.assertEqual(out.shape, (2, 32))
        self.assertFalse(torch.isnan(out).any())

        # Test full-padding degenerate sequence
        full_pad_mask = torch.zeros(2, 6, dtype=torch.bool)
        pad_out = pool(x, mask=full_pad_mask)
        self.assertEqual(pad_out.shape, (2, 32))
        self.assertFalse(torch.isnan(pad_out).any())

    def test_attention_pooling_pad_invariance(self):
        """Ensures masked padding tokens do not alter pooled representations."""
        pool = AttentionPooling(embedding_dim=16)
        pool.eval()
        mask = torch.tensor(
            [[True, True, False, False], [True, True, False, False]], dtype=torch.bool
        )
        x = torch.zeros(2, 4, 16)
        x[:, 0:2, :] = 1.5
        x[1, 2:, :] = 99.0  # arbitrary pad values in sequence 1

        with torch.no_grad():
            pooled = pool(x, mask=mask)
        self.assertTrue(torch.allclose(pooled[0], pooled[1], atol=1e-5))

    def test_temporal_encoding_standalone(self):
        """Verifies sinusoidal, embedding, and none temporal encoding modes."""
        enc_sin = BiteNetTemporalEncoding(embedding_dim=32, pos_encoding="sinusoidal")
        intervals = torch.tensor([[0, 10, 20], [0, 5, 15]])
        out_sin = enc_sin(seq_len=3, interval_ids=intervals)
        self.assertEqual(out_sin.shape, (2, 3, 32))

        enc_emb = BiteNetTemporalEncoding(
            embedding_dim=32, pos_encoding="embedding", max_interval=100
        )
        out_emb = enc_emb(seq_len=3, interval_ids=intervals)
        self.assertEqual(out_emb.shape, (2, 3, 32))

        enc_none = BiteNetTemporalEncoding(embedding_dim=32, pos_encoding="none")
        out_none = enc_none(seq_len=3, batch_size=2)
        self.assertEqual(out_none.shape, (2, 3, 32))
        self.assertTrue(torch.all(out_none == 0.0))

        with self.assertRaises(ValueError):
            BiteNetTemporalEncoding(embedding_dim=32, pos_encoding="invalid_mode")

    def test_temporal_encoding_alignment(self):
        """Tests forward-fill padding for shorter intervals and truncation for longer."""
        enc = BiteNetTemporalEncoding(embedding_dim=16, pos_encoding="sinusoidal")
        # Shorter than seq_len 4
        shorter_ids = torch.tensor([[5, 12]])
        aligned_short = enc.align_temporal_ids(shorter_ids, target_len=4)
        expected_short = torch.tensor([[5, 12, 12, 12]])
        self.assertTrue(torch.equal(aligned_short, expected_short))

        # Longer than seq_len 3
        longer_ids = torch.tensor([[1, 2, 3, 4, 5]])
        aligned_long = enc.align_temporal_ids(longer_ids, target_len=3)
        expected_long = torch.tensor([[1, 2, 3]])
        self.assertTrue(torch.equal(aligned_long, expected_long))

        # 1D tensor expanded
        one_d = torch.tensor([10, 20])
        aligned_1d = enc.align_temporal_ids(one_d, target_len=3)
        self.assertEqual(aligned_1d.shape, (2, 3))

    def test_directional_encoder_standalone(self):
        """Verifies forward and backward directional self-attention stacks."""
        fw_encoder = BiteNetEncoder(
            d_model=32, heads=2, num_layers=1, direction="forward"
        )
        bw_encoder = BiteNetEncoder(
            d_model=32, heads=2, num_layers=1, direction="backward"
        )
        x = torch.randn(2, 5, 32)
        mask = torch.tensor(
            [[True, True, True, False, False], [True, True, True, True, True]],
            dtype=torch.bool,
        )
        out_fw = fw_encoder(x, mask=mask)
        out_bw = bw_encoder(x, mask=mask)
        self.assertEqual(out_fw.shape, (2, 5, 32))
        self.assertEqual(out_bw.shape, (2, 5, 32))
        self.assertFalse(torch.isnan(out_fw).any())
        self.assertFalse(torch.isnan(out_bw).any())

        with self.assertRaises(ValueError):
            BiteNetEncoder(d_model=32, direction="invalid_dir")

    def test_code_attention_before_pooling(self):
        """Only the two valid peers exchange values, including projection bias."""
        model = BiteNet(
            interval_dataset(), embedding_dim=4, heads=2,
            interval_key="day_ids", code_attention=True,
        ).eval()
        contribution, pooled = code_attention_example(model)
        expected = torch.zeros(3, 3, 4)
        expected[0, 0] = torch.tensor([1., 2., 1., 1.])
        expected[0, 1] = torch.tensor([2., 1., 1., 1.])
        torch.testing.assert_close(contribution, expected)
        torch.testing.assert_close(pooled[0, 2], torch.zeros(4))

    def test_code_attention_forward_paths(self):
        """Both entry points use the encoder independently within each visit."""
        dataset = interval_dataset(key="interval")
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        # Fix the initialization so the fusion ReLU has an active path from
        # the two-code visit. Otherwise a zero loss gradient can be valid.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            model = BiteNet(dataset, embedding_dim=8, code_attention=True).eval()
        out = model(**batch)
        embedded = model.embedding_model({"conditions": batch["conditions"]})
        direct = model.forward_from_embedding(**embedded, interval=batch["interval"])
        torch.testing.assert_close(out["logit"], direct["logit"])
        x = embedded["conditions"]
        pooled = model._pool_embedding(x)
        torch.testing.assert_close(model._pool_embedding(x.flip(2)), pooled)
        torch.testing.assert_close(model._pool_embedding(x[:, :1]), pooled[:, :1])
        out["loss"].backward()
        grad = model.code_encoder.layers[0].self_attn.out_proj.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

    def test_combined_code_attention(self):
        """The same raw code in two modalities must receive distinct IDs."""
        for reference in (False, True):
            with self.subTest(reference_encoder=reference):
                ids, contribution = combined_code_example(reference)
                dx, tx = ids[0, 0].tolist()
                self.assertNotEqual(dx, tx)
                self.assertGreater(min(dx, tx), 1)  # Neither padding nor unknown.
                expected_ids = [[[dx, tx], [dx, 0]], [[dx, 0], [0, 0]]]
                self.assertEqual(ids.tolist(), expected_ids)
                expected = torch.zeros(2, 2, 2, 4)
                expected[0, 0, 0] = torch.tensor([4., 3., 2., 1.])
                expected[0, 0, 1] = torch.tensor([1., 2., 3., 4.])
                torch.testing.assert_close(contribution, expected)

    def test_reference_encoder_values(self):
        """Compare a complete post-norm block with the pinned TensorFlow run."""
        encoder, x, expected, gradient = encoder_reference()
        y = encoder(x.requires_grad_())
        y[..., 0].sum().backward()
        torch.testing.assert_close(y, expected, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(x.grad, gradient, atol=1e-6, rtol=1e-6)

    def test_reference_encoder_stacks(self):
        """All stacks retain explicit padding and residual-only empty rows."""
        dataset = interval_dataset(key="interval")
        model = BiteNet(
            dataset, embedding_dim=8, heads=2, code_attention=True,
            reference_encoder=True, num_layers=2,
        ).eval()
        mask = torch.tensor([[True, True, True], [True, False, False], [False] * 3])
        for stack in (model.code_encoder, model.forward_encoder, model.backward_encoder):
            x = torch.randn(3, 3, 8, requires_grad=True)
            y = stack(x, mask)
            torch.testing.assert_close(y[~mask], torch.zeros_like(y[~mask]))
            torch.testing.assert_close(y[:1], stack(x[:1]))
            if stack.direction == "code":
                torch.testing.assert_close(y[:1].flip(1), stack(x[:1].flip(1)))
            else:
                changed = x[:1].detach().clone()
                changed[:, 2 if stack.direction == "forward" else 0, 0] += 10
                torch.testing.assert_close(y[:1, 1], stack(changed)[:, 1])
            singleton = x[1, 0]
            for layer in stack.layers:
                self.assertEqual(layer.qkv.weight.shape, (24, 8))
                self.assertEqual(layer.linear1.out_features, 8)
                singleton = layer.norm1(singleton)
                ff = layer.linear2(layer.linear1(singleton).relu())
                singleton = layer.norm2(singleton + ff)
            torch.testing.assert_close(y[1, 0], singleton)
            y[..., 0].sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue((x.grad[~mask] == 0).all())

    def test_strict_visit_attention(self):
        """Measure attention before normalization, separately from the residual."""
        x = torch.eye(4)[:3].unsqueeze(0)
        # Zero queries and keys give equal weights to exactly the permitted keys.
        expected = {
            "forward": [[0, 0, 0], [1, 0, 0], [0.5, 0.5, 0]],
            "backward": [[0, 0.5, 0.5], [0, 0, 1], [0, 0, 0]],
        }
        for direction, weights in expected.items():
            with self.subTest(direction=direction), torch.no_grad():
                encoder = BiteNetEncoder(4, heads=2, direction=direction).eval()
                layer = encoder.layers[0]
                attn = layer.self_attn
                attn.in_proj_weight.zero_()
                attn.in_proj_weight[8:].copy_(torch.eye(4))
                attn.out_proj.weight.copy_(torch.eye(4))
                attn.out_proj.bias.fill_(1)
                inputs = []
                hook = layer.norm1.register_forward_pre_hook(
                    lambda module, args: inputs.append(args[0])
                )
                try:
                    encoder(x)
                    encoder(x, mask=torch.tensor([[True, False, True]]))
                    encoder(x[:, :1])
                finally:
                    hook.remove()
                w = x.new_tensor(weights)
                # The projection bias must also disappear for an empty row.
                torch.testing.assert_close(inputs[0] - x, w @ x + w.sum(-1, keepdim=True))
                query, key = (2, 0) if direction == "forward" else (0, 2)
                torch.testing.assert_close(inputs[1][:, query], x[:, query] + x[:, key] + 1)
                torch.testing.assert_close(inputs[1][:, key], x[:, key])
                torch.testing.assert_close(inputs[2], x[:, :1])

    def test_directional_boundary_gradients(self):
        """Singleton, padded and empty histories must have finite gradients."""
        mask = torch.tensor([[True, True, False], [False, True, False], [False] * 3])
        for direction in ("forward", "backward", "code"):
            with self.subTest(direction=direction):
                encoder = BiteNetEncoder(4, heads=2, direction=direction, num_layers=2)
                x = torch.randn(3, 3, 4, requires_grad=True)
                out = encoder(x, mask)
                self.assertTrue(torch.isfinite(out).all())
                self.assertTrue((out[~mask] == 0).all())
                out[..., 0].sum().backward()
                for tensor in (x, *encoder.parameters()):
                    self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertTrue((x.grad[~mask] == 0).all())

    def test_multilayer_backward_encoder_padded_input(self):
        """Verifies backward encoder with num_layers>=2 handles padded rows without NaN."""
        for layers in (2, 3):
            bw_enc = BiteNetEncoder(
                d_model=16, heads=2, num_layers=layers, direction="backward"
            )
            x = torch.randn(2, 5, 16)
            mask = torch.tensor(
                [[True, True, True, False, False], [True, True, False, False, False]],
                dtype=torch.bool,
            )
            out = bw_enc(x, mask=mask)
            self.assertFalse(
                torch.isnan(out).any(), f"NaN detected with num_layers={layers}"
            )
            self.assertFalse(torch.isnan(out[mask]).any())
            self.assertTrue(torch.all(out[~mask] == 0.0))

    def test_directional_causality_masking(self):
        """Tests that forward encoder is strictly causal and backward is anti-causal."""
        torch.manual_seed(42)
        d_model = 16
        fw_enc = BiteNetEncoder(
            d_model=d_model, heads=2, num_layers=2, direction="forward", dropout=0.0
        )
        bw_enc = BiteNetEncoder(
            d_model=d_model, heads=2, num_layers=2, direction="backward", dropout=0.0
        )
        fw_enc.eval()
        bw_enc.eval()

        x1 = torch.randn(1, 6, d_model)

        with torch.no_grad():
            # Forward causal test: altering future tokens (indices 3..5)
            # must not affect earlier token representations (indices 0..2)
            x_future_changed = x1.clone()
            x_future_changed[:, 3:, :] += 10.0

            out_fw_base = fw_enc(x1)
            out_fw_mod = fw_enc(x_future_changed)

            self.assertTrue(
                torch.allclose(
                    out_fw_base[:, :3, :], out_fw_mod[:, :3, :], atol=1e-5
                ),
                "Forward encoder earlier steps leaked future token context.",
            )
            self.assertFalse(
                torch.allclose(out_fw_base[:, 3:, :], out_fw_mod[:, 3:, :]),
                "Forward encoder future steps should reflect changes.",
            )

            # Backward anti-causal test: altering past tokens (indices 0..2)
            # must not affect later token representations (indices 3..5)
            x_past_changed = x1.clone()
            x_past_changed[:, :3, :] += 10.0

            out_bw_base = bw_enc(x1)
            out_bw_mod = bw_enc(x_past_changed)

            self.assertTrue(
                torch.allclose(
                    out_bw_base[:, 3:, :], out_bw_mod[:, 3:, :], atol=1e-5
                ),
                "Backward encoder later steps leaked past token context.",
            )
            self.assertFalse(
                torch.allclose(out_bw_base[:, :3, :], out_bw_mod[:, :3, :]),
                "Backward encoder past steps should reflect changes.",
            )

    def test_binary_classification_forward(self):
        """Tests complete forward pass on binary dataset."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch)

        self.assertIn("logit", out)
        self.assertIn("y_prob", out)
        self.assertIn("loss", out)
        self.assertIn("y_true", out)

        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertTrue(torch.all(out["y_prob"] >= 0.0))
        self.assertTrue(torch.all(out["y_prob"] <= 1.0))
        self.assertGreater(out["loss"].item(), 0.0)

    def test_multiclass_classification_forward(self):
        """Tests forward pass on multiclass dataset."""
        mc_samples = [
            {"patient_id": "p0", "conditions": ["c1", "c2"], "label": 0},
            {"patient_id": "p1", "conditions": ["c2", "c3"], "label": 1},
            {"patient_id": "p2", "conditions": ["c1", "c3"], "label": 2},
        ]
        mc_dataset = create_sample_dataset(
            samples=mc_samples,
            input_schema={"conditions": "sequence"},
            output_schema={"label": "multiclass"},
            dataset_name="test_mc_bitenet",
        )
        mc_model = BiteNet(
            interval_key=None,
            dataset=mc_dataset,
            embedding_dim=32,
            heads=2,
            num_layers=1,
        )
        loader = get_dataloader(mc_dataset, batch_size=3, shuffle=False)
        batch = next(iter(loader))
        out = mc_model(**batch)

        self.assertEqual(out["logit"].shape, (3, 3))
        self.assertEqual(out["y_prob"].shape, (3, 3))
        sums = out["y_prob"].sum(dim=-1)
        self.assertTrue(torch.allclose(sums, torch.ones_like(sums), atol=1e-5))

    def test_multilabel_classification_forward(self):
        """Tests forward pass on multilabel dataset."""
        ml_samples = [
            {"patient_id": "p0", "conditions": ["c1"], "label": [0, 1]},
            {"patient_id": "p1", "conditions": ["c2"], "label": [1]},
        ]
        ml_dataset = create_sample_dataset(
            samples=ml_samples,
            input_schema={"conditions": "sequence"},
            output_schema={"label": "multilabel"},
            dataset_name="test_ml_bitenet",
        )
        ml_model = BiteNet(
            interval_key=None,
            dataset=ml_dataset,
            embedding_dim=32,
            heads=2,
            num_layers=1,
        )
        loader = get_dataloader(ml_dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = ml_model(**batch)

        self.assertEqual(out["y_prob"].shape[0], 2)
        self.assertTrue(torch.all(out["y_prob"] >= 0.0))
        self.assertTrue(torch.all(out["y_prob"] <= 1.0))

    def test_reference_embedding_initialization(self):
        """D=16 gives a reference standard deviation of 1/4 for both tables."""
        model = BiteNet(
            interval_dataset(key="interval"), embedding_dim=16, reference_embeddings=True
        )
        codes = model.embedding_model.embedding_layers["conditions"]
        for layer in (codes, model.temporal_encoding.interval_embeddings):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(42)
                layer.reset_parameters()
                torch.random.default_generator.manual_seed(42)
                expected = torch.empty_like(layer.weight).normal_(0, 0.25)
            torch.testing.assert_close(layer.weight, expected)

    def test_reference_embeddings(self):
        """Check code and interval values and gradients against fixed TF results."""
        ids, weights, expected, gradient = embedding_reference()
        model = BiteNet(
            interval_dataset(key="interval"), embedding_dim=4, reference_embeddings=True
        ).eval()
        codes = model.embedding_model.embedding_layers["conditions"]
        temporal = model.temporal_encoding
        with torch.no_grad():
            codes.weight[:3].copy_(weights)
            temporal.interval_embeddings.weight[:3].copy_(weights)
        embedded = model.embedding_model({"conditions": ids.unsqueeze(1)})
        days = temporal(seq_len=3, interval_ids=ids)
        torch.testing.assert_close(embedded["conditions"], expected.unsqueeze(1))
        torch.testing.assert_close(days, expected)
        (embedded["conditions"].sum() + days.sum()).backward()
        for layer in (codes, temporal.interval_embeddings):
            torch.testing.assert_close(layer.weight.grad[:3], gradient)

    def test_reference_position_fallback(self):
        """Only the opt-in learned positions reserve index zero for padding."""
        dataset = interval_dataset(key="interval")
        for enabled in (False, True):
            temporal = BiteNet(
                dataset, embedding_dim=4, interval_key=None, max_interval=3,
                reference_embeddings=enabled,
            ).temporal_encoding.eval()
            positions = torch.tensor([[1, 2] if enabled else [0, 1]])
            torch.testing.assert_close(
                temporal(seq_len=2, batch_size=1),
                temporal(seq_len=2, interval_ids=positions),
            )
            if enabled:
                with self.assertRaisesRegex(ValueError, "max_interval"):
                    temporal(seq_len=3, batch_size=1)

    def test_embedding_compatibility(self):
        """Default lookup is unscaled. Precomputed embeddings are never scaled twice."""
        dataset = interval_dataset()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        model = BiteNet(dataset, embedding_dim=4, interval_key="day_ids").eval()
        codes = model.embedding_model.embedding_layers["conditions"]
        torch.testing.assert_close(
            codes(batch["conditions"]), codes.weight[batch["conditions"]]
        )
        temporal = model.temporal_encoding
        days = batch["day_ids"]
        torch.testing.assert_close(
            temporal(seq_len=3, interval_ids=days),
            temporal.interval_embeddings.weight[days.long()],
        )
        scaled = BiteNet(
            dataset, embedding_dim=4, interval_key="day_ids", reference_embeddings=True
        ).eval()
        scaled.load_state_dict(model.state_dict())
        embedded = scaled.embedding_model({"conditions": batch["conditions"]})
        torch.testing.assert_close(embedded["conditions"], 2 * codes(batch["conditions"]))
        direct = scaled.forward_from_embedding(**embedded, day_ids=batch["day_ids"])
        torch.testing.assert_close(scaled(**batch)["logit"], direct["logit"])

    def test_default_interval_lookup(self):
        """Default execution requires aligned IDs and trains the selected rows."""
        dataset = interval_dataset(key="interval")
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        model = BiteNet(dataset, embedding_dim=8).eval()
        table = model.temporal_encoding.interval_embeddings
        ids = batch.pop("interval")
        with self.assertRaisesRegex(ValueError, "interval"):
            model(**batch, time=ids)
        with self.assertRaisesRegex(ValueError, "shape"):
            model(**batch, interval=ids[:, :2])
        # Differentiate the visit inputs directly so classifier initialization
        # cannot suppress gradients through the output activation.
        visits = []
        hook = model.forward_encoder.register_forward_pre_hook(
            lambda module, args: visits.append(args[0])
        )
        try:
            model(**batch, interval=ids)
        finally:
            hook.remove()
        visits[0][ids != 0].sum().backward()
        expected = torch.zeros_like(table.weight)
        expected[1] = 2
        expected[8] = expected[41] = 1
        torch.testing.assert_close(table.weight.grad, expected)

    def test_custom_interval_lookup(self):
        """Trace IDs from task samples to the actual embedding table on both paths."""
        dataset = interval_dataset()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        model = BiteNet(
            dataset, embedding_dim=8, interval_key="day_ids", pos_encoding="embedding"
        ).eval()
        self.assertEqual(model.code_feature_keys, ["conditions"])
        self.assertNotIn("day_ids", model.embedding_model.embedding_layers)
        expected = torch.tensor([[1, 8, 41], [1, 0, 0]])
        seen = []
        table = model.temporal_encoding.interval_embeddings
        hook = table.register_forward_pre_hook(
            lambda module, args: seen.append(args[0].clone())
        )
        try:
            # The explicitly named field takes priority over legacy aliases.
            output = model(**batch, interval=torch.zeros_like(expected))
            embedded = model.embedding_model({"conditions": batch["conditions"]})
            direct = model.forward_from_embedding(
                **embedded, day_ids=(batch["day_ids"], expected != 0)
            )
        finally:
            hook.remove()
        self.assertEqual(len(seen), 2)
        for ids in seen:
            torch.testing.assert_close(ids, expected)
        torch.testing.assert_close(output["logit"], direct["logit"])

    def test_custom_sinusoidal_intervals(self):
        """The first sine coordinate uses the supplied day ID even above 365."""
        dataset = interval_dataset()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        batch["day_ids"][0, 2] = 1000
        model = BiteNet(
            dataset, embedding_dim=8, interval_key="day_ids", pos_encoding="sinusoidal"
        ).eval()
        encoded = []
        hook = model.temporal_encoding.register_forward_hook(
            lambda module, args, output: encoded.append(output)
        )
        try:
            model(**batch)
        finally:
            hook.remove()
        torch.testing.assert_close(encoded[0][..., 0], batch["day_ids"].sin())

    def test_custom_interval_errors(self):
        """A configured field must not silently fall back, truncate or clip."""
        dataset = interval_dataset()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        model = BiteNet(
            dataset, interval_key="day_ids", pos_encoding="embedding", max_interval=41
        )
        with self.assertRaisesRegex(ValueError, "max_interval"):
            model(**batch)
        ids = batch.pop("day_ids")
        with self.assertRaisesRegex(TypeError, "day_ids"):
            model(**batch, day_ids=ids.tolist())
        with self.assertRaisesRegex(ValueError, "day_ids"):
            model(**batch, time=ids)
        with self.assertRaisesRegex(ValueError, "day_ids"):
            model.forward_from_embedding(**batch)
        with self.assertRaisesRegex(ValueError, "shape"):
            model(**batch, day_ids=ids[:, :2])
        with self.assertRaisesRegex(ValueError, "integer"):
            model(**batch, day_ids=ids + 0.5)
        with self.assertRaisesRegex(ValueError, "vocabulary"):
            BiteNet(self.dataset, interval_key="procedures")

    def test_legacy_interval_precedence(self):
        """Legacy lookup prefers interval, then time, then sequence positions."""
        model = BiteNet(self.dataset, embedding_dim=8, interval_key=None).eval()
        batch = next(iter(get_dataloader(self.dataset, batch_size=2, shuffle=False)))
        ids = torch.tensor([[1, 8, 41], [1, 5, 0]])
        expected = model(**batch, interval=ids)["logit"]
        for inputs in ({"time": (ids,)}, {"interval": ids, "time": ids + 1}):
            torch.testing.assert_close(model(**batch, **inputs)["logit"], expected)
        self.assertEqual(model(**batch)["logit"].shape, expected.shape)

    def test_with_explicit_intervals_and_time(self):
        """Tests BiteNet with explicit interval and time kwargs."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        # Pass interval
        batch["interval"] = torch.tensor([[0, 14, 28], [0, 7, 21]])
        out = self.model(**batch)
        self.assertEqual(out["logit"].shape, (2, 1))

        # Pass time
        del batch["interval"]
        batch["time"] = torch.tensor([[100, 114, 128], [200, 207, 221]])
        out_time = self.model(**batch)
        self.assertEqual(out_time["logit"].shape, (2, 1))

    def test_protect_auxiliary_keys_in_schema(self):
        """Ensures interval and time in input_schema are isolated from code embeddings."""
        ds = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "conditions": ["c1", "c2"], "interval": [0, 10], "label": 1},
                {"patient_id": "p1", "conditions": ["c2", "c3"], "interval": [0, 15], "label": 0},
            ],
            input_schema={"conditions": "sequence", "interval": "sequence"},
            output_schema={"label": "binary"},
            dataset_name="test_aux_bitenet",
        )
        model = BiteNet(dataset=ds, embedding_dim=32, heads=1, interval_key=None)
        self.assertEqual(model.code_feature_keys, ["conditions"])
        self.assertEqual(model.fc.in_features, 32)

        loader = get_dataloader(ds, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = model(**batch)
        self.assertEqual(out["logit"].shape, (2, 1))

    def test_tuple_valued_features(self):
        """Tests that features returned as tuples (value, mask) forward correctly."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        cond_val = batch["conditions"]
        cond_mask = torch.ones_like(cond_val, dtype=torch.bool)
        batch["conditions"] = (cond_val, cond_mask)

        out = self.model(**batch)
        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertIn("loss", out)

    def test_pooling_modes(self):
        """Verifies attention, mean, and cls pooling strategies."""
        for mode in ("attention", "mean", "cls"):
            m = BiteNet(
                interval_key=None,
                dataset=self.dataset,
                embedding_dim=32,
                heads=2,
                num_layers=1,
                pooling=mode,
            )
            loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
            batch = next(iter(loader))
            out = m(**batch)
            self.assertEqual(out["logit"].shape, (2, 1))

    def test_hierarchical_visit_inputs(self):
        """Tests 4D visit tensor pooling through intra_visit_pool."""
        # [batch=2, visits=3, codes=4, dim=32]
        x_4d = torch.randn(2, 3, 4, 32)
        pooled = self.model._pool_embedding(x_4d)
        self.assertEqual(pooled.shape, (2, 3, 32))

    def test_hierarchical_visit_inputs_with_code_mask(self):
        """Ensures pad codes inside visits do not affect pooled visit representations."""
        self.model.eval()
        # [batch=1, visits=2, codes=3, dim=32]
        x1 = torch.randn(1, 2, 3, 32)
        # Second visit has only 1 valid code, codes 1 and 2 are padding
        mask = torch.tensor(
            [[[True, True, True], [True, False, False]]], dtype=torch.bool
        )
        x2 = x1.clone()
        x2[0, 1, 1:, :] += 100.0  # modify pad codes in visit 1

        with torch.no_grad():
            pooled1 = self.model._pool_embedding(x1, mask=mask)
            pooled2 = self.model._pool_embedding(x2, mask=mask)

        self.assertTrue(torch.allclose(pooled1, pooled2, atol=1e-5))

    def test_cls_pooling_with_padded_sequence(self):
        """Verifies cls pooling correctly selects last valid visit for fw and index 0 for bw."""
        cls_model = BiteNet(
            interval_key=None,
            dataset=self.dataset,
            embedding_dim=32,
            heads=2,
            num_layers=1,
            pooling="cls",
        )
        cls_model.eval()
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = cls_model(**batch)
        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertFalse(torch.isnan(out["logit"]).any())

    def test_odd_embedding_dim(self):
        """Verifies odd embedding_dim support in embedding layer and model."""
        odd_enc = BiteNetTemporalEncoding(embedding_dim=63, pos_encoding="sinusoidal")
        out = odd_enc(seq_len=4, batch_size=2)
        self.assertEqual(out.shape, (2, 4, 63))

        odd_model = BiteNet(
            interval_key=None,
            dataset=self.dataset,
            embedding_dim=63,
            heads=1,
            num_layers=1,
        )
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        model_out = odd_model(**batch)
        self.assertEqual(model_out["logit"].shape, (2, 1))

    def test_forward_from_embedding_direct(self):
        """Tests direct call to forward_from_embedding with pre-embedded features."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        embedded = self.model.embedding_model(
            {"conditions": batch["conditions"], "procedures": batch["procedures"]}
        )
        direct_kwargs = {
            "conditions": (embedded["conditions"],),
            "procedures": (embedded["procedures"],),
            "label": batch["label"],
            "interval": torch.tensor([[0, 10, 20], [0, 5, 15]]),
        }
        out = self.model.forward_from_embedding(**direct_kwargs)
        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertIn("loss", out)

    def test_embed_flag_and_backward(self):
        """Verifies patient embedding output and gradient flow."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)

        self.assertIn("embed", out)
        self.assertEqual(
            out["embed"].shape, (2, 32 * len(self.model.code_feature_keys))
        )

        loss = out["loss"]
        loss.backward()

        self.assertIsNotNone(self.model.fc.weight.grad)
        self.assertIsNotNone(self.model.fusion[0].weight.grad)
        for name, param in self.model.named_parameters():
            if param.requires_grad and param.grad is not None:
                self.assertTrue(
                    torch.isfinite(param.grad).all(),
                    f"Parameter {name} has non-finite gradients on padded batch",
                )

    def test_sinusoidal_intervals_not_clamped_beyond_max_interval(self):
        """Ensures large day intervals in sinusoidal mode are not clamped to max_interval."""
        enc = BiteNetTemporalEncoding(
            embedding_dim=16, pos_encoding="sinusoidal", max_interval=365
        )
        large_intervals = torch.tensor([[500, 1000]])
        aligned = enc.align_temporal_ids(large_intervals, target_len=2, max_val=None)
        self.assertEqual(aligned[0, 0].item(), 500)
        self.assertEqual(aligned[0, 1].item(), 1000)


if __name__ == "__main__":
    unittest.main()
