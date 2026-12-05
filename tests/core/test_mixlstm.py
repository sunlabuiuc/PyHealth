"""Tests for MixLSTM, MixLSTMLayer, MixedLinear, mixing_smoothness and the
paper's baselines HyperLSTM, HyperLSTMLayer and HourlyMLP.

All inputs are tiny synthetic tensors (batch <= 6, 6 time steps, hidden size
8), so the whole file runs in about a second.
"""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    HourlyMLP,
    HyperLSTM,
    HyperLSTMLayer,
    MixedLinear,
    MixLSTM,
    MixLSTMLayer,
    mixing_smoothness,
)

STEPS = 6


def _samples(n=6, steps=STEPS, seed=0, label=lambda i: i % 2):
    rng = np.random.default_rng(seed)
    return [
        {
            "patient_id": f"p{i}",
            "vitals": rng.normal(size=(steps, 3)).astype("float32"),
            "flags": (rng.random(size=(steps, 2)) > 0.5).astype("float32"),
            "label": label(i),
        }
        for i in range(n)
    ]


def _dataset(samples=None, output_schema=None):
    return create_sample_dataset(
        samples=samples or _samples(),
        input_schema={
            "vitals": ("tensor", {"normalization": "zscore"}),
            "flags": "tensor",
        },
        output_schema=output_schema or {"label": "binary"},
    )


class TestMixLSTMLayer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, STEPS, 5)

    def test_output_shapes_for_every_mode(self):
        for mixing in ("mix", "shift", "parametric", "state"):
            for cells in (1, 2, 3):
                with self.subTest(mixing=mixing, cells=cells):
                    layer = MixLSTMLayer(5, 8, cells, max_len=STEPS, mixing=mixing)
                    outputs, last, weights = layer(self.x)
                    self.assertEqual(outputs.shape, (4, STEPS, 8))
                    self.assertEqual(last.shape, (4, 8))
                    self.assertEqual(weights.shape, (4, STEPS, cells))
                    # Coefficients are on the simplex.
                    torch.testing.assert_close(
                        weights.sum(-1), torch.ones(4, STEPS), atol=1e-6, rtol=0
                    )
                    self.assertTrue((weights >= 0).all())
                    torch.testing.assert_close(last, outputs[:, -1])

    def test_single_cell_matches_torch_lstm(self):
        """K = 1 reduces mixLSTM and shiftLSTM to a standard LSTM."""
        reference = torch.nn.LSTM(5, 8, batch_first=True)
        for mixing in ("mix", "shift", "parametric", "state"):
            layer = MixLSTMLayer(5, 8, num_cells=1, max_len=STEPS, mixing=mixing)
            with torch.no_grad():
                layer.weight_ih[0].copy_(reference.weight_ih_l0)
                layer.weight_hh[0].copy_(reference.weight_hh_l0)
                layer.bias[0].copy_(reference.bias_ih_l0 + reference.bias_hh_l0)
            outputs, last, _ = layer(self.x)
            expected, (h_n, _) = reference(self.x)
            torch.testing.assert_close(outputs, expected, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(last, h_n[0], atol=1e-5, rtol=1e-5)

    def test_shift_schedule_uses_ceil_segments(self):
        layer = MixLSTMLayer(5, 8, num_cells=4, max_len=STEPS, mixing="shift")
        cells = layer.time_weights(STEPS).argmax(-1).tolist()
        # ceil(6 / 4) = 2 steps per cell: the last cell is never reached.
        self.assertEqual(cells, [0, 0, 1, 1, 2, 2])
        every_step = MixLSTMLayer(5, 8, num_cells=STEPS, max_len=STEPS, mixing="shift")
        cells = every_step.time_weights(STEPS).argmax(-1).tolist()
        self.assertEqual(cells, list(range(6)))

    def test_mix_with_one_hot_coefficients_equals_shift(self):
        """mixLSTM can express any shiftLSTM: a one-hot table gives the same layer."""
        shift = MixLSTMLayer(5, 8, num_cells=3, max_len=STEPS, mixing="shift")
        mix = MixLSTMLayer(5, 8, num_cells=3, max_len=STEPS, mixing="mix")
        table = torch.full((STEPS, 3), -1e4)
        table[torch.arange(STEPS), torch.tensor([0, 0, 1, 1, 2, 2])] = 0.0
        mix.load_state_dict({**shift.state_dict(), "mixing_logits": table})
        torch.testing.assert_close(mix(self.x)[0], shift(self.x)[0])

    def test_padded_steps_keep_the_state(self):
        layer = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS)
        mask = torch.ones(4, STEPS, dtype=torch.bool)
        mask[0, 4:] = False
        outputs, last, _ = layer(self.x, mask)
        short, short_last, _ = layer(self.x[:1, :4])
        torch.testing.assert_close(outputs[0, :4], short[0])
        torch.testing.assert_close(last[0], short_last[0])
        torch.testing.assert_close(outputs[0, 5], outputs[0, 3])

    def test_longer_sequences(self):
        """The table reuses its last row; parametric mixing is defined anywhere."""
        x = torch.randn(2, STEPS + 3, 5)
        mix = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS, mixing="mix")
        weights = mix(x)[2][0]
        torch.testing.assert_close(weights[STEPS:], weights[STEPS - 1].expand(3, 2))
        parametric = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS, mixing="parametric")
        self.assertEqual(parametric(x)[0].shape, (2, STEPS + 3, 8))

    def test_layer_norm_and_orthogonal_init(self):
        layer = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS, layer_norm=True,
                             init="orthogonal")
        block = layer.weight_hh[0, :8]
        torch.testing.assert_close(block @ block.T, torch.eye(8), atol=1e-5, rtol=0)
        outputs, _, _ = layer(self.x)
        self.assertTrue(torch.isfinite(outputs).all())

    def test_mixing_scale_keeps_the_initial_logits(self):
        """mixing_scale only changes the step size of the learned table."""
        torch.manual_seed(0)
        base = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS)
        torch.manual_seed(0)
        fast = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS, mixing_scale=10.0)
        torch.testing.assert_close(fast.time_weights(STEPS), base.time_weights(STEPS))
        self.assertLessEqual(fast.mixing_logits.max().item(), 0.1)
        with torch.no_grad():
            fast.mixing_logits.add_(0.1)  # one step of 0.1 moves the logits by 1
        delta = fast.time_weights(STEPS)[:, 0] - base.time_weights(STEPS)[:, 0]
        self.assertTrue(torch.allclose(delta, torch.zeros(STEPS), atol=1e-6))
        with torch.no_grad():
            fast.mixing_logits[:, 0].add_(0.1)
        self.assertTrue((fast.time_weights(STEPS)[:, 0]
                         > base.time_weights(STEPS)[:, 0]).all())
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8, mixing_scale=0.0)

    def test_state_mode_has_no_time_only_weights(self):
        layer = MixLSTMLayer(5, 8, num_cells=2, max_len=STEPS, mixing="state")
        with self.assertRaises(ValueError):
            layer.time_weights(STEPS)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8, mixing="hyper")
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8, num_cells=0)
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8, init="xavier")
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8, num_cells=7, max_len=6, mixing="shift")
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 8)(torch.randn(2, 3, 4))

    def test_parameter_count(self):
        """K cells, a T x K table and nothing else (no extra shared layers)."""
        hidden, inputs, cells = 8, 5, 2
        per_cell = 4 * hidden * (inputs + hidden + 1)
        mix = MixLSTMLayer(inputs, hidden, cells, max_len=STEPS)
        count = sum(p.numel() for p in mix.parameters())
        self.assertEqual(count, cells * per_cell + STEPS * cells)
        shift = MixLSTMLayer(inputs, hidden, cells, max_len=STEPS, mixing="shift")
        self.assertEqual(sum(p.numel() for p in shift.parameters()), cells * per_cell)


class TestMixedLinear(unittest.TestCase):
    def test_mixture_equals_mixed_weights(self):
        torch.manual_seed(0)
        layer = MixedLinear(4, 2, num_cells=3)
        x = torch.randn(5, 4)
        weights = torch.softmax(torch.randn(5, 3), dim=-1)
        out = layer(x, weights)
        mixed_w = torch.einsum("bk,koi->boi", weights, layer.weight)
        mixed_b = weights @ layer.bias
        expected = torch.einsum("boi,bi->bo", mixed_w, x) + mixed_b
        torch.testing.assert_close(out, expected)

    def test_single_cell_is_linear(self):
        layer = MixedLinear(4, 2)
        x = torch.randn(3, 4)
        expected = x @ layer.weight[0].T + layer.bias[0]
        torch.testing.assert_close(layer(x), expected)
        with self.assertRaises(ValueError):
            MixedLinear(4, 2, num_cells=2)(x)


class TestMixingSmoothness(unittest.TestCase):
    def test_values(self):
        self.assertEqual(float(mixing_smoothness(torch.full((2, 5, 3), 1 / 3))), 0.0)
        switch = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]])
        self.assertAlmostEqual(float(mixing_smoothness(switch)), 1.0)
        mask = torch.tensor([[True, False, False]])
        self.assertEqual(float(mixing_smoothness(switch, mask)), 0.0)


class TestMixLSTM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=6)))

    def setUp(self):
        torch.manual_seed(0)

    def test_instantiation_reads_the_dataset(self):
        model = MixLSTM(self.dataset, hidden_dim=8, num_cells=2)
        self.assertEqual(model.feature_widths, {"vitals": 3, "flags": 2})
        self.assertEqual(model.input_size, 5)
        self.assertEqual(model.max_len, STEPS)
        self.assertEqual(model.mode, "binary")
        self.assertEqual(model.mixlstm.mixing_logits.shape, (STEPS, 2))

    def test_forward_shapes_and_keys(self):
        for mixing in ("mix", "shift", "parametric", "state"):
            with self.subTest(mixing=mixing):
                model = MixLSTM(self.dataset, hidden_dim=8, num_cells=2, mixing=mixing)
                out = model(**self.batch)
                self.assertEqual(out["logit"].shape, (6, 1))
                self.assertEqual(out["y_prob"].shape, (6, 1))
                self.assertEqual(out["y_true"].shape, (6, 1))
                self.assertEqual(out["logit_steps"].shape, (6, STEPS, 1))
                self.assertEqual(out["mixing_weights"].shape, (6, STEPS, 2))
                self.assertEqual(out["loss"].dim(), 0)
                self.assertTrue(((out["y_prob"] > 0) & (out["y_prob"] < 1)).all())

    def test_stay_score_is_the_max_hourly_risk(self):
        model = MixLSTM(self.dataset, hidden_dim=8)
        out = model(**self.batch)
        expected = torch.sigmoid(out["logit_steps"]).amax(dim=1)
        torch.testing.assert_close(out["y_prob"], expected)

    def test_loss_is_target_replication(self):
        model = MixLSTM(self.dataset, hidden_dim=8)
        out = model(**self.batch)
        labels = out["y_true"].expand(-1, STEPS).unsqueeze(-1)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            out["logit_steps"], labels
        )
        torch.testing.assert_close(out["loss"], expected)

    def test_gradients_reach_every_parameter(self):
        for mixing in ("mix", "parametric", "state"):
            with self.subTest(mixing=mixing):
                model = MixLSTM(self.dataset, hidden_dim=8, num_cells=2, mixing=mixing)
                model(**self.batch)["loss"].backward()
                for name, param in model.named_parameters():
                    if param.requires_grad and param.numel():
                        self.assertIsNotNone(param.grad, name)
                        self.assertTrue(torch.isfinite(param.grad).all(), name)
                        self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_training_step_reduces_loss(self):
        model = MixLSTM(self.dataset, hidden_dim=8, num_cells=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
        first = model(**self.batch)["loss"]
        for _ in range(10):
            optimizer.zero_grad()
            loss = model(**self.batch)["loss"]
            loss.backward()
            optimizer.step()
        self.assertLess(loss.item(), first.item())

    def test_aggregations(self):
        last = MixLSTM(self.dataset, hidden_dim=8, aggregate="last")
        out = last(**self.batch)
        torch.testing.assert_close(out["logit"], out["logit_steps"][:, -1])
        mean = MixLSTM(self.dataset, hidden_dim=8, aggregate="mean")
        out = mean(**self.batch)
        torch.testing.assert_close(out["logit"], out["logit_steps"].mean(dim=1))

    def test_smoothness_penalty_is_added(self):
        plain = MixLSTM(self.dataset, hidden_dim=8, num_cells=2)
        smooth = MixLSTM(self.dataset, hidden_dim=8, num_cells=2, smoothness=10.0)
        smooth.load_state_dict(plain.state_dict())
        base = plain(**self.batch)
        penalized = smooth(**self.batch)
        penalty = mixing_smoothness(base["mixing_weights"])
        torch.testing.assert_close(penalized["loss"], base["loss"] + 10.0 * penalty)

    def test_mixing_weights_and_embeddings(self):
        model = MixLSTM(self.dataset, hidden_dim=8, num_cells=3, mixing="shift")
        self.assertEqual(model.mixing_weights().argmax(-1).tolist(), [0, 0, 1, 1, 2, 2])
        out = model(embed=True, **self.batch)
        self.assertEqual(out["embed"].shape, (6, 8))

    def test_predicts_without_labels(self):
        model = MixLSTM(self.dataset, hidden_dim=8)
        batch = {k: v for k, v in self.batch.items() if k != "label"}
        out = model(**batch)
        self.assertNotIn("loss", out)
        self.assertEqual(out["y_prob"].shape, (6, 1))

    def test_zero_padded_steps_are_ignored(self):
        """Trailing all-zero steps (collate padding) do not change predictions."""
        model = MixLSTM(self.dataset, hidden_dim=8)
        model.eval()
        batch = dict(self.batch)
        padded = dict(batch)
        for key in ("vitals", "flags"):
            zeros = torch.zeros(6, 3, batch[key].shape[-1])
            padded[key] = torch.cat([batch[key], zeros], dim=1)
        # Make sure no real step is all zero.
        padded["flags"][:, :STEPS] += 1.0
        batch["flags"] = padded["flags"][:, :STEPS]
        torch.testing.assert_close(model(**padded)["y_prob"], model(**batch)["y_prob"])

    def test_save_and_load_state(self):
        model = MixLSTM(self.dataset, hidden_dim=8, num_cells=2)
        model.eval()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mixlstm.pt"
            torch.save(model.state_dict(), path)
            restored = MixLSTM(self.dataset, hidden_dim=8, num_cells=2)
            restored.load_state_dict(torch.load(path))
        restored.eval()
        torch.testing.assert_close(
            restored(**self.batch)["y_prob"], model(**self.batch)["y_prob"]
        )

    def test_other_label_types(self):
        multiclass = _dataset(
            _samples(label=lambda i: i % 3), output_schema={"label": "multiclass"}
        )
        batch = next(iter(get_dataloader(multiclass, batch_size=6)))
        model = MixLSTM(multiclass, hidden_dim=8, aggregate="last")
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (6, 3))
        self.assertTrue(math.isfinite(out["loss"].item()))
        with self.assertRaises(ValueError):
            MixLSTM(multiclass, hidden_dim=8, aggregate="max")

        regression = _dataset(
            _samples(label=lambda i: float(i)), output_schema={"label": "regression"}
        )
        batch = next(iter(get_dataloader(regression, batch_size=6)))
        out = MixLSTM(regression, hidden_dim=8, aggregate="mean")(**batch)
        self.assertEqual(out["y_prob"].shape, (6, 1))

    def test_invalid_configurations(self):
        with self.assertRaises(ValueError):
            MixLSTM(self.dataset, aggregate="median")
        with self.assertRaises(ValueError):
            MixLSTM(self.dataset, smoothness=-1.0)
        with self.assertRaises(ValueError):
            MixLSTM(self.dataset, mixing="hyper")
        tokens = create_sample_dataset(
            samples=[
                {"patient_id": "a", "codes": ["x", "y"], "label": 0},
                {"patient_id": "b", "codes": ["y"], "label": 1},
            ],
            input_schema={"codes": "sequence"},
            output_schema={"label": "binary"},
        )
        with self.assertRaises(ValueError):
            MixLSTM(tokens)


if __name__ == "__main__":
    unittest.main()


class TestHyperLSTMLayer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.x = torch.randn(4, STEPS, 5)

    def test_output_shapes(self):
        layer = HyperLSTMLayer(5, 8, hyper_hidden_size=4, embedding_size=3)
        outputs, last = layer(self.x)
        self.assertEqual(outputs.shape, (4, STEPS, 8))
        self.assertEqual(last.shape, (4, 8))
        torch.testing.assert_close(last, outputs[:, -1])

    def test_equals_an_lstm_at_initialization(self):
        # Scales start at 1 and the bias shift at 0 (Ha et al., 2017).
        layer = HyperLSTMLayer(5, 8, hyper_hidden_size=4)
        reference = torch.nn.LSTM(5, 8, batch_first=True)
        with torch.no_grad():
            reference.weight_ih_l0.copy_(layer.weight_ih)
            reference.weight_hh_l0.copy_(layer.weight_hh)
            reference.bias_ih_l0.copy_(layer.bias)
            reference.bias_hh_l0.zero_()
        expected, _ = reference(self.x)
        outputs, _ = layer(self.x)
        torch.testing.assert_close(outputs, expected, rtol=1e-5, atol=1e-6)

    def test_hyper_network_changes_the_weights_over_time(self):
        layer = HyperLSTMLayer(5, 8, hyper_hidden_size=4)
        with torch.no_grad():
            layer.embed_x.weight.normal_()  # z (hence the scales) now vary
        reference = torch.nn.LSTM(5, 8, batch_first=True)
        with torch.no_grad():
            reference.weight_ih_l0.copy_(layer.weight_ih)
            reference.weight_hh_l0.copy_(layer.weight_hh)
            reference.bias_ih_l0.copy_(layer.bias)
            reference.bias_hh_l0.zero_()
        self.assertFalse(torch.allclose(layer(self.x)[0], reference(self.x)[0]))

    def test_gradients_reach_the_hyper_network(self):
        layer = HyperLSTMLayer(5, 8, hyper_hidden_size=4)
        outputs, _ = layer(self.x)
        outputs.pow(2).sum().backward()
        for name in ("embed_x.weight", "embed_h.weight", "shift_b", "weight_ih"):
            grad = dict(layer.named_parameters())[name].grad
            self.assertIsNotNone(grad, name)
            self.assertGreater(float(grad.abs().sum()), 0.0, name)

    def test_padded_steps_keep_the_state(self):
        layer = HyperLSTMLayer(5, 8, hyper_hidden_size=4, layer_norm=True,
                               init="orthogonal")
        mask = torch.ones(4, STEPS, dtype=torch.bool)
        mask[:, 3:] = False
        outputs, last = layer(self.x, mask)
        for t in range(3, STEPS):
            torch.testing.assert_close(outputs[:, t], outputs[:, 2])
        torch.testing.assert_close(last, outputs[:, 2])
        short, _ = layer(self.x[:, :3])
        torch.testing.assert_close(outputs[:, :3], short)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            HyperLSTMLayer(5, 0)
        with self.assertRaises(ValueError):
            HyperLSTMLayer(5, 8, init="xavier")
        with self.assertRaises(ValueError):
            HyperLSTMLayer(5, 8, dropout=1.0)
        with self.assertRaises(ValueError):
            HyperLSTMLayer(5, 8)(torch.randn(2, STEPS, 4))


class TestBaselineModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=6)))

    def setUp(self):
        torch.manual_seed(0)

    def models(self):
        return {
            "HyperLSTM": HyperLSTM(self.dataset, hidden_dim=8, hyper_hidden_dim=4),
            "HourlyMLP": HourlyMLP(self.dataset, hidden_dim=8),
        }

    def test_forward_scoring_and_training_step(self):
        for name, model in self.models().items():
            with self.subTest(model=name):
                out = model(**self.batch, embed=True)
                self.assertEqual(out["logit_steps"].shape, (6, STEPS, 1))
                self.assertEqual(out["embed"].shape, (6, 8))
                # Stay score = highest hourly risk; loss = target replication.
                torch.testing.assert_close(
                    out["y_prob"], torch.sigmoid(out["logit_steps"]).amax(dim=1)
                )
                targets = out["y_true"].repeat_interleave(STEPS, dim=0)
                expected = torch.nn.functional.binary_cross_entropy_with_logits(
                    out["logit_steps"].reshape(-1, 1), targets
                )
                torch.testing.assert_close(out["loss"], expected)
                optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
                before = [p.detach().clone() for p in model.parameters()]
                out["loss"].backward()
                optimizer.step()
                changed = [
                    not torch.equal(b, p) for b, p in zip(before, model.parameters(),
                                                           strict=True)
                ]
                self.assertTrue(any(changed))

    def test_hourly_mlp_predicts_each_hour_independently(self):
        model = HourlyMLP(self.dataset, hidden_dim=8)
        out = model(**self.batch)
        batch = dict(self.batch)
        vitals = batch["vitals"].clone()
        vitals[:, 2] += 5.0  # change hour 2 only
        batch["vitals"] = vitals
        changed = model(**batch)["logit_steps"]
        unchanged = [t for t in range(STEPS) if t != 2]
        torch.testing.assert_close(
            changed[:, unchanged], out["logit_steps"][:, unchanged]
        )
        self.assertFalse(torch.allclose(changed[:, 2], out["logit_steps"][:, 2]))

    def test_save_and_load(self):
        for name, model in self.models().items():
            with self.subTest(model=name), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "model.pt"
                torch.save(model.state_dict(), path)
                torch.manual_seed(1)
                fresh = type(model)(self.dataset, hidden_dim=8, **(
                    {"hyper_hidden_dim": 4} if name == "HyperLSTM" else {}
                ))
                fresh.load_state_dict(torch.load(path))
                model.eval()
                fresh.eval()
                torch.testing.assert_close(
                    fresh(**self.batch)["y_prob"], model(**self.batch)["y_prob"]
                )

    def test_invalid_configurations(self):
        with self.assertRaises(ValueError):
            HourlyMLP(self.dataset, hidden_dim=0)
        with self.assertRaises(ValueError):
            HyperLSTM(self.dataset, hidden_dim=8, aggregate="median")

