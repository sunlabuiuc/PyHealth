"""Tests for the mixLSTM model (relaxed parameter sharing).

Contributor: Tejna Dasari (tejnad2@illinois.edu)
Paper: Oh et al., "Relaxed Parameter Sharing: Effectively Modeling
    Time-Varying Relationships in Clinical Time-Series", MLHC 2019.
    https://proceedings.mlr.press/v106/oh19a.html

All tests use tiny synthetic data and run in milliseconds.
"""

import os
import tempfile
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MixLSTM, MixLSTMLayer
from tests.core.timeseries_test_utils import padded_series


def _code_dataset():
    """Two patients with visit-level code sequences and a binary label."""
    samples = [
        {
            "patient_id": "patient-0",
            "visit_id": "visit-0",
            "conditions": ["cond-33", "cond-86", "cond-80", "cond-12"],
            "procedures": ["proc-12", "proc-45", "proc-23"],
            "label": 0,
        },
        {
            "patient_id": "patient-1",
            "visit_id": "visit-1",
            "conditions": ["cond-33", "cond-86", "cond-80"],
            "procedures": ["proc-12"],
            "label": 1,
        },
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "sequence", "procedures": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="test_mixlstm_codes",
    )


def _visit_dataset():
    """Two patients with codes nested by visit and real gaps between visits."""
    samples = [
        {
            "patient_id": "patient-0",
            "visit_id": "visit-0",
            "codes": ([0.0, 12.0, 90.0], [["A01", "B02"], ["C03"], ["A01", "D04"]]),
            "label": 1,
        },
        {
            "patient_id": "patient-1",
            "visit_id": "visit-1",
            "codes": ([0.0, 3.5], [["B02"], ["C03", "D04"]]),
            "label": 0,
        },
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"codes": "stagenet"},
        output_schema={"label": "binary"},
        dataset_name="test_mixlstm_visits",
    )


class TestMixLSTMLayer(unittest.TestCase):
    """Tests for the standalone MixLSTMLayer."""

    def setUp(self):
        torch.manual_seed(42)

    def test_output_shapes(self):
        """Outputs have [B, T, H] and [B, H] shapes for every mixing mode."""
        x = torch.randn(3, 6, 5)
        for mixing in ("free", "hard", "input", "positional", "time"):
            for cell in ("LSTM", "GRU"):
                layer = MixLSTMLayer(
                    5, 4, num_mixtures=3, mixing=mixing, max_steps=6, cell=cell
                )
                outputs, last = layer(x)
                self.assertEqual(outputs.shape, (3, 6, 4), (mixing, cell))
                self.assertEqual(last.shape, (3, 4), (mixing, cell))

    def test_mixing_weights_are_convex(self):
        """lambda_t is non-negative and sums to one at every step."""
        layer = MixLSTMLayer(5, 4, num_mixtures=3, mixing="free", max_steps=6)
        schedule = layer.mixing_schedule(8)  # longer than max_steps on purpose
        self.assertEqual(schedule.shape, (8, 3))
        self.assertTrue(torch.all(schedule >= 0))
        self.assertTrue(torch.allclose(schedule.sum(dim=-1), torch.ones(8)))
        # Steps beyond max_steps reuse the last learned row.
        self.assertTrue(torch.allclose(schedule[5], schedule[7]))

        layer = MixLSTMLayer(5, 4, num_mixtures=3, mixing="positional")
        schedule = layer.mixing_schedule(10)
        self.assertTrue(torch.allclose(schedule.sum(dim=-1), torch.ones(10)))

    def test_hard_mixing_is_shiftlstm_schedule(self):
        """'hard' assigns contiguous blocks of steps to one weight set each."""
        layer = MixLSTMLayer(5, 4, num_mixtures=2, mixing="hard", max_steps=6)
        schedule = layer.mixing_schedule(6)
        expected = torch.tensor([[1.0, 0.0]] * 3 + [[0.0, 1.0]] * 3)
        self.assertTrue(torch.equal(schedule, expected))

        # K = max_steps gives one weight set per step (no sharing at all).
        layer = MixLSTMLayer(5, 4, num_mixtures=6, mixing="hard", max_steps=6)
        self.assertTrue(torch.equal(layer.mixing_schedule(6), torch.eye(6)))

    def test_input_mixing_has_no_schedule(self):
        """'input' mixing depends on the data, so no fixed schedule exists."""
        layer = MixLSTMLayer(5, 4, num_mixtures=2, mixing="input")
        with self.assertRaises(ValueError):
            layer.mixing_schedule(4)

    def test_single_mixture_matches_torch_lstm(self):
        """With K = 1 and no dropout the layer equals torch.nn.LSTM."""
        torch.manual_seed(0)
        ref = torch.nn.LSTM(5, 4, batch_first=True)
        layer = MixLSTMLayer(5, 4, num_mixtures=1, dropout=0.0)
        with torch.no_grad():
            layer.weight_ih[0].copy_(ref.weight_ih_l0)
            layer.weight_hh[0].copy_(ref.weight_hh_l0)
            layer.bias_ih[0].copy_(ref.bias_ih_l0)
            layer.bias_hh[0].copy_(ref.bias_hh_l0)
        x = torch.randn(2, 7, 5)
        expected, _ = ref(x)
        outputs, last = layer(x)
        self.assertTrue(torch.allclose(outputs, expected, atol=1e-6))
        self.assertTrue(torch.allclose(last, expected[:, -1], atol=1e-6))

    def test_single_mixture_matches_torch_gru(self):
        """With K = 1 and no dropout the GRU cell equals torch.nn.GRU."""
        torch.manual_seed(0)
        ref = torch.nn.GRU(5, 4, batch_first=True)
        layer = MixLSTMLayer(5, 4, num_mixtures=1, cell="GRU", dropout=0.0)
        with torch.no_grad():
            layer.weight_ih[0].copy_(ref.weight_ih_l0)
            layer.weight_hh[0].copy_(ref.weight_hh_l0)
            layer.bias_ih[0].copy_(ref.bias_ih_l0)
            layer.bias_hh[0].copy_(ref.bias_hh_l0)
        x = torch.randn(2, 7, 5)
        expected, _ = ref(x)
        outputs, _ = layer(x)
        self.assertTrue(torch.allclose(outputs, expected, atol=1e-6))

    def test_padding_does_not_change_state(self):
        """Padded steps leave the hidden state and last output unchanged."""
        layer = MixLSTMLayer(5, 4, num_mixtures=2, mixing="free", dropout=0.0)
        layer.eval()
        x = torch.randn(1, 4, 5)
        mask = torch.tensor([[1, 1, 1, 0]])
        outputs_padded, last_padded = layer(x, mask)
        outputs_short, last_short = layer(x[:, :3])
        self.assertTrue(torch.allclose(outputs_padded[:, :3], outputs_short))
        self.assertTrue(torch.allclose(last_padded, last_short))
        self.assertTrue(torch.allclose(outputs_padded[:, 3], outputs_padded[:, 2]))

    def test_all_zero_mask_is_handled(self):
        """A row whose mask is all zero is treated as length one."""
        layer = MixLSTMLayer(5, 4, num_mixtures=2)
        x = torch.randn(2, 3, 5)
        mask = torch.tensor([[1, 1, 0], [0, 0, 0]])
        outputs, last = layer(x, mask)
        self.assertEqual(last.shape, (2, 4))
        self.assertFalse(torch.isnan(outputs).any())

    def test_mixing_logits_receive_gradients(self):
        """The learned schedule is trained end to end."""
        layer = MixLSTMLayer(5, 4, num_mixtures=3, mixing="free", max_steps=6)
        _, last = layer(torch.randn(2, 6, 5))
        last.sum().backward()
        self.assertIsNotNone(layer.mixing_logits.grad)
        self.assertGreater(layer.mixing_logits.grad.abs().sum().item(), 0.0)

    def test_time_mixing_uses_real_intervals(self):
        """'time' mixing reads per-step intervals and reacts to them."""
        torch.manual_seed(0)
        layer = MixLSTMLayer(5, 4, num_mixtures=3, mixing="time", dropout=0.0)
        layer.eval()
        x = torch.randn(2, 4, 5)
        regular = torch.ones(2, 4)
        irregular = torch.tensor([[0.0, 1.0, 30.0, 400.0], [0.0, 0.5, 0.5, 0.5]])
        out_regular, _ = layer(x, time=regular)
        out_irregular, _ = layer(x, time=irregular)
        self.assertEqual(out_regular.shape, (2, 4, 4))
        self.assertFalse(torch.allclose(out_regular, out_irregular))
        # No time given == unit intervals.
        out_default, _ = layer(x)
        self.assertTrue(torch.allclose(out_default, out_regular))
        # The schedule is convex for any intervals, and can be inspected.
        schedule = layer.mixing_schedule(4, time=irregular[0])
        self.assertEqual(schedule.shape, (4, 3))
        self.assertTrue(torch.all(schedule >= 0))
        self.assertTrue(torch.allclose(schedule.sum(dim=-1), torch.ones(4)))

    def test_time_gate_receives_gradients(self):
        """The time gate is trained end to end."""
        layer = MixLSTMLayer(5, 4, num_mixtures=2, mixing="time")
        _, last = layer(torch.randn(2, 3, 5), time=torch.rand(2, 3) * 10)
        last.sum().backward()
        self.assertIsNotNone(layer.mixing_gate.weight.grad)
        self.assertGreater(layer.mixing_gate.weight.grad.abs().sum().item(), 0.0)

    def test_invalid_arguments(self):
        """Bad configurations fail fast."""
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 4, num_mixtures=0)
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 4, mixing="soft")
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 4, cell="RNN")
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 4, positional_dim=3)


class TestMixLSTM(unittest.TestCase):
    """Tests for the MixLSTM BaseModel wrapper."""

    def setUp(self):
        torch.manual_seed(42)
        self.dataset = _code_dataset()
        self.model = MixLSTM(
            dataset=self.dataset, embedding_dim=8, hidden_dim=4, num_mixtures=2
        )

    def test_model_initialization(self):
        """The model builds one MixLSTMLayer per feature."""
        self.assertIsInstance(self.model, MixLSTM)
        self.assertEqual(self.model.embedding_dim, 8)
        self.assertEqual(self.model.hidden_dim, 4)
        self.assertEqual(self.model.num_mixtures, 2)
        self.assertEqual(self.model.label_key, "label")
        self.assertEqual(set(self.model.mixlstm.keys()), {"conditions", "procedures"})
        for layer in self.model.mixlstm.values():
            self.assertIsInstance(layer, MixLSTMLayer)

    def test_model_forward(self):
        """The forward pass returns loss, y_prob, y_true and logit."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            ret = self.model(**batch)
        for key in ("loss", "y_prob", "y_true", "logit"):
            self.assertIn(key, ret)
        self.assertEqual(ret["y_prob"].shape, (2, 1))
        self.assertEqual(ret["logit"].shape, (2, 1))
        self.assertEqual(ret["y_true"].shape[0], 2)
        self.assertEqual(ret["loss"].dim(), 0)

    def test_model_backward(self):
        """Gradients flow to the recurrent weights and the mixing schedule."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        ret = self.model(**batch)
        ret["loss"].backward()
        for name, param in self.model.named_parameters():
            if "mixlstm" in name:
                self.assertIsNotNone(param.grad, name)

    def test_predict_without_label(self):
        """Inference works when the label is absent from the batch."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        batch.pop("label")
        with torch.no_grad():
            ret = self.model(**batch)
        self.assertNotIn("loss", ret)
        self.assertEqual(ret["y_prob"].shape, (2, 1))

    def test_model_with_embedding(self):
        """Patient embeddings are returned when requested."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        batch["embed"] = True
        with torch.no_grad():
            ret = self.model(**batch)
        self.assertEqual(ret["embed"].shape, (2, 2 * self.model.hidden_dim))

    def test_configurations(self):
        """Every mixing mode and cell type runs end to end."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        for mixing in ("free", "hard", "input", "positional", "time"):
            for cell in ("LSTM", "GRU"):
                model = MixLSTM(
                    dataset=self.dataset,
                    embedding_dim=8,
                    hidden_dim=4,
                    num_mixtures=3,
                    mixing=mixing,
                    max_steps=4,
                    cell=cell,
                )
                with torch.no_grad():
                    ret = model(**batch)
                self.assertEqual(ret["y_prob"].shape, (2, 1), (mixing, cell))

    def test_timeseries_input(self):
        """Hourly lab time series (the paper's setting) are supported."""
        dataset = padded_series()
        model = MixLSTM(
            dataset=dataset, embedding_dim=8, hidden_dim=4, num_mixtures=2
        )
        loader = get_dataloader(dataset, batch_size=3, shuffle=False)
        batch = next(iter(loader))
        ret = model(**batch)
        self.assertEqual(ret["y_prob"].shape, (3, 1))
        ret["loss"].backward()
        self.assertIsNotNone(model.mixlstm["vitals"].weight_ih.grad)

    def test_visit_level_input_with_time(self):
        """Codes nested by visit plus real inter-visit gaps (stagenet schema)."""
        dataset = _visit_dataset()
        self.assertEqual(dataset.input_processors["codes"].schema(), ("time", "value"))
        loader = get_dataloader(dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        for mixing in ("free", "time"):
            model = MixLSTM(
                dataset=dataset,
                embedding_dim=8,
                hidden_dim=4,
                num_mixtures=2,
                mixing=mixing,
            )
            ret = model(**batch)
            self.assertEqual(ret["y_prob"].shape, (2, 1), mixing)
            ret["loss"].backward()
            self.assertIsNotNone(model.mixlstm["codes"].weight_ih.grad, mixing)
        # The time gate saw the gaps: its weights received gradient.
        self.assertIsNotNone(model.mixlstm["codes"].mixing_gate.weight.grad)

    def test_rejects_layer_size_kwargs(self):
        """input_size / hidden_size come from the model dims."""
        with self.assertRaises(ValueError):
            MixLSTM(dataset=self.dataset, input_size=8)
        with self.assertRaises(ValueError):
            MixLSTM(dataset=self.dataset, hidden_size=8)

    def test_state_dict_roundtrip(self):
        """The model saves to disk and loads back, learned schedule included."""
        clone = MixLSTM(
            dataset=self.dataset, embedding_dim=8, hidden_dim=4, num_mixtures=2
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "mixlstm.pt")
            torch.save(self.model.state_dict(), path)
            clone.load_state_dict(torch.load(path))
        self.assertFalse(os.path.exists(path))  # temporary directory cleaned up
        for (name, p1), (_, p2) in zip(
            self.model.named_parameters(), clone.named_parameters()
        ):
            self.assertTrue(torch.equal(p1, p2), name)


if __name__ == "__main__":
    unittest.main()
