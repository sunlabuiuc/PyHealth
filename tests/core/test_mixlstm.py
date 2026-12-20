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
import warnings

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


def _lab_dataset():
    """Two patients with lab vectors and hours-since-admission time stamps."""
    samples = [
        {
            "patient_id": "patient-0",
            "visit_id": "visit-0",
            "labs": (
                [0.0, 6.0, 30.0, 2.0],
                [[1.0, 0.5], [1.2, 0.4], [0.9, 0.6], [1.1, 0.5]],
            ),
            "label": 1,
        },
        {
            "patient_id": "patient-1",
            "visit_id": "visit-1",
            "labs": ([0.0, 12.0], [[0.8, 0.7], [0.7, 0.9]]),
            "label": 0,
        },
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"labs": "stagenet_tensor"},
        output_schema={"label": "binary"},
        dataset_name="test_mixlstm_labs",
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

    def test_hard_mixing_matches_switched_torch_lstm(self):
        """K = 2 'hard' mixing equals two torch LSTMCells switched mid-sequence.

        Weight set 0 is copied into one cell and set 1 into another; the
        reference runs the first half of the steps with the first cell and
        the rest with the second, carrying the state across the switch.
        """
        torch.manual_seed(0)
        layer = MixLSTMLayer(
            5, 4, num_mixtures=2, mixing="hard", max_steps=6, dropout=0.0
        )
        layer.eval()
        cells = [torch.nn.LSTMCell(5, 4) for _ in range(2)]
        with torch.no_grad():
            for k, cell in enumerate(cells):
                cell.weight_ih.copy_(layer.weight_ih[k])
                cell.weight_hh.copy_(layer.weight_hh[k])
                cell.bias_ih.copy_(layer.bias_ih[k])
                cell.bias_hh.copy_(layer.bias_hh[k])
        x = torch.randn(3, 6, 5)
        h = torch.zeros(3, 4)
        c = torch.zeros(3, 4)
        expected = []
        for t in range(6):
            h, c = cells[0 if t < 3 else 1](x[:, t], (h, c))
            expected.append(h)
        expected = torch.stack(expected, dim=1)
        outputs, last = layer(x)
        self.assertTrue(torch.allclose(outputs, expected, atol=1e-6))
        self.assertTrue(torch.allclose(last, expected[:, -1], atol=1e-6))
        # The switch matters: a single cell does not reproduce the output.
        h = torch.zeros(3, 4)
        c = torch.zeros(3, 4)
        for t in range(6):
            h, c = cells[0](x[:, t], (h, c))
        self.assertFalse(torch.allclose(outputs[:, -1], h, atol=1e-4))

    def test_free_mixing_matches_explicitly_mixed_weights(self):
        """K = 3 'free' mixing equals a cell whose weights are mixed per step.

        Checks the pre-activation trick used in ``forward``: mixing the
        pre-activations with ``lambda_t`` is the same as running a standard
        cell with ``W_t = sum_k lambda_tk W_k`` and ``b_t = sum_k lambda_tk b_k``,
        for both the LSTM and the GRU cell.
        """
        torch.manual_seed(0)
        for cell_type, ref_cell in (("LSTM", torch.nn.LSTMCell), ("GRU", torch.nn.GRUCell)):
            layer = MixLSTMLayer(
                5, 4, num_mixtures=3, mixing="free", max_steps=7, cell=cell_type, dropout=0.0
            )
            layer.eval()
            schedule = layer.mixing_schedule(7)  # [T, K], rows sum to one
            ref = ref_cell(5, 4)
            x = torch.randn(2, 7, 5)
            h = torch.zeros(2, 4)
            c = torch.zeros(2, 4)
            expected = []
            for t in range(7):
                lam = schedule[t]
                with torch.no_grad():
                    ref.weight_ih.copy_(torch.einsum("k,kgi->gi", lam, layer.weight_ih))
                    ref.weight_hh.copy_(torch.einsum("k,kgh->gh", lam, layer.weight_hh))
                    ref.bias_ih.copy_(lam @ layer.bias_ih)
                    ref.bias_hh.copy_(lam @ layer.bias_hh)
                if cell_type == "LSTM":
                    h, c = ref(x[:, t], (h, c))
                else:
                    h = ref(x[:, t], h)
                expected.append(h)
            expected = torch.stack(expected, dim=1)
            outputs, last = layer(x)
            self.assertTrue(torch.allclose(outputs, expected, atol=1e-6), cell_type)
            self.assertTrue(torch.allclose(last, expected[:, -1], atol=1e-6), cell_type)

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

    def test_offset_times_match_equivalent_gaps(self):
        """time_kind='offset' gives the same features as the equivalent gaps."""
        torch.manual_seed(0)
        gap_layer = MixLSTMLayer(5, 4, num_mixtures=3, mixing="time", dropout=0.0)
        offset_layer = MixLSTMLayer(
            5, 4, num_mixtures=3, mixing="time", dropout=0.0, time_kind="offset"
        )
        offset_layer.load_state_dict(gap_layer.state_dict())
        gap_layer.eval()
        offset_layer.eval()
        x = torch.randn(1, 4, 5)
        gaps = torch.tensor([[0.0, 1.0, 30.0, 400.0]])
        offsets = torch.cumsum(gaps, dim=1)
        out_gap, _ = gap_layer(x, time=gaps)
        out_offset, _ = offset_layer(x, time=offsets)
        self.assertTrue(torch.allclose(out_gap, out_offset, atol=1e-6))
        # A drop in the offset (a new admission) counts as a gap of zero.
        restart = torch.tensor([[0.0, 1.0, 31.0, 2.0]])
        self.assertEqual(offset_layer(x, time=restart)[0].shape, (1, 4, 4))
        with self.assertRaises(ValueError):
            MixLSTMLayer(5, 4, mixing="time", time_kind="minutes")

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

    def test_padded_timeseries_matches_unpadded(self):
        """Zero padding of a numeric series does not change its output."""
        dataset = padded_series()
        model = MixLSTM(
            dataset=dataset, embedding_dim=8, hidden_dim=4, num_mixtures=2
        )
        model.eval()
        batch = next(iter(get_dataloader(dataset, batch_size=3, shuffle=False)))
        padded = model(**batch)["y_prob"]
        # Patient 0 has 2 real steps and is padded to 5 in the batch.
        alone = model(
            vitals=batch["vitals"][:1, :2], label=batch["label"][:1]
        )["y_prob"]
        self.assertTrue(torch.allclose(padded[:1], alone, atol=1e-6))

    def test_explicit_mask_overrides_zero_detection(self):
        """A <feature_key>_mask keeps all-zero steps that would be padding."""
        dataset = padded_series()
        model = MixLSTM(
            dataset=dataset, embedding_dim=8, hidden_dim=4, num_mixtures=2
        )
        model.eval()
        batch = next(iter(get_dataloader(dataset, batch_size=3, shuffle=False)))
        derived = model(**batch)["y_prob"]
        # True lengths are 2, 5 and 3; patient 2's three steps are all zero.
        lengths = torch.tensor([2, 5, 3])
        mask = torch.arange(batch["vitals"].shape[1])[None, :] < lengths[:, None]
        explicit = model(**batch, vitals_mask=mask)["y_prob"]
        self.assertTrue(torch.allclose(derived[:2], explicit[:2], atol=1e-6))
        self.assertFalse(torch.allclose(derived[2], explicit[2], atol=1e-4))
        with self.assertRaises(ValueError):
            model(**batch, vitals_mask=mask[:, :2])
        with self.assertRaises(ValueError):
            model(**batch, vitals_mask=mask.flip(1))

    def test_padded_stagenet_tensor_matches_unpadded(self):
        """Padding a stagenet_tensor feature does not change its output."""
        dataset = _lab_dataset()
        self.assertEqual(dataset.input_processors["labs"].schema(), ("time", "value"))
        model = MixLSTM(
            dataset=dataset,
            embedding_dim=8,
            hidden_dim=4,
            num_mixtures=2,
            mixing="time",
            time_kind={"labs": "offset"},
        )
        model.eval()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        padded = model(**batch)["y_prob"]
        time, value = batch["labs"]
        # Patient 1 has 2 real steps and is padded to 4 in the batch.
        alone = model(
            labs=(time[1:, :2], value[1:, :2]), label=batch["label"][1:]
        )["y_prob"]
        self.assertTrue(torch.allclose(padded[1:], alone, atol=1e-6))

    def test_time_kind_per_feature(self):
        """time_kind maps feature keys to gap / offset / ignore."""
        dataset = _visit_dataset()
        batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        model = MixLSTM(
            dataset=dataset,
            embedding_dim=8,
            hidden_dim=4,
            mixing="time",
            time_kind={"codes": "ignore"},
        )
        self.assertEqual(model.time_kind, {"codes": "ignore"})
        self.assertEqual(model(**batch)["y_prob"].shape, (2, 1))
        model = MixLSTM(dataset=dataset, embedding_dim=8, hidden_dim=4)
        self.assertEqual(model.time_kind, {"codes": "gap"})
        with self.assertRaises(ValueError):
            MixLSTM(dataset=dataset, embedding_dim=8, time_kind="minutes")

    def test_warns_when_stagenet_tensor_left_on_gap(self):
        """mixing='time' warns if a stagenet_tensor feature keeps the default."""
        dataset = _lab_dataset()
        with self.assertWarns(UserWarning):
            MixLSTM(dataset=dataset, embedding_dim=8, hidden_dim=8, mixing="time")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            MixLSTM(
                dataset=dataset,
                embedding_dim=8,
                hidden_dim=8,
                mixing="time",
                time_kind={"labs": "offset"},
            )
            # Other mixing modes never read the time stamps, so no warning.
            MixLSTM(dataset=dataset, embedding_dim=8, hidden_dim=8, mixing="free")

    def test_drop_in_kwargs(self):
        """rnn_type is an alias of cell; RNN-only kwargs fail loudly."""
        model = MixLSTM(
            dataset=self.dataset, embedding_dim=8, hidden_dim=4, rnn_type="GRU"
        )
        self.assertEqual(model.mixlstm["conditions"].cell, "GRU")
        for name in ("num_layers", "bidirectional"):
            with self.assertRaises(ValueError):
                MixLSTM(dataset=self.dataset, embedding_dim=8, **{name: 2})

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
        for (name, p1), (_, p2) in zip(
            self.model.named_parameters(), clone.named_parameters()
        ):
            self.assertTrue(torch.equal(p1, p2), name)


if __name__ == "__main__":
    unittest.main()
