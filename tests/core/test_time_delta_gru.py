"""Unit tests for TimeDeltaGRU, TimeDeltaGRULayer, and elapsed_time_to_delta."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    TimeDeltaGRU,
    TimeDeltaGRULayer,
    elapsed_time_to_delta,
)


class TestElapsedTimeToDelta(unittest.TestCase):
    """Tests for elapsed_time_to_delta."""

    def test_elapsed_before_end_known_gaps_and_repeated(self):
        """Decreasing elapsed-before-end timestamps yield expected non-negative gaps."""
        times = torch.tensor([[48.0, 24.0, 24.0, 6.0, 0.0]])
        mask = torch.tensor([[True, True, True, True, False]])
        got = elapsed_time_to_delta(times, mask, time_mode="elapsed_before_end")
        self.assertEqual(got.tolist(), [[0.0, 24.0, 0.0, 18.0, 0.0]])

    def test_elapsed_since_start_and_non_monotonic_clamped(self):
        """Increasing elapsed-since-start timestamps and non-monotonic clamp >= 0."""
        times = torch.tensor([[0.0, 2.5, 2.5, 1.0, 7.0]])
        mask = torch.tensor([[True, True, True, True, True]])
        got = elapsed_time_to_delta(times, mask, time_mode="elapsed_since_start")
        self.assertEqual(got.tolist(), [[0.0, 2.5, 0.0, 0.0, 6.0]])

    def test_masked_positions_never_update_prev_time(self):
        """Masked gaps do not corrupt later valid inter-event deltas."""
        times = torch.tensor([[10.0, 999.0, 4.0]])
        mask = torch.tensor([[True, False, True]])
        got = elapsed_time_to_delta(times, mask, time_mode="elapsed_before_end")
        self.assertEqual(got.tolist(), [[0.0, 0.0, 6.0]])

    def test_empty_and_fully_masked(self):
        """Empty seq_len=0 and all-False masks yield zero tensors."""
        empty = torch.zeros((2, 0))
        self.assertEqual(elapsed_time_to_delta(empty).shape, (2, 0))

        times = torch.tensor([[5.0, 2.0]])
        mask = torch.tensor([[False, False]])
        got = elapsed_time_to_delta(times, mask)
        self.assertEqual(got.tolist(), [[0.0, 0.0]])

    def test_non_finite_timestamps_ignored_safely(self):
        """NaN/Inf timestamps never produce NaN/Inf deltas or poison later steps."""
        times = torch.tensor([[20.0, float("nan"), float("inf"), 8.0]])
        mask = torch.tensor([[True, True, True, True]])
        got = elapsed_time_to_delta(times, mask, time_mode="elapsed_before_end")
        self.assertTrue(torch.isfinite(got).all())
        self.assertEqual(got.tolist(), [[0.0, 0.0, 0.0, 12.0]])


class TestTimeDeltaGRULayer(unittest.TestCase):
    """Tests for TimeDeltaGRULayer."""

    def setUp(self) -> None:
        torch.manual_seed(42)

    def test_output_shapes_and_modes(self):
        """Check bidirectional and unidirectional output shapes."""
        x = torch.randn(3, 5, 6)
        t = torch.tensor(
            [
                [10.0, 7.0, 3.0, 1.0, 0.0],
                [8.0, 4.0, 0.0, 0.0, 0.0],
                [5.0, 0.0, 0.0, 0.0, 0.0],
            ]
        )
        m = torch.tensor(
            [
                [1, 1, 1, 1, 1],
                [1, 1, 0, 0, 0],
                [1, 0, 0, 0, 0],
            ],
            dtype=torch.bool,
        )

        bi_layer = TimeDeltaGRULayer(
            input_size=6, hidden_size=4, num_layers=2, bidirectional=True, dropout=0.1
        )
        out_bi, pool_bi = bi_layer(x, t, m)
        self.assertEqual(out_bi.shape, (3, 5, 8))
        self.assertEqual(pool_bi.shape, (3, 8))

        uni_layer = TimeDeltaGRULayer(
            input_size=6, hidden_size=4, bidirectional=False, dropout=0.0
        )
        out_uni, pool_uni = uni_layer(x, t, m)
        self.assertEqual(out_uni.shape, (3, 5, 4))
        self.assertEqual(pool_uni.shape, (3, 4))

    def test_padding_invariance(self):
        """Trailing padded events and arbitrary pad timestamps do not alter output."""
        layer = TimeDeltaGRULayer(
            input_size=4, hidden_size=5, bidirectional=True, dropout=0.0
        )
        layer.eval()

        x_short = torch.randn(1, 3, 4)
        t_short = torch.tensor([[12.0, 5.0, 1.0]])
        m_short = torch.tensor([[True, True, True]])

        x_padded = torch.cat([x_short, torch.randn(1, 4, 4)], dim=1)
        t_padded = torch.tensor([[12.0, 5.0, 1.0, 999.0, -5.0, 0.0, 42.0]])
        m_padded = torch.tensor([[True, True, True, False, False, False, False]])

        out_s, pool_s = layer(x_short, t_short, m_short)
        out_p, pool_p = layer(x_padded, t_padded, m_padded)

        self.assertTrue(torch.allclose(pool_s, pool_p, atol=1e-6))
        self.assertTrue(torch.allclose(out_s, out_p[:, :3, :], atol=1e-6))
        self.assertTrue(torch.allclose(out_p[:, 3:, :], torch.zeros(1, 4, 10)))

    def test_fully_masked_and_empty_sequences(self):
        """Fully masked and seq_len=0 sequences return exact zeros."""
        layer = TimeDeltaGRULayer(input_size=4, hidden_size=3, dropout=0.0)
        layer.eval()

        x = torch.randn(2, 4, 4)
        t = torch.tensor([[5.0, 2.0, 1.0, 0.0], [3.0, 1.0, 0.0, 0.0]])
        m = torch.tensor(
            [[False, False, False, False], [True, True, False, False]]
        )
        out, pool = layer(x, t, m)
        self.assertTrue(torch.allclose(out[0], torch.zeros(4, 6)))
        self.assertTrue(torch.allclose(pool[0], torch.zeros(6)))
        self.assertGreater(pool[1].abs().sum().item(), 0.0)

        out_e, pool_e = layer(torch.zeros(2, 0, 4), torch.zeros(2, 0))
        self.assertEqual(out_e.shape, (2, 0, 6))
        self.assertEqual(pool_e.shape, (2, 6))
        self.assertTrue(torch.allclose(pool_e, torch.zeros(2, 6)))

    def test_masked_non_finite_placeholders_preserve_gradients(self):
        """A packed empty-sequence placeholder must not reach the GRU as NaN/Inf."""
        clean = torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[0.0, 0.0], [0.0, 0.0]]])
        dirty = clean.clone()
        dirty[1, 0] = torch.tensor([float("nan"), float("inf")])
        mask = torch.tensor([[True, True], [False, False]])
        for bidirectional in (False, True):
            with self.subTest(bidirectional=bidirectional):
                layer = TimeDeltaGRULayer(
                    input_size=2, hidden_size=3, bidirectional=bidirectional, dropout=0.0
                )
                expected_out, expected_pool = layer(clean, mask=mask)
                expected_pool[0].sum().backward()
                expected_grad = [p.grad.clone() for p in layer.parameters()]
                layer.zero_grad(set_to_none=True)

                out, pool = layer(dirty, mask=mask)
                pool[0].sum().backward()
                for p, grad in zip(layer.parameters(), expected_grad, strict=True):
                    self.assertTrue(torch.isfinite(p.grad).all())
                    torch.testing.assert_close(p.grad, grad)
                torch.testing.assert_close(out, expected_out)
                torch.testing.assert_close(pool, expected_pool)

    def test_backward_gru_receives_reversed_events_and_gaps(self):
        """Check packed backward inputs with ties and a noncontiguous mask."""
        x = torch.tensor([[[1.0], [2.0], [99.0], [3.0], [4.0]]])
        mask = torch.tensor([[True, True, False, True, True]])
        for mode, times in (
            ("elapsed_before_end", [[48.0, 24.0, 999.0, 24.0, 6.0]]),
            ("elapsed_since_start", [[0.0, 24.0, 999.0, 24.0, 42.0]]),
        ):
            with self.subTest(mode=mode):
                layer = TimeDeltaGRULayer(
                    input_size=1, hidden_size=2, dropout=0.0, time_mode=mode
                )
                observed = []
                handle = layer.gru_bw.register_forward_pre_hook(
                    lambda _module, inputs, observed=observed: observed.append(
                        inputs[0].data.detach()
                    )
                )
                try:
                    layer(x, torch.tensor(times), mask)
                finally:
                    handle.remove()
                self.assertEqual(len(observed), 1)
                torch.testing.assert_close(
                    observed[0], torch.tensor([[4.0, 0.0], [3.0, 18.0],
                                                [2.0, 0.0], [1.0, 24.0]])
                )

    def test_non_contiguous_mask_compaction_and_restoration(self):
        """Interleaved masked positions are skipped cleanly and zeroed in output."""
        layer = TimeDeltaGRULayer(
            input_size=4, hidden_size=3, bidirectional=True, dropout=0.0
        )
        layer.eval()
        x_valid = torch.randn(1, 2, 4)
        t_valid = torch.tensor([[10.0, 4.0]])
        _, pool_clean = layer(x_valid, t_valid)

        x_inter = torch.stack(
            [torch.zeros(4), x_valid[0, 0], torch.randn(4), x_valid[0, 1]],
            dim=0,
        ).unsqueeze(0)
        t_inter = torch.tensor([[99.0, 10.0, 50.0, 4.0]])
        m_inter = torch.tensor([[False, True, False, True]])
        out_inter, pool_inter = layer(x_inter, t_inter, m_inter)

        self.assertTrue(torch.allclose(pool_clean, pool_inter, atol=1e-6))
        self.assertTrue(torch.allclose(out_inter[0, 0], torch.zeros(6)))
        self.assertTrue(torch.allclose(out_inter[0, 2], torch.zeros(6)))


class TestTimeDeltaGRUModel(unittest.TestCase):
    """End-to-end tests for TimeDeltaGRU(BaseModel)."""

    def _build_dataset(self):
        samples = [
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "dp": ([10.0, 4.0, 0.0], ["DIAG_4019", "DIAG_25000", "PROC_3893"]),
                "cp": ([24.0, 12.0], ["MED_0001", "CHART_211"]),
                "stat": [65.0, 1.0, 3.5],
                "readmission": 1,
            },
            {
                "patient_id": "p2",
                "visit_id": "v2",
                "dp": ([0.0], []),
                "cp": ([6.0, 6.0, 1.0], ["MED_0002", "CHART_211", "CHART_220"]),
                "stat": [50.0, 0.0, 1.2],
                "readmission": 0,
            },
            {
                "patient_id": "p3",
                "visit_id": "v3",
                "dp": ([2.0], ["DIAG_4019"]),
                "cp": ([0.0], []),
                "stat": [72.0, 1.0, 5.0],
                "readmission": 1,
            },
        ]
        return create_sample_dataset(
            samples=samples,
            input_schema={"dp": "stagenet", "cp": "stagenet", "stat": "tensor"},
            output_schema={"readmission": "binary"},
            dataset_name="test_time_delta_gru_ds",
        )

    def test_processor_compatibility_forward_backward_and_eval(self):
        """Test DataLoader integration, finite grads, train/eval modes."""
        torch.manual_seed(0)
        ds = self._build_dataset()
        loader = get_dataloader(ds, batch_size=3, shuffle=False)
        batch = next(iter(loader))

        model = TimeDeltaGRU(
            dataset=ds, embedding_dim=8, hidden_size=6, dropout=0.2
        )
        model.train()
        out = model(**batch)
        self.assertEqual(set(out.keys()), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(out["logit"].shape, (3, 1))
        self.assertEqual(out["y_prob"].shape, (3, 1))
        self.assertTrue(torch.isfinite(out["loss"]))

        out["loss"].backward()
        for name, param in model.named_parameters():
            if param.requires_grad and not name.endswith("_dummy_param"):
                self.assertIsNotNone(param.grad, f"Missing grad for {name}")
                self.assertTrue(
                    torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
                )

        model.eval()
        with torch.no_grad():
            out1 = model(**batch)
            out2 = model(**batch)
        self.assertTrue(torch.allclose(out1["y_prob"], out2["y_prob"]))

    def test_small_optimization_step(self):
        """Verify loss decreases over synthetic optimization steps."""
        torch.manual_seed(7)
        ds = self._build_dataset()
        batch = next(iter(get_dataloader(ds, batch_size=3, shuffle=False)))

        model = TimeDeltaGRU(
            dataset=ds, embedding_dim=8, hidden_size=8, dropout=0.0
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.05)

        model.train()
        losses = []
        for _ in range(10):
            optimizer.zero_grad()
            out = model(**batch)
            out["loss"].backward()
            optimizer.step()
            losses.append(float(out["loss"].item()))

        self.assertLess(losses[-1], losses[0])

    def test_forward_from_embedding(self):
        """Verify forward_from_embedding works directly with embedded tensors."""
        torch.manual_seed(3)
        ds = self._build_dataset()
        model = TimeDeltaGRU(
            dataset=ds, embedding_dim=8, hidden_size=4, dropout=0.0
        )
        model.eval()
        dp_emb = torch.randn(2, 3, 8)
        dp_t = torch.tensor([[10.0, 4.0, 0.0], [5.0, 0.0, 0.0]])
        dp_m = torch.tensor([[True, True, True], [True, False, False]])
        cp_emb = torch.randn(2, 2, 8)
        cp_t = torch.tensor([[24.0, 6.0], [0.0, 0.0]])
        cp_m = torch.tensor([[True, True], [False, False]])
        stat = torch.randn(2, 3)

        out = model.forward_from_embedding(
            dp=(dp_t, dp_emb, dp_m),
            cp=(cp_t, cp_emb, cp_m),
            stat=stat,
            readmission=torch.tensor([[1.0], [0.0]]),
            embed=True,
        )
        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertIn("embed", out)
        self.assertEqual(out["embed"].shape, (2, 5))


if __name__ == "__main__":
    unittest.main()
