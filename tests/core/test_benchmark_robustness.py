# Author: Yuzhe Zhao
# Description: Unit tests for the RQ4 missing-history robustness protocol (BTY-100).

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np
import torch
import yaml
from scipy.stats import kendalltau

from examples import missing_history_robustness
from pyhealth.benchmarks import (
    MISSING_HISTORY_CURVE_RATES,
    MISSING_HISTORY_RATES,
    MISSING_HISTORY_SEEDS,
    MissingHistoryBenchmark,
    Result,
    check_task,
    evaluate_missing_history,
    format_mask_rate_tag,
    historical_feature_keys,
    kendall_tau_b,
    masked_history_batches,
    rank_stability_report,
)
from pyhealth.benchmarks.robustness import _sample_seed
from pyhealth.datasets import PatientSplit, Split, create_sample_dataset, get_dataloader
from pyhealth.models import MLP, RNN, RNN_V2
from pyhealth.processors import (
    DeepNestedFloatsProcessor,
    DeepNestedSequenceProcessor,
    JaggedFeatureProcessor,
    MultiHotProcessor,
    NestedFloatsProcessor,
    NestedMultiHotProcessor,
    NestedSequenceProcessor,
    SequenceProcessor,
    StageNetProcessor,
    StageNetTensorProcessor,
    TemporalTimeseriesProcessor,
    TensorProcessor,
    TimeseriesProcessor,
)
from pyhealth.tasks import YAIBAKIMIMIC4, BaseTask


class TestMaskingPrimitivesAndModalities(unittest.TestCase):
    def test_constants_and_rate_tags(self) -> None:
        self.assertEqual(MISSING_HISTORY_RATES, (0.1, 0.2, 0.3, 0.4, 0.5))
        self.assertEqual(MISSING_HISTORY_CURVE_RATES, (0.0, 0.1, 0.2, 0.3, 0.4, 0.5))
        self.assertEqual(MISSING_HISTORY_SEEDS, (42, 1337, 2024))
        self.assertEqual(format_mask_rate_tag(0.0), "0pct")
        self.assertEqual(format_mask_rate_tag(0.1), "10pct")
        self.assertEqual(format_mask_rate_tag(0.125), "12_5pct")
        self.assertEqual(format_mask_rate_tag(1.0), "100pct")

    def test_backward_compatible_conditions_seed_and_invariance(self) -> None:
        batch = {
            "patient_id": ["p0", "p1"],
            "conditions": torch.tensor(
                [[[2, 3, 0], [4, 5, 6]], [[0, 0, 0], [0, 0, 0]]]
            ),
            "static": torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            "label": torch.tensor([1, 0]),
        }
        masked = next(masked_history_batches([batch], mask_rate=0.4, seed=7))
        # Exact match with legacy _sample_seed generator stream on conditions.
        gen = torch.Generator().manual_seed(_sample_seed(7, "p0"))
        hide = torch.rand(5, generator=gen) < 0.4
        expected = batch["conditions"][0].clone()
        pos = (expected > 0).nonzero(as_tuple=True)
        expected[tuple(p[hide] for p in pos)] = 0
        torch.testing.assert_close(masked["conditions"][0], expected)
        torch.testing.assert_close(masked["conditions"][1], batch["conditions"][1])
        torch.testing.assert_close(masked["static"], batch["static"])
        torch.testing.assert_close(masked["label"], batch["label"])

        # Default 3-arg call on a multi-field SampleDataset masks only conditions.
        ds_multi = create_sample_dataset(
            samples=[
                {
                    "patient_id": "p0",
                    "conditions": [["C1", "C2"]],
                    "procedures": [["P1", "P2"]],
                    "y": 1,
                },
                {
                    "patient_id": "p1",
                    "conditions": [["C3"]],
                    "procedures": [["P3"]],
                    "y": 0,
                },
            ],
            input_schema={
                "conditions": "nested_sequence",
                "procedures": "nested_sequence",
            },
            output_schema={"y": "binary"},
            dataset_name="default_compat_test",
        )
        multi_loader = get_dataloader(ds_multi, batch_size=2)
        clean_multi = next(iter(multi_loader))
        default_masked = next(
            masked_history_batches(multi_loader, mask_rate=1.0, seed=0)
        )
        self.assertEqual(int((default_masked["conditions"] > 0).sum()), 0)
        torch.testing.assert_close(
            default_masked["procedures"], clean_multi["procedures"]
        )
        optin_masked = next(
            masked_history_batches(
                multi_loader,
                mask_rate=1.0,
                seed=0,
                processors=ds_multi.input_processors,
            )
        )
        self.assertEqual(int((optin_masked["conditions"] > 0).sum()), 0)
        self.assertEqual(int((optin_masked["procedures"] > 0).sum()), 0)

    def test_validation_errors(self) -> None:
        valid_b = [{"patient_id": ["p0"], "conditions": torch.tensor([[2, 3]])}]
        with self.assertRaises(TypeError):
            list(masked_history_batches(valid_b, mask_rate=True, seed=0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            list(masked_history_batches(valid_b, mask_rate=-0.1, seed=0))
        with self.assertRaises(ValueError):
            list(masked_history_batches(valid_b, mask_rate=float("nan"), seed=0))
        with self.assertRaises(TypeError):
            list(masked_history_batches(valid_b, mask_rate=0.2, seed=False))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            list(masked_history_batches(valid_b, 0.2, 0, feature_keys="conditions"))  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            list(masked_history_batches(valid_b, 0.2, 0, processors="bad"))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            list(masked_history_batches(valid_b, 0.2, 0, feature_keys=[]))
        with self.assertRaises(KeyError):
            list(masked_history_batches([{"patient_id": ["p0"]}], 0.2, 0))
        with self.assertRaises(KeyError):
            list(masked_history_batches([{"conditions": torch.tensor([[2]])}], 0.2, 0))
        with self.assertRaises(KeyError):
            list(masked_history_batches(valid_b, 0.2, 0, feature_keys=["missing"]))
        with self.assertRaises(ValueError):
            list(
                masked_history_batches(
                    [{"patient_id": ["p0", "p1"], "conditions": torch.tensor([[2]])}],
                    0.2,
                    0,
                )
            )
        with self.assertRaises(ValueError):
            list(
                masked_history_batches(
                    [{"patient_id": ["p0"], "demo": torch.tensor([[1.0]])}],
                    0.2,
                    0,
                    processors={"demo": MultiHotProcessor()},
                )
            )
        with self.assertRaises(TypeError):
            list(
                masked_history_batches(
                    [{"patient_id": ["p0"], "bad": object()}],
                    0.2,
                    0,
                    feature_keys=["bad"],
                )
            )

    def test_historical_feature_keys_selection(self) -> None:
        procs = {
            "seq": SequenceProcessor(),
            "nseq": NestedSequenceProcessor(),
            "dseq": DeepNestedSequenceProcessor(),
            "nmh": NestedMultiHotProcessor(),
            "ts": TimeseriesProcessor(),
            "nf": NestedFloatsProcessor(),
            "dnf": DeepNestedFloatsProcessor(),
            "sn": StageNetProcessor(),
            "snt": StageNetTensorProcessor(),
            "tts": TemporalTimeseriesProcessor(),
            "jag_dyn": JaggedFeatureProcessor(
                levels=[{"ordering": "series", "values": [2]}]
            ),
            "jag_static": JaggedFeatureProcessor(
                levels=[{"ordering": "single", "values": [2]}]
            ),
            "mh_static": MultiHotProcessor(),
            "vec_static": TensorProcessor(),
        }
        self.assertEqual(
            historical_feature_keys(procs),
            (
                "seq",
                "nseq",
                "dseq",
                "nmh",
                "ts",
                "nf",
                "dnf",
                "sn",
                "snt",
                "tts",
                "jag_dyn",
            ),
        )

    def test_all_non_jagged_modalities(self) -> None:
        procs = {
            "dseq": DeepNestedSequenceProcessor(),
            "nmh": NestedMultiHotProcessor(),
            "ts_ind": TimeseriesProcessor(missing_indicators=True),
            "ts_ind_m": TimeseriesProcessor(missing_indicators=True),
            "ts_plain": TimeseriesProcessor(missing_indicators=False),
            "dnf": DeepNestedFloatsProcessor(),
            "sn_code": StageNetProcessor(),
            "sn_val": StageNetTensorProcessor(),
            "tts": TemporalTimeseriesProcessor(),
        }
        batch = {
            "patient_id": ["p0", "p1"],
            "dseq": torch.tensor([[[[2, 3], [0, 0]]], [[[4, 0], [5, 6]]]]),
            "nmh": torch.tensor([[[1.0, 0.0], [0.0, 1.0]], [[0.0, 0.0], [0.0, 0.0]]]),
            "ts_ind": torch.tensor(
                [
                    [[1.5, -0.5, 0.0, 0.0], [2.0, 0.5, 0.0, 0.0]],
                    [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]],
                ]
            ),
            "ts_ind_m": torch.tensor(
                [
                    [
                        [1.5, -0.5, 0.0, 0.0],
                        [2.0, 0.5, 0.0, 1.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ],
                    [
                        [0.5, -1.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.0, 0.0],
                    ],
                ]
            ),
            "ts_ind_m_mask": torch.tensor(
                [[True, True, False], [True, False, False]]
            ),
            "ts_plain": torch.tensor(
                [
                    [[0.0, 0.0], [1.2, -0.4], [0.0, 0.0]],
                    [[0.5, 0.5], [0.0, 0.0], [0.0, 0.0]],
                ]
            ),
            "ts_plain_mask": torch.tensor([[True, True, False], [True, False, False]]),
            "dnf": torch.tensor(
                [[[[1.0, 2.0], [0.0, 0.0]]], [[[0.0, 0.0], [0.0, 0.0]]]]
            ),
            "sn_code": (
                torch.tensor([[0.0, 5.0], [0.0, 2.0]]),
                torch.tensor([[[2, 3], [4, 0]], [[5, 0], [0, 0]]]),
            ),
            "sn_val": (
                torch.tensor([[0.0, 3.0], [0.0, 1.0]]),
                torch.tensor([[[1.0, 2.0], [3.0, 4.0]], [[0.5, 0.5], [0.0, 0.0]]]),
            ),
            "tts": [
                {
                    "value": torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                    "time": torch.tensor([0.0, 1.0]),
                },
                {"value": torch.zeros((0, 2)), "time": torch.zeros((0,))},
            ],
            "vec2d": torch.tensor([[1.0, 0.0, 2.0], [0.0, 0.0, 0.0]]),
            "flag": torch.tensor([[True, False], [False, False]]),
        }
        out = next(
            masked_history_batches(
                [batch],
                mask_rate=1.0,
                seed=3,
                feature_keys=[*procs.keys(), "vec2d", "flag"],
                processors=procs,
            )
        )
        self.assertEqual(int((out["dseq"] > 0).sum()), 0)
        self.assertEqual(float(out["nmh"].abs().sum()), 0.0)
        # Missing-indicator half becomes 1.0 on masked valid steps, 0.0 on padding.
        torch.testing.assert_close(
            out["ts_ind"][0], torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0]])
        )
        torch.testing.assert_close(out["ts_ind"][1], batch["ts_ind"][1])
        torch.testing.assert_close(
            out["ts_ind_m"][0],
            torch.tensor(
                [
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        torch.testing.assert_close(
            out["ts_ind_m"][1],
            torch.tensor(
                [
                    [0.0, 0.0, 1.0, 1.0],
                    [0.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0],
                ]
            ),
        )
        torch.testing.assert_close(out["ts_ind_m_mask"], batch["ts_ind_m_mask"])
        self.assertEqual(float(out["ts_plain"].abs().sum()), 0.0)
        self.assertFalse(bool(out["ts_plain_mask"].any()))
        self.assertEqual(float(out["dnf"].abs().sum()), 0.0)
        torch.testing.assert_close(out["sn_code"][0], batch["sn_code"][0])
        self.assertEqual(int((out["sn_code"][1] > 0).sum()), 0)
        torch.testing.assert_close(out["sn_val"][0], batch["sn_val"][0])
        self.assertEqual(float(out["sn_val"][1].abs().sum()), 0.0)
        self.assertEqual(out["tts"][0]["value"].shape, (0, 2))
        self.assertEqual(out["tts"][0]["time"].shape, (0,))
        self.assertEqual(float(out["vec2d"].abs().sum()), 0.0)
        self.assertFalse(bool(out["flag"].any()))

        # Partial masking with <field>_mask preserves right-padding for RNN.
        visit_samples = [
            {
                "patient_id": "p0",
                "visits": [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                "y": 1,
            },
            {
                "patient_id": "p1",
                "visits": [[2.0, 1.0], [4.0, 3.0], [0.0, 0.0]],
                "y": 0,
            },
        ]
        ds_rnn = create_sample_dataset(
            samples=visit_samples,
            input_schema={"visits": "tensor"},
            output_schema={"y": "binary"},
            dataset_name="rnn_step_mask_test",
        )
        rnn_model = RNN(dataset=ds_rnn, embedding_dim=8, hidden_dim=8)
        raw_rnn_batch = {
            "patient_id": ["p0", "p1"],
            "visits": torch.tensor(
                [
                    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [0.0, 0.0]],
                    [[2.0, 1.0], [4.0, 3.0], [0.0, 0.0], [0.0, 0.0]],
                ]
            ),
            "visits_mask": torch.tensor(
                [[True, True, True, False], [True, True, False, False]]
            ),
            "y": torch.tensor([[1.0], [0.0]]),
        }
        for rate in (0.5, 1.0):
            masked_rnn = next(
                masked_history_batches(
                    [raw_rnn_batch],
                    mask_rate=rate,
                    seed=1,
                    feature_keys=("visits",),
                    processors=ds_rnn.input_processors,
                )
            )
            vmask = masked_rnn["visits_mask"]
            self.assertFalse(bool(((~vmask[:, :-1]) & vmask[:, 1:]).any()))
            rnn_out = rnn_model(**masked_rnn)
            self.assertEqual(rnn_out["y_prob"].shape, (2, 1))
            self.assertTrue(bool(torch.isfinite(rnn_out["loss"])))

        # TimeseriesProcessor(missing_indicators=True) + collated <field>_mask + RNN.
        t0 = datetime(2024, 1, 1, 8, 0, 0)
        ind_samples = [
            {
                "patient_id": "p0",
                "vitals_ind": (
                    [t0 + timedelta(hours=h) for h in range(6)],
                    np.asarray(
                        [[float(h + 1), float(h + 2)] for h in range(6)],
                        dtype=np.float32,
                    ),
                ),
                "y": 1,
            },
            {
                "patient_id": "p1",
                "vitals_ind": (
                    [t0 + timedelta(hours=h) for h in range(3)],
                    np.asarray(
                        [[float(h + 3), float(h + 4)] for h in range(3)],
                        dtype=np.float32,
                    ),
                ),
                "y": 0,
            },
        ]
        ds_ind = create_sample_dataset(
            samples=ind_samples,
            input_schema={
                "vitals_ind": (
                    "timeseries",
                    {
                        "sampling_rate": timedelta(hours=1),
                        "missing_indicators": True,
                    },
                )
            },
            output_schema={"y": "binary"},
            dataset_name="ts_ind_mask_test",
        )
        rnn_ind = RNN(dataset=ds_ind, embedding_dim=8, hidden_dim=8)
        ind_loader = get_dataloader(ds_ind, batch_size=2)
        clean_ind = dict(next(iter(ind_loader)))
        clean_ind["vitals_ind_mask"] = torch.tensor(
            [
                [True, True, True, True, True, True],
                [True, True, True, False, False, False],
            ]
        )
        masked_ind = next(
            masked_history_batches(
                [clean_ind],
                mask_rate=0.5,
                seed=0,
                processors=ds_ind.input_processors,
            )
        )
        torch.testing.assert_close(
            masked_ind["vitals_ind_mask"], clean_ind["vitals_ind_mask"]
        )
        valid_pos = clean_ind["vitals_ind_mask"]
        changed = (masked_ind["vitals_ind"] != clean_ind["vitals_ind"]).any(dim=-1)
        self.assertTrue(bool((changed & valid_pos).any()))
        self.assertTrue(bool((~changed & valid_pos).any()))
        self.assertFalse(bool((changed & ~valid_pos).any()))
        torch.testing.assert_close(
            masked_ind["vitals_ind"][changed],
            torch.tensor([0.0, 0.0, 1.0, 1.0]).expand(int(changed.sum()), 4),
        )
        ind_out = rnn_ind(**masked_ind)
        self.assertEqual(ind_out["y_prob"].shape, (2, 1))
        self.assertTrue(bool(torch.isfinite(ind_out["loss"])))

    def test_jagged_feature_processor_depths_and_yaib_rnn_v2(self) -> None:
        # 2-level nested visits of set codes + 3-level with top single header.
        p_vis = JaggedFeatureProcessor(
            levels=[{"ordering": "set", "tokens": 1}, {"ordering": "sequence"}]
        )
        recs = [
            {"children": [{"tokens": ["A", "B"]}, {"tokens": ["C"]}]},
            {"children": []},
        ]
        p_vis.fit([{"x": r} for r in recs], "x")
        b_vis = p_vis.collate([p_vis.process(r) for r in recs])
        m_vis = next(
            masked_history_batches(
                [{"patient_id": ["p0", "p1"], "x": b_vis}],
                mask_rate=1.0,
                seed=0,
                processors={"x": p_vis},
            )
        )["x"]
        p_vis.validate(m_vis, batched=True)
        self.assertEqual(m_vis[0].numel(), 0)

        p_3lvl = JaggedFeatureProcessor(
            levels=[
                {"ordering": "set", "tokens": 1},
                {"ordering": "sequence", "values": [1]},
                {"ordering": "single", "tokens": 1},
            ]
        )
        r3 = [
            {
                "tokens": ["HDR"],
                "children": [
                    {
                        "values": [[1.0], [2.0]],
                        "children": [{"tokens": ["A", "B"]}, {"tokens": ["C"]}],
                    }
                ],
            }
        ]
        p_3lvl.fit([{"x": x} for x in r3], "x")
        b_3 = p_3lvl.collate([p_3lvl.process(x) for x in r3])
        m_3 = next(
            masked_history_batches(
                [{"patient_id": ["p0"], "x": b_3}],
                mask_rate=1.0,
                seed=0,
                processors={"x": p_3lvl},
            )
        )["x"]
        p_3lvl.validate(m_3, batched=True)
        self.assertEqual(m_3[0].numel(), 0)

        # End-to-end YAIB hourly jagged dynamic + static with RNN_V2.
        dyn_cfg = dict(YAIBAKIMIMIC4.input_schema["dynamic"][1])
        dyn_cfg["levels"] = [{**dyn_cfg["levels"][0], "values": [2]}]
        stat_cfg = dict(YAIBAKIMIMIC4.input_schema["static"][1])
        stat_cfg["levels"] = [{**stat_cfg["levels"][0], "values": [2]}]
        yaib_samples = [
            {
                "patient_id": "p0",
                "dynamic": {
                    "time": [0.0, 1.0, 2.0, 3.0],
                    "values": np.ones((4, 2), dtype=np.float32),
                },
                "static": {"values": [[65.0, 1.0]]},
                "aki": {"time": [0.0, 1.0, 2.0, 3.0], "values": [0, 0, 1, 1]},
            },
            {
                "patient_id": "p1",
                "dynamic": {
                    "time": [0.0, 1.0, 2.0],
                    "values": np.ones((3, 2), dtype=np.float32) * 2.0,
                },
                "static": {"values": [[50.0, 0.0]]},
                "aki": {"time": [0.0, 1.0, 2.0], "values": [0, 1, 0]},
            },
        ]
        ds_yaib = create_sample_dataset(
            samples=yaib_samples,
            input_schema={
                "dynamic": ("jagged", dyn_cfg),
                "static": ("jagged", stat_cfg),
            },
            output_schema=YAIBAKIMIMIC4.output_schema,
            dataset_name="yaib_jagged_test",
        )
        rnn_v2 = RNN_V2(
            dataset=ds_yaib,
            embedding_dim={"dynamic": [{"values": 8}], "static": [{"values": 4}]},
            hidden_dim=8,
            mask="concat",
        )
        loader = get_dataloader(ds_yaib, batch_size=2)
        clean_static = next(iter(loader))["static"]
        masked_b = next(
            masked_history_batches(
                loader,
                mask_rate=0.5,
                seed=0,
                processors=ds_yaib.input_processors,
            )
        )
        # Static jagged single-level feature is untouched; dynamic stays valid.
        for a_t, b_t in zip(masked_b["static"], clean_static):
            torch.testing.assert_close(a_t, b_t)
        ds_yaib.input_processors["dynamic"].validate(
            masked_b["dynamic"], batched=True
        )
        out_v2 = rnn_v2(**masked_b)
        self.assertEqual(out_v2["y_prob"].shape, (7, 1))
        self.assertTrue(bool(torch.isfinite(out_v2["loss"])))


class TestKendallTauAndMissingHistoryReport(unittest.TestCase):
    def test_kendall_tau_b_matches_scipy_and_edge_cases(self) -> None:
        cases = [
            ([0.92, 0.85, 0.78, 0.71], [0.89, 0.80, 0.74, 0.60]),
            ([0.92, 0.85, 0.78, 0.71], [0.60, 0.74, 0.80, 0.89]),
            ([0.90, 0.90, 0.80, 0.70], [0.85, 0.75, 0.75, 0.65]),
            ([0.88, 0.82, 0.82, 0.75, 0.70], [0.70, 0.82, 0.79, 0.75, 0.75]),
        ]
        for a, b in cases:
            expected = float(kendalltau(a, b, variant="b").statistic)
            self.assertAlmostEqual(kendall_tau_b(a, b), expected, places=12)
            m_a = {f"m{i}": v for i, v in enumerate(a)}
            m_b = {f"m{i}": -v for i, v in enumerate(b)}
            self.assertAlmostEqual(
                kendall_tau_b(m_a, m_b, higher_is_better_b=False),
                expected,
                places=12,
            )
        self.assertTrue(math.isnan(kendall_tau_b([0.8], [0.7])))
        self.assertTrue(math.isnan(kendall_tau_b([0.8, 0.8, 0.8], [0.9, 0.7, 0.5])))
        self.assertAlmostEqual(
            kendall_tau_b([0.9, float("nan"), 0.7, 0.5], [0.8, 0.6, 0.6, 0.4]),
            1.0,
        )
        with self.assertRaises(ValueError):
            kendall_tau_b({"a": 1.0}, {"b": 1.0})
        with self.assertRaises(ValueError):
            kendall_tau_b([1.0, 2.0], [1.0])
        with self.assertRaises(TypeError):
            kendall_tau_b("abc", [1.0, 2.0, 3.0])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            kendall_tau_b([True, False], [1.0, 0.0])  # type: ignore[list-item]

    def test_evaluate_missing_history_and_rank_stability(self) -> None:
        class _StubTrainer:
            def evaluate(self, loader: Any) -> dict[str, float]:
                batches = list(loader)
                kept = sum(int((b["conditions"] > 0).sum()) for b in batches)
                acc = kept / 4.0
                return {"roc_auc": 0.5 + 0.4 * acc, "brier_score": 0.3 - 0.2 * acc}

        batches = [
            {"patient_id": ["p0"], "conditions": torch.tensor([[[2, 3, 4, 5]]])}
        ]
        rep = evaluate_missing_history(
            _StubTrainer(), batches, mask_rates=(0.5, 1.0), seed=0
        )
        rep_iter = evaluate_missing_history(
            _StubTrainer(), iter(batches), mask_rates=(0.5, 1.0), seed=0
        )
        self.assertEqual(rep_iter.scores_by_rate, rep.scores_by_rate)
        self.assertAlmostEqual(rep.clean_scores["roc_auc"], 0.9)
        self.assertAlmostEqual(rep.scores_by_rate["100pct"]["roc_auc"], 0.5)
        self.assertGreater(rep.mean_drop["roc_auc"], 0.0)
        self.assertGreater(rep.mean_drop["brier_score"], 0.0)
        d = rep.to_dict()
        self.assertEqual(d["feature_keys"], ["conditions"])
        with self.assertRaises(TypeError):
            evaluate_missing_history(
                _StubTrainer(), batches, batch_size=True  # type: ignore[arg-type]
            )
        with self.assertRaises(ValueError):
            evaluate_missing_history(_StubTrainer(), batches, batch_size=0)
        with self.assertRaises(ValueError):
            evaluate_missing_history(_StubTrainer(), batches, mask_rates=[])
        with self.assertRaises(ValueError):
            evaluate_missing_history(_StubTrainer(), batches, mask_rates=[0.2, 0.2])

        r_fast_drop = Result(
            "success",
            {
                "roc_auc": {"mean": 0.92, "std": 0.01},
                "roc_auc__mask_50pct": {"mean": 0.68, "std": 0.02},
                "roc_auc__corrupted_mean": {"mean": 0.68, "std": 0.02},
                "roc_auc__au_missing_curve": {"mean": 0.80, "std": 0.01},
                "roc_auc__mean_drop": {"mean": 0.24, "std": 0.02},
            },
            {},
        )
        r_robust = {
            "metrics": {
                "roc_auc": {"mean": 0.88, "std": 0.01},
                "roc_auc__mask_50pct": {"mean": 0.84, "std": 0.01},
                "roc_auc__corrupted_mean": {"mean": 0.84, "std": 0.01},
                "roc_auc__au_missing_curve": {"mean": 0.86, "std": 0.01},
                "roc_auc__mean_drop": {"mean": 0.04, "std": 0.01},
            }
        }
        stab = rank_stability_report(
            {"m_fragile": r_fast_drop, "m_robust": r_robust, "m_rep": rep},
            metric="roc_auc",
            mask_rates=(0.5,),
        )
        self.assertEqual(stab["ranks"]["clean"]["m_fragile"], 1.0)
        self.assertIn(
            ["m_fragile", "m_robust"],
            stab["vs_clean"]["mask_50pct"]["inverted_pairs"],
        )
        with self.assertRaises(TypeError):
            rank_stability_report({"a": 123}, mask_rates=(0.5,))  # type: ignore[dict-item]


SYN_BENCH_CFG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "visit_id"
      - "conditions"
      - "demographics"
      - "label"
"""


class _SyntheticBenchTask(BaseTask):
    def __init__(self) -> None:
        self.task_name = "syn_missing_hist"
        self.input_schema = {
            "conditions": "nested_sequence",
            "demographics": "multi_hot",
        }
        self.output_schema = {"label": "binary"}
        super().__init__()

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        evs = patient.get_events("events")
        if not evs:
            return []
        return [
            {
                "patient_id": patient.patient_id,
                "conditions": [str(e["conditions"]).split("|") for e in evs],
                "demographics": str(evs[0]["demographics"]).split("|"),
                "label": int(evs[-1]["label"]),
            }
        ]


class _OutsideTrainerMLP(MLP):
    fit_outside_trainer = True

    def __init__(self, dataset: Any, **kwargs: Any) -> None:
        super().__init__(dataset=dataset, **kwargs)
        self.was_fit = False

    def fit(self, train_loader: Any, val_loader: Any) -> None:
        _ = (list(train_loader), list(val_loader))
        self.was_fit = True


class _BrokenModel(MLP):
    def __init__(self, dataset: Any, **kwargs: Any) -> None:
        raise RuntimeError("intentional model init failure")


class _TwoWaySplit(Split):
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def to_dict(self) -> dict[str, Any]:
        return {"type": "two_way", "seed": self.seed}

    def split_indices(
        self, patient_to_index: dict[Any, list[int]]
    ) -> tuple[np.ndarray, ...]:
        pids = sorted(patient_to_index)
        mid = max(1, len(pids) // 2)
        a = [i for p in pids[:mid] for i in patient_to_index[p]]
        b = [i for p in pids[mid:] for i in patient_to_index[p]]
        return (np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64))


def _write_bench_csv(root: Path, n_patients: int = 36) -> None:
    root.mkdir(parents=True, exist_ok=True)
    rows = ["patient_id,timestamp,visit_id,conditions,demographics,label"]
    for i in range(n_patients):
        pid = f"pt_{i:03d}"
        y = int(i % 2 == 0)
        demo = "SEX_F|AGE_HI" if y else "SEX_M|AGE_LO"
        c0 = f"DX_RISK|DX_UNIQ_{pid}" if y else f"DX_SAFE|DX_UNIQ_{pid}"
        c1 = "DX_RISK|DX_FOLLOW" if y else "DX_SAFE|DX_FOLLOW"
        rows.append(f"{pid},2024-01-01 08:00:00,{pid}_v0,{c0},{demo},{y}")
        rows.append(f"{pid},2024-01-05 08:00:00,{pid}_v1,{c1},{demo},{y}")
    (root / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(SYN_BENCH_CFG, encoding="utf-8")


class TestMissingHistoryBenchmark(unittest.TestCase):
    def test_benchmark_validation_errors(self) -> None:
        base_task = {
            "task": {"id": "t"},
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
            },
            "models": [{"id": "m", "version": "v1"}],
        }
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark({}, [base_task], save_artifacts="no")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark({}, [{**base_task, "split": {"target": 123}}])
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "split": {
                            "target": "pyhealth.models.MLP",
                            "params": {"seeds": [1]},
                        },
                    }
                ],
            )
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "split": {
                            "target": "pyhealth.datasets.PatientSplit",
                            "params": {"seeds": "42"},
                        },
                    }
                ],
            )
        with self.assertRaises(ValueError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "split": {
                            "target": "pyhealth.datasets.PatientSplit",
                            "params": {"seeds": []},
                        },
                    }
                ],
            )
        with self.assertRaises(ValueError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "split": {
                            "target": "pyhealth.datasets.PatientSplit",
                            "params": {"seeds": [7, 7]},
                        },
                    }
                ],
            )
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "task": {"id": "t", "missing_history_fields": "conditions"},
                    }
                ],
            )
        with self.assertRaises(TypeError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "task": {"id": "t", "missing_history_fields": [123]},
                    }
                ],
            )
        with self.assertRaises(ValueError):
            MissingHistoryBenchmark(
                {},
                [
                    {
                        **base_task,
                        "task": {"id": "t", "missing_history_fields": []},
                    }
                ],
            )

    def test_end_to_end_caching_artifacts_leakage_and_isolation(self) -> None:
        mod = _SyntheticBenchTask.__module__
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            data_dir = tmp_p / "data"
            cache_dir = tmp_p / "cache"
            out_dir = tmp_p / "out"
            _write_bench_csv(data_dir, n_patients=36)

            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "input_dir": str(tmp_p),
                    "cache_dir": str(cache_dir),
                    "output_dir": str(out_dir),
                },
                "dev": False,
            }
            task_cfg: dict[str, Any] = {
                "task": {
                    "id": "syn_outcome",
                    "dataset_id": "syn_ds",
                    "target": f"{mod}._SyntheticBenchTask",
                    "params": {},
                    "dataset": {
                        "target": "pyhealth.datasets.BaseDataset",
                        "root": "data",
                        "tables": ["events"],
                        "dataset_name": "SynMissingHist",
                        "config_path": str(data_dir / "config.yaml"),
                        "num_workers": 1,
                    },
                },
                "split": {
                    "target": "pyhealth.datasets.PatientSplit",
                    "params": {"ratios": [0.7, 0.15, 0.15], "seeds": [42, 1337]},
                },
                "training": {
                    "batch_size": 12,
                    "epochs": 2,
                    "metrics": ["roc_auc", "pr_auc", "accuracy"],
                    "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 1e-2}},
                    "trainer": {"monitor": None, "load_best_model_at_last": False},
                },
                "models": [
                    {
                        "id": "mlp",
                        "version": "v1",
                        "target": "pyhealth.models.MLP",
                        "params": {"embedding_dim": 8, "hidden_dim": 8},
                    },
                    {
                        "id": "outside_mlp",
                        "version": "v1",
                        "target": f"{mod}._OutsideTrainerMLP",
                        "params": {"embedding_dim": 8, "hidden_dim": 8},
                    },
                    {
                        "id": "broken",
                        "version": "v1",
                        "target": f"{mod}._BrokenModel",
                        "params": {},
                    },
                ],
            }
            bench = MissingHistoryBenchmark(
                env=env, tasks=[task_cfg], mask_rates=(0.2, 0.5), save_artifacts=False
            )
            self.assertEqual(bench.name, "missing_history")
            res = bench.run()
            by_m = {ev.params["model_id"]: r for ev, r in res.items()}
            self.assertEqual(by_m["mlp"].status, "success")
            self.assertEqual(by_m["outside_mlp"].status, "success")
            self.assertEqual(by_m["broken"].status, "failed")

            res_file = out_dir / "syn_ds" / "syn_outcome" / "mlp" / "result.json"
            stab_file = out_dir / "syn_ds" / "syn_outcome" / "rank_stability.json"
            self.assertTrue(res_file.is_file())
            self.assertTrue(stab_file.is_file())
            self.assertFalse((res_file.parent / "seed42" / "split.json").exists())
            raw_txt = res_file.read_text(encoding="utf-8")
            self.assertNotIn("pt_", raw_txt)
            self.assertNotIn("patient_id", raw_txt)
            self.assertEqual(by_m["mlp"].metadata["feature_keys"], ["conditions"])
            self.assertEqual(by_m["mlp"].metadata["corruption_seed_offset"], 0)
            self.assertIsNone(by_m["mlp"].metadata["missing_history_fields"])

            # Cache hit on matching metadata; miss when offset/fields/seeds/rates vary.
            ev_mlp = next(
                ev for ev in bench.run_configs if ev.params["model_id"] == "mlp"
            )
            self.assertIsNotNone(bench.saved(ev_mlp, out_dir))
            task_diff_seeds = {
                **task_cfg,
                "split": {
                    "target": "pyhealth.datasets.PatientSplit",
                    "params": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
                },
            }
            bench_diff_seeds = MissingHistoryBenchmark(
                env=env, tasks=[task_diff_seeds], mask_rates=(0.2, 0.5)
            )
            self.assertIsNone(bench_diff_seeds.saved(ev_mlp, out_dir))
            bench_diff_offset = MissingHistoryBenchmark(
                env=env,
                tasks=[task_cfg],
                mask_rates=(0.2, 0.5),
                corruption_seed_offset=7,
            )
            self.assertIsNone(bench_diff_offset.saved(ev_mlp, out_dir))
            task_diff_fields = {
                **task_cfg,
                "task": {
                    **task_cfg["task"],
                    "missing_history_fields": ["conditions"],
                },
            }
            bench_diff_fields = MissingHistoryBenchmark(
                env=env, tasks=[task_diff_fields], mask_rates=(0.2, 0.5)
            )
            self.assertIsNone(bench_diff_fields.saved(ev_mlp, out_dir))
            inc_fields = bench_diff_fields.evaluate([ev_mlp], cache_dir, out_dir)
            self.assertEqual(inc_fields[ev_mlp].status, "success")
            self.assertIsNotNone(bench_diff_fields.saved(ev_mlp, out_dir))
            bench_diff_rates = MissingHistoryBenchmark(
                env=env, tasks=[task_cfg], mask_rates=(0.1, 0.5), save_artifacts=True
            )
            self.assertIsNone(bench_diff_rates.saved(ev_mlp, out_dir))
            inc = bench_diff_rates.evaluate([ev_mlp], cache_dir, out_dir)
            self.assertEqual(inc[ev_mlp].status, "success")
            self.assertTrue((res_file.parent / "seed42" / "split.json").is_file())

            # Verify train-only processor fitting & zero patient overlap.
            ds = bench._load_dataset(task_cfg, cache_dir)
            leak_rep = check_task(
                ds,
                _SyntheticBenchTask(),
                PatientSplit(ratios=[0.7, 0.15, 0.15], seed=42),
            )
            checked = [
                f.status for f in leak_rep.findings if f.check != "future_inputs"
            ]
            self.assertTrue(checked and all(s == "pass" for s in checked))

            # Non-3-way split raises ValueError inside _evaluate_one.
            bad_task = {
                **task_cfg,
                "task": {**task_cfg["task"], "dataset_id": None},
                "split": {"target": f"{mod}._TwoWaySplit", "params": {"seeds": [42]}},
                "models": [task_cfg["models"][0]],
            }
            bad_bench = MissingHistoryBenchmark(
                env={**env, "dev": True}, tasks=[bad_task]
            )
            bad_res = bad_bench.run()
            self.assertEqual(next(iter(bad_res.values())).status, "failed")

    def test_cli_synthetic_and_task_yaml_end_to_end(self) -> None:
        mod = _SyntheticBenchTask.__module__
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            syn_out = tmp_p / "cli_syn_out"
            syn_summary = tmp_p / "syn_summary.txt"
            argv_syn = [
                "missing_history_robustness.py",
                "--suite",
                "synthetic",
                "--n-patients",
                "40",
                "--epochs",
                "1",
                "--seeds",
                "42",
                "--mask-rates",
                "0.2",
                "0.5",
                "--output-dir",
                str(syn_out),
                "--summary-out",
                str(syn_summary),
            ]
            with patch.object(sys, "argv", argv_syn):
                missing_history_robustness.main()
            task_dir = (
                syn_out / "synthetic_missing_history" / "multimodal_missing_history"
            )
            self.assertTrue((task_dir / "mlp" / "result.json").is_file())
            self.assertTrue((task_dir / "rank_stability.json").is_file())
            self.assertFalse((task_dir / "mlp" / "seed42" / "split.json").exists())
            self.assertIn(
                "Kendall tau-b vs clean",
                syn_summary.read_text(encoding="utf-8"),
            )

            # Exercise --task-yaml + --env CLI path as well.
            data_dir = tmp_p / "yaml_data"
            _write_bench_csv(data_dir, n_patients=36)
            task_yaml = tmp_p / "task.yaml"
            env_yaml = tmp_p / "env.yaml"
            yaml_out = tmp_p / "cli_yaml_out"
            yaml_summary = tmp_p / "yaml_summary.txt"
            task_yaml.write_text(
                yaml.safe_dump(
                    {
                        "task": {
                            "id": "yaml_outcome",
                            "dataset_id": "yaml_ds",
                            "target": f"{mod}._SyntheticBenchTask",
                            "params": {},
                            "dataset": {
                                "target": "pyhealth.datasets.BaseDataset",
                                "root": "yaml_data",
                                "tables": ["events"],
                                "dataset_name": "YamlMissingHist",
                                "config_path": str(data_dir / "config.yaml"),
                                "num_workers": 1,
                            },
                        },
                        "split": {
                            "target": "pyhealth.datasets.PatientSplit",
                            "params": {"ratios": [0.7, 0.15, 0.15], "seeds": [42]},
                        },
                        "training": {
                            "batch_size": 12,
                            "epochs": 1,
                            "metrics": ["roc_auc", "accuracy"],
                            "optimizer": {
                                "target": "torch.optim.Adam",
                                "params": {"lr": 1e-2},
                            },
                            "trainer": {
                                "monitor": None,
                                "load_best_model_at_last": False,
                            },
                        },
                        "models": [
                            {
                                "id": "mlp_a",
                                "version": "v1",
                                "target": "pyhealth.models.MLP",
                                "params": {"embedding_dim": 8, "hidden_dim": 8},
                            },
                            {
                                "id": "mlp_b",
                                "version": "v1",
                                "target": "pyhealth.models.MLP",
                                "params": {"embedding_dim": 12, "hidden_dim": 12},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            env_yaml.write_text(
                yaml.safe_dump({"paths": {"input_dir": str(tmp_p)}, "dev": False}),
                encoding="utf-8",
            )
            argv_yaml = [
                "missing_history_robustness.py",
                "--task-yaml",
                str(task_yaml),
                "--env",
                str(env_yaml),
                "--mask-rates",
                "0.25",
                "--output-dir",
                str(yaml_out),
                "--summary-out",
                str(yaml_summary),
            ]
            with patch.object(sys, "argv", argv_yaml):
                missing_history_robustness.main()
            yaml_stab = yaml_out / "yaml_ds" / "yaml_outcome" / "rank_stability.json"
            self.assertTrue(yaml_stab.is_file())
            yaml_txt = yaml_summary.read_text(encoding="utf-8")
            self.assertIn("yaml_ds/yaml_outcome", yaml_txt)
            self.assertIn("seeds=[42], epochs=1", yaml_txt)
            self.assertNotIn("smoke test", yaml_txt)

            # Smoke-test note appears on mimic3_demo summary headers.
            loaded_yaml = yaml.safe_load(task_yaml.read_text(encoding="utf-8"))
            demo_cfg = {
                **loaded_yaml,
                "task": {
                    **loaded_yaml["task"],
                    "dataset_id": "mimic3_demo",
                    "id": "readmission_mimic3",
                },
            }
            demo_bench = MissingHistoryBenchmark(
                env={"paths": {"input_dir": str(tmp_p)}, "dev": False},
                tasks=[demo_cfg],
                mask_rates=(0.25,),
            )
            demo_res = {
                ev: Result(status="failed", metrics={}, metadata={"error": "skip"})
                for ev in demo_bench.run_configs
            }
            demo_txt = missing_history_robustness.render_summary(
                demo_bench, demo_res, yaml_out, "header"
            )
            self.assertIn(
                "Task: mimic3_demo/readmission_mimic3 (primary metric: roc_auc) "
                "[smoke test: 2 test patients/seed]",
                demo_txt,
            )


if __name__ == "__main__":
    unittest.main()
