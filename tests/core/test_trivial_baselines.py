"""Comprehensive tests for RQ4 trivial baseline models (BTY-97)."""

from __future__ import annotations

import doctest
import math
import tempfile
import unittest
from pathlib import Path
from typing import Any

import numpy as np
import torch

from pyhealth.benchmarks import (
    CountBaseline,
    DemographicsBaseline,
    ModelBenchmark,
    SequenceLengthBaseline,
    TimeSinceAdmissionBaseline,
)
from pyhealth.benchmarks import trivial_baselines as tb_module
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.processors import Records
from pyhealth.trainer import Trainer


def _make_jagged_timeseries_dataset(
    per_step: bool = True,
    regression: bool = False,
    n_samples: int = 24,
    extra_future_for_first: bool = False,
):
    """Creates a synthetic YAIB-like dataset with static + dynamic jagged fields."""
    samples: list[dict[str, Any]] = []
    for idx in range(n_samples):
        n_hours = 2 + (idx % 6)
        age = float(40 + 4 * (idx % 10))
        sex = float(idx % 2)
        dyn_vals = [
            [float(h), float("nan") if h % 2 == 1 else float(idx % 5)]
            for h in range(n_hours)
        ]
        dyn_times = [float(h) for h in range(n_hours)]
        if extra_future_for_first and idx == 0:
            # Append future dynamic measurements strictly after all label hours.
            dyn_vals.extend([[99.0, 99.0], [100.0, 100.0], [101.0, 101.0]])
            dyn_times.extend([10.0, 11.0, 12.0])

        static_vals = [[age, float("nan") if idx % 3 == 0 else sex]]
        if per_step:
            label_hours = [float(h) for h in range(n_hours)]
            if regression:
                lbl_vals = [[float(n_hours - h)] for h in range(n_hours)]
            else:
                lbl_vals = [[1.0 if h >= 3 else 0.0] for h in range(n_hours)]
            label: Any = Records(values=lbl_vals, time=label_hours)
        elif regression:
            label = float(n_hours)
        else:
            label = 1 if n_hours <= 3 else 0
        samples.append(
            {
                "patient_id": f"p{idx}",
                "dynamic": Records(values=dyn_vals, time=dyn_times),
                "static": Records(values=static_vals),
                "label": label,
            }
        )
    input_schema: dict[str, Any] = {
        "dynamic": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "series",
                        "values": [2],
                        "impute": [{"method": "zero"}],
                        "missing_indicator": True,
                    }
                ]
            },
        ),
        "static": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "single",
                        "values": [2],
                        "impute": [{"method": "zero"}],
                        "missing_indicator": True,
                    }
                ]
            },
        ),
    }
    if per_step:
        out_kind = "timeseries_regression" if regression else "timeseries_binary"
        output_schema: dict[str, Any] = {
            "label": (out_kind, {"timeline": ("dynamic",)})
        }
    else:
        output_schema = {"label": "regression" if regression else "binary"}
    return create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name="synthetic_yaib_trivial",
    )


def _make_nested_code_dataset():
    samples = []
    for idx in range(20):
        n_visits = 1 + (idx % 4)
        visits = [
            [f"c{(idx + v + k) % 8}" for k in range(1 + v)] for v in range(n_visits)
        ]
        samples.append(
            {
                "patient_id": f"p{idx}",
                "conditions": visits,
                "demographics": [float(30 + idx), float(idx % 2)],
                "label": 1 if n_visits >= 3 else 0,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "nested_sequence", "demographics": "tensor"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_nested_trivial",
    )


def _make_nested_per_step_series_dataset():
    """Two-level jagged series (visits with timestamps -> child code tokens)."""
    samples = []
    for idx in range(6):
        # Visit times [0.0, 2.0, 5.0] with 1, 2, 3 child tokens respectively.
        visits = Records(
            children=[
                Records(tokens=[f"t{idx}_0"]),
                Records(tokens=[f"t{idx}_1", f"t{idx}_2"]),
                Records(tokens=[f"t{idx}_3", f"t{idx}_4", f"t{idx}_5"]),
            ],
            time=[0.0, 2.0, 5.0],
        )
        labels = Records(
            values=[[0.0], [1.0], [1.0]],
            time=[1.0, 2.0, 6.0],
        )
        samples.append({"patient_id": f"p{idx}", "visits": visits, "label": labels})
    input_schema = {
        "visits": (
            "jagged",
            {
                "levels": [
                    {"ordering": "set", "tokens": 1},
                    {"ordering": "series"},
                ]
            },
        )
    }
    output_schema = {"label": ("timeseries_binary", {"timeline": ("visits",)})}
    return create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name="synthetic_nested_series",
    )


def _make_physionet_style_dataset():
    """PhysioNet2019Sepsis-style sample-level padded tensor dataset with NaNs."""
    samples = []
    lengths = [2, 4, 3, 5, 1, 4]
    for idx, seq_len in enumerate(lengths):
        x = np.full((6, 3), np.nan, dtype=np.float32)
        # Fill seq_len hours with 2 finite measurements per hour (leaving col 2 NaN).
        x[:seq_len, :2] = float(idx + 1)
        x_time = np.full(6, np.nan, dtype=np.float32)
        x_time[:seq_len] = np.arange(1, seq_len + 1, dtype=np.float32) * 2.0
        samples.append(
            {
                "patient_id": f"p{idx}",
                "seq_length": seq_len,
                "x": x,
                "x_time": x_time,
                "sepsis": 1 if seq_len <= 2 else 0,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={"x": "tensor", "x_time": "tensor"},
        output_schema={"sepsis": "binary"},
        dataset_name="synthetic_p19_trivial",
    )


class TestTrivialBaselines(unittest.TestCase):
    def test_doctests_pass(self):
        res = doctest.testmod(tb_module)
        self.assertEqual(res.failed, 0)
        self.assertGreater(res.attempted, 0)

    def test_all_four_baselines_sample_level_values_and_masks(self):
        ds = _make_jagged_timeseries_dataset(per_step=False, n_samples=12)
        loader = get_dataloader(ds, batch_size=6, shuffle=False)
        batch = next(iter(loader))

        m_len = SequenceLengthBaseline(dataset=ds, standardize=False)
        m_visits = CountBaseline(
            dataset=ds, count_mode="visits", standardize=False, log1p=False
        )
        m_codes = CountBaseline(
            dataset=ds, count_mode="codes", standardize=False, log1p=False
        )
        m_time = TimeSinceAdmissionBaseline(dataset=ds, standardize=False)
        m_demo_mask = DemographicsBaseline(
            dataset=ds, include_mask=True, standardize=False
        )
        m_demo_nomask = DemographicsBaseline(
            dataset=ds, include_mask=False, standardize=False
        )

        # idx=0..5 have n_hours=[2, 3, 4, 5, 6, 7]; last hour = n_hours - 1.
        self.assertEqual(
            m_len(**batch, embed=True)["embed"][:, 0].tolist(),
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        self.assertEqual(
            m_visits(**batch, embed=True)["embed"][:, 0].tolist(),
            [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        )
        # Observed measurements: even hours have 2 observed, odd hours have 1 observed.
        expected_obs = [
            float(sum(2 if h % 2 == 0 else 1 for h in range(2 + (i % 6))))
            for i in range(6)
        ]
        self.assertEqual(
            m_codes(**batch, embed=True)["embed"][:, 0].tolist(), expected_obs
        )
        self.assertEqual(
            m_time(**batch, embed=True)["embed"][:, 0].tolist(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )

        # Demographics with mask: [age, sex_imputed, age_missing(0), sex_missing(1 if idx%3==0)]
        demo_m = m_demo_mask(**batch, embed=True)["embed"]
        demo_nm = m_demo_nomask(**batch, embed=True)["embed"]
        self.assertEqual(demo_m.shape, (6, 4))
        self.assertEqual(demo_nm.shape, (6, 2))
        # Row 0 (idx=0): age=40, sex=NaN->0.0, mask=[0.0, 1.0]
        self.assertEqual(demo_m[0].tolist(), [40.0, 0.0, 0.0, 1.0])
        # Row 1 (idx=1): age=44, sex=1.0, mask=[0.0, 0.0]
        self.assertEqual(demo_m[1].tolist(), [44.0, 1.0, 0.0, 0.0])
        self.assertEqual(demo_nm[1].tolist(), [44.0, 1.0])

        for model in (m_len, m_visits, m_codes, m_time, m_demo_mask, m_demo_nomask):
            out = model(**batch)
            self.assertEqual(out["logit"].shape, (6, 1))
            self.assertTrue(torch.isfinite(out["loss"]).item())

    def test_per_step_strict_causality_values_and_future_invariance(self):
        ds_clean = _make_jagged_timeseries_dataset(
            per_step=True, n_samples=12, extra_future_for_first=False
        )
        ds_future = _make_jagged_timeseries_dataset(
            per_step=True, n_samples=12, extra_future_for_first=True
        )
        b_clean = next(iter(get_dataloader(ds_clean, batch_size=4, shuffle=False)))
        b_future = next(iter(get_dataloader(ds_future, batch_size=4, shuffle=False)))

        m_len = SequenceLengthBaseline(dataset=ds_clean, standardize=False)
        m_visits = CountBaseline(
            dataset=ds_clean, count_mode="visits", standardize=False, log1p=False
        )
        m_codes = CountBaseline(
            dataset=ds_clean, count_mode="codes", standardize=False, log1p=False
        )
        m_time = TimeSinceAdmissionBaseline(dataset=ds_clean, standardize=False)
        m_demo = DemographicsBaseline(dataset=ds_clean, standardize=False)

        # Sample 0 has hours [0, 1], sample 1 has hours [0, 1, 2].
        self.assertEqual(
            m_len(**b_clean, embed=True)["embed"][:5, 0].tolist(),
            [1.0, 2.0, 1.0, 2.0, 3.0],
        )
        self.assertEqual(
            m_visits(**b_clean, embed=True)["embed"][:5, 0].tolist(),
            [1.0, 2.0, 1.0, 2.0, 3.0],
        )
        self.assertEqual(
            m_codes(**b_clean, embed=True)["embed"][:5, 0].tolist(),
            [2.0, 3.0, 2.0, 3.0, 5.0],
        )
        self.assertEqual(
            m_time(**b_clean, embed=True)["embed"][:5, 0].tolist(),
            [0.0, 1.0, 0.0, 1.0, 2.0],
        )
        # Demographics broadcast for sample 0 (2 steps) and sample 1 (3 steps).
        demo_emb = m_demo(**b_clean, embed=True)["embed"]
        self.assertEqual(demo_emb[0].tolist(), [40.0, 0.0, 0.0, 1.0])
        self.assertEqual(demo_emb[1].tolist(), [40.0, 0.0, 0.0, 1.0])
        self.assertEqual(demo_emb[2].tolist(), [44.0, 1.0, 0.0, 0.0])

        # Appending future hours [10, 11, 12] to sample 0 must NOT alter outputs at hours [0, 1].
        for model in (m_len, m_visits, m_codes, m_time, m_demo):
            out_clean = model(**b_clean, embed=True)
            out_future = model(**b_future, embed=True)
            torch.testing.assert_close(out_clean["embed"][:2], out_future["embed"][:2])
            torch.testing.assert_close(out_clean["logit"][:2], out_future["logit"][:2])

        # Also verify end-to-end Trainer on timeseries_regression.
        ds_reg = _make_jagged_timeseries_dataset(
            per_step=True, regression=True, n_samples=12
        )
        reg_loader = get_dataloader(ds_reg, batch_size=6, shuffle=False)
        reg_model = TimeSinceAdmissionBaseline(dataset=ds_reg)
        trainer = Trainer(
            model=reg_model, metrics=["mae"], device="cpu", enable_logging=False
        )
        trainer.train(train_dataloader=reg_loader, epochs=2)
        scores = trainer.evaluate(reg_loader)
        self.assertIn("mae", scores)
        self.assertTrue(math.isfinite(scores["mae"]))

    def test_per_step_nested_series_causal_counts(self):
        ds = _make_nested_per_step_series_dataset()
        batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        m_visits = CountBaseline(
            dataset=ds, count_mode="visits", standardize=False, log1p=False
        )
        m_codes = CountBaseline(
            dataset=ds, count_mode="codes", standardize=False, log1p=False
        )
        # Visits at times [0, 2, 5] with [1, 2, 3] codes; labels at times [1, 2, 6].
        # Causal visits <= [1, 2, 6]: [1, 2, 3]; causal codes: [1, 3, 6].
        self.assertEqual(
            m_visits(**batch, embed=True)["embed"][:3, 0].tolist(), [1.0, 2.0, 3.0]
        )
        self.assertEqual(
            m_codes(**batch, embed=True)["embed"][:3, 0].tolist(), [1.0, 3.0, 6.0]
        )

    def test_per_step_rejects_non_timeline_and_untimestamped_fields(self):
        ds = _make_jagged_timeseries_dataset(per_step=True, n_samples=8)
        # Static is not on label_processor.timeline -> must raise ValueError.
        with self.assertRaisesRegex(ValueError, "timeline"):
            SequenceLengthBaseline(dataset=ds, feature_key="static")
        with self.assertRaisesRegex(ValueError, "timeline"):
            CountBaseline(dataset=ds, feature_key="static")
        # Dynamic is on timeline -> DemographicsBaseline must reject it on per-step tasks.
        with self.assertRaisesRegex(ValueError, "off-timeline"):
            DemographicsBaseline(dataset=ds, feature_keys=("dynamic",))

        # Dataset whose timeline field is a sequence without timestamps -> must raise!
        no_time_samples = [
            {
                "patient_id": f"p{i}",
                "events": Records(tokens=["a", "b"]),
                "label": Records(values=[[float(i % 2)], [1.0]], time=[0.0, 1.0]),
            }
            for i in range(4)
        ]
        ds_notime = create_sample_dataset(
            samples=no_time_samples,
            input_schema={
                "events": ("jagged", {"levels": [{"ordering": "sequence", "tokens": 1}]})
            },
            output_schema={
                "label": ("timeseries_binary", {"timeline": ("events",)})
            },
        )
        with self.assertRaisesRegex(ValueError, "series"):
            SequenceLengthBaseline(dataset=ds_notime)
        with self.assertRaisesRegex(ValueError, "series"):
            CountBaseline(dataset=ds_notime)

    def test_train_only_standardization_uses_only_train_split_stats(self):
        train_ds = create_sample_dataset(
            samples=[
                {"patient_id": "tr0", "conditions": ["a"], "label": 0},
                {"patient_id": "tr1", "conditions": ["a", "b"], "label": 0},
                {"patient_id": "tr2", "conditions": ["a", "b", "c"], "label": 1},
            ],
            input_schema={"conditions": "sequence"},
            output_schema={"label": "binary"},
        )
        test_ds = create_sample_dataset(
            samples=[
                {"patient_id": "te0", "conditions": ["a"] * 10, "label": 1},
                {"patient_id": "te1", "conditions": ["a"] * 20, "label": 0},
            ],
            input_schema={"conditions": "sequence"},
            output_schema={"label": "binary"},
            input_processors=train_ds.input_processors,
            output_processors=train_ds.output_processors,
        )
        model = SequenceLengthBaseline(dataset=train_ds, standardize=True)
        expected_mean = 2.0
        expected_std = math.sqrt(2.0 / 3.0)
        self.assertAlmostEqual(float(model.feature_mean.item()), expected_mean, places=6)
        self.assertAlmostEqual(float(model.feature_std.item()), expected_std, places=6)

        test_batch = next(iter(get_dataloader(test_ds, batch_size=2, shuffle=False)))
        emb = model(**test_batch, embed=True)["embed"][:, 0].tolist()
        # Buffers must remain frozen at training statistics after evaluating on test_ds.
        self.assertAlmostEqual(float(model.feature_mean.item()), expected_mean, places=6)
        self.assertAlmostEqual(float(model.feature_std.item()), expected_std, places=6)
        self.assertAlmostEqual(emb[0], (10.0 - expected_mean) / expected_std, places=5)
        self.assertAlmostEqual(emb[1], (20.0 - expected_mean) / expected_std, places=5)

    def test_physionet_style_tensors_and_nan_timestamps(self):
        ds = _make_physionet_style_dataset()
        batch = next(iter(get_dataloader(ds, batch_size=6, shuffle=False)))

        m_len_meta = SequenceLengthBaseline(dataset=ds, standardize=False)
        m_len_tensor = SequenceLengthBaseline(
            dataset=ds, feature_key="x", length_key=None, standardize=False
        )
        m_visits = CountBaseline(
            dataset=ds, feature_key="x", count_mode="visits", standardize=False, log1p=False
        )
        m_codes = CountBaseline(
            dataset=ds, feature_key="x", count_mode="codes", standardize=False, log1p=False
        )
        m_time = TimeSinceAdmissionBaseline(dataset=ds, standardize=False)

        expected_lens = [2.0, 4.0, 3.0, 5.0, 1.0, 4.0]
        self.assertEqual(
            m_len_meta(**batch, embed=True)["embed"][:, 0].tolist(), expected_lens
        )
        self.assertEqual(
            m_len_tensor(**batch, embed=True)["embed"][:, 0].tolist(), expected_lens
        )
        self.assertEqual(
            m_visits(**batch, embed=True)["embed"][:, 0].tolist(), expected_lens
        )
        # 2 finite observations per valid hour.
        self.assertEqual(
            m_codes(**batch, embed=True)["embed"][:, 0].tolist(),
            [2.0 * v for v in expected_lens],
        )
        # Max finite x_time = 2 * seq_len despite NaN padding in tail.
        self.assertEqual(
            m_time(**batch, embed=True)["embed"][:, 0].tolist(),
            [2.0 * v for v in expected_lens],
        )

    def test_nested_visits_and_codes_and_demographics(self):
        ds = _make_nested_code_dataset()
        loader = get_dataloader(ds, batch_size=5, shuffle=False)
        batch = next(iter(loader))

        m_visits = CountBaseline(
            dataset=ds,
            feature_key="conditions",
            count_mode="visits",
            standardize=False,
            log1p=False,
        )
        m_codes = CountBaseline(
            dataset=ds,
            feature_key="conditions",
            count_mode="codes",
            standardize=False,
            log1p=False,
        )
        m_demo = DemographicsBaseline(dataset=ds, standardize=False)

        self.assertEqual(
            m_visits(**batch, embed=True)["embed"][:, 0].tolist(),
            [1.0, 2.0, 3.0, 4.0, 1.0],
        )
        self.assertEqual(
            m_codes(**batch, embed=True)["embed"][:, 0].tolist(),
            [1.0, 3.0, 6.0, 10.0, 1.0],
        )
        self.assertEqual(
            m_demo(**batch, embed=True)["embed"][0].tolist(), [30.0, 0.0]
        )
        self.assertEqual(
            m_demo(**batch, embed=True)["embed"][1].tolist(), [31.0, 1.0]
        )

    def test_validation_error_branches(self):
        ds_seq = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "conditions": ["a", "b"], "label": 1},
                {"patient_id": "p1", "conditions": ["a"], "label": 0},
            ],
            input_schema={"conditions": "sequence"},
            output_schema={"label": "binary"},
        )
        with self.assertRaises(ValueError):
            SequenceLengthBaseline(dataset=ds_seq, feature_key="missing")
        with self.assertRaises(ValueError):
            CountBaseline(dataset=ds_seq, count_mode="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TimeSinceAdmissionBaseline(dataset=ds_seq)
        with self.assertRaises(ValueError):
            DemographicsBaseline(dataset=ds_seq)
        with self.assertRaises(ValueError):
            DemographicsBaseline(dataset=ds_seq, feature_keys=("missing",))
        with self.assertRaises(ValueError):
            # Sequence of tokens has no numeric values.
            DemographicsBaseline(dataset=ds_seq, feature_keys=("conditions",))

    def test_inference_without_label_1d_time_and_zero_padded_tensor(self):
        ds = create_sample_dataset(
            samples=[
                {
                    "patient_id": "p0",
                    "x": [[1.0, 0.0], [2.0, 3.0], [0.0, 0.0]],
                    "x_time": 12.5,
                    "label": 1,
                },
                {
                    "patient_id": "p1",
                    "x": [[4.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
                    "x_time": 3.0,
                    "label": 0,
                },
            ],
            input_schema={"x": "tensor", "x_time": "tensor"},
            output_schema={"label": "binary"},
        )
        batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        batch_no_label = {k: v for k, v in batch.items() if k != "label"}

        m_codes = CountBaseline(
            dataset=ds, feature_key="x", count_mode="codes", standardize=False, log1p=False
        )
        m_time = TimeSinceAdmissionBaseline(dataset=ds, standardize=False)

        out_c = m_codes(**batch_no_label, embed=True)
        out_t = m_time(**batch_no_label, embed=True)
        self.assertNotIn("loss", out_c)
        self.assertEqual(out_c["embed"][:, 0].tolist(), [3.0, 1.0])
        self.assertEqual(out_t["embed"][:, 0].tolist(), [12.5, 3.0])

        # Also check unmasked flat sequence CountBaseline (codes == record count).
        ds_seq = create_sample_dataset(
            samples=[
                {"patient_id": "p0", "conditions": ["a", "b", "c"], "label": 1},
                {"patient_id": "p1", "conditions": ["a"], "label": 0},
            ],
            input_schema={"conditions": "sequence"},
            output_schema={"label": "binary"},
        )
        b_seq = next(iter(get_dataloader(ds_seq, batch_size=2, shuffle=False)))
        m_seq_codes = CountBaseline(
            dataset=ds_seq, count_mode="codes", standardize=False, log1p=False
        )
        self.assertEqual(
            m_seq_codes(**b_seq, embed=True)["embed"][:, 0].tolist(), [3.0, 1.0]
        )

    def test_sequence_length_recovers_length_shortcut_and_log1p(self):
        ds = _make_jagged_timeseries_dataset(per_step=False)
        loader = get_dataloader(ds, batch_size=24, shuffle=False)
        model = SequenceLengthBaseline(dataset=ds, log1p=True)
        trainer = Trainer(
            model=model, metrics=["roc_auc"], device="cpu", enable_logging=False
        )
        trainer.train(
            train_dataloader=loader,
            epochs=40,
            optimizer_params={"lr": 0.2},
        )
        scores = trainer.evaluate(loader)
        self.assertGreater(scores["roc_auc"], 0.99)

    def test_model_benchmark_end_to_end_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cfg = {
                "task": {
                    "id": "demo_trivial",
                    "target": "examples.benchmark_trivial_baselines.SyntheticTrivialTask",
                    "params": {},
                    "dataset": {
                        "target": (
                            "examples.benchmark_trivial_baselines."
                            "SyntheticTrivialDataset"
                        ),
                    },
                },
                "split": {
                    "target": "pyhealth.datasets.PatientSplit",
                    "params": {"ratios": [0.6, 0.2, 0.2], "seeds": [42, 1337]},
                },
                "training": {
                    "batch_size": 16,
                    "epochs": 3,
                    "metrics": ["roc_auc"],
                    "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.05}},
                    "trainer": {"load_best_model_at_last": False},
                },
                "models": [
                    {
                        "id": "seq_length",
                        "version": "dev",
                        "target": "pyhealth.benchmarks.SequenceLengthBaseline",
                        "params": {},
                    },
                    {
                        "id": "count",
                        "version": "dev",
                        "target": "pyhealth.benchmarks.CountBaseline",
                        "params": {"count_mode": "codes"},
                    },
                    {
                        "id": "time_since_admission",
                        "version": "dev",
                        "target": "pyhealth.benchmarks.TimeSinceAdmissionBaseline",
                        "params": {},
                    },
                    {
                        "id": "demographics",
                        "version": "dev",
                        "target": "pyhealth.benchmarks.DemographicsBaseline",
                        "params": {},
                    },
                ],
            }
            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "out"),
                },
                "dev": False,
            }
            bench = ModelBenchmark(env, [cfg])
            results = bench.run()
            self.assertEqual(len(results), 4)
            for res in results.values():
                self.assertEqual(res.status, "success", res.metadata)
                self.assertIn("roc_auc", res.metrics)
                self.assertTrue(math.isfinite(res.metrics["roc_auc"]["mean"]))


if __name__ == "__main__":
    unittest.main()
