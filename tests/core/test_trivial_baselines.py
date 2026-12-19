"""Tests for RQ4 trivial baseline models (BTY-97)."""

from __future__ import annotations

import unittest
from typing import Any

import torch

from pyhealth.benchmarks.model import ModelBenchmark
from pyhealth.benchmarks.trivial_baselines import (
    CountBaseline,
    DemographicsBaseline,
    SequenceLengthBaseline,
    TimeSinceAdmissionBaseline,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.processors import Records
from pyhealth.trainer import Trainer


def _make_jagged_timeseries_dataset(per_step: bool = True):
    """Creates a synthetic YAIB-like dataset with static + dynamic jagged fields."""
    samples: list[dict[str, Any]] = []
    for idx in range(24):
        n_hours = 2 + (idx % 6)
        # Shorter stays have higher risk (synthetic length shortcut) and higher age.
        age = float(40 + 4 * (idx % 10))
        sex = float(idx % 2)
        dyn_vals = [
            [float(h), float("nan") if h % 2 == 1 else float(idx % 5)]
            for h in range(n_hours)
        ]
        dyn_times = [float(h) for h in range(n_hours)]
        if per_step:
            # Per-hour binary label increases with elapsed hour.
            lbl_vals = [[1.0 if h >= 3 else 0.0] for h in range(n_hours)]
            label: Any = Records(values=lbl_vals, time=dyn_times)
        else:
            label = 1 if n_hours <= 3 else 0
        samples.append(
            {
                "patient_id": f"p{idx}",
                "dynamic": Records(values=dyn_vals, time=dyn_times),
                "static": Records(values=[[age, sex]]),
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
    output_schema: dict[str, Any] = {
        "label": ("timeseries_binary", {"timeline": ("dynamic",)})
        if per_step
        else "binary"
    }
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
        visits = [[f"c{(idx + v + k) % 8}" for k in range(1 + v)] for v in range(n_visits)]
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


class TestTrivialBaselines(unittest.TestCase):
    def test_all_four_baselines_sample_level_jagged(self):
        ds = _make_jagged_timeseries_dataset(per_step=False)
        loader = get_dataloader(ds, batch_size=8, shuffle=False)
        batch = next(iter(loader))

        for cls in (
            SequenceLengthBaseline,
            CountBaseline,
            TimeSinceAdmissionBaseline,
            DemographicsBaseline,
        ):
            model = cls(dataset=ds)
            out = model(**batch)
            self.assertEqual(out["logit"].shape, (8, 1))
            self.assertEqual(out["y_prob"].shape, (8, 1))
            self.assertTrue(torch.isfinite(out["loss"]).item())

    def test_all_four_baselines_per_step_causal_jagged(self):
        ds = _make_jagged_timeseries_dataset(per_step=True)
        loader = get_dataloader(ds, batch_size=6, shuffle=False)
        batch = next(iter(loader))
        n_steps = batch["label"][0].shape[0]

        for cls in (
            SequenceLengthBaseline,
            CountBaseline,
            TimeSinceAdmissionBaseline,
            DemographicsBaseline,
        ):
            model = cls(dataset=ds)
            out = model(**batch)
            self.assertEqual(out["logit"].shape, (n_steps, 1))
            self.assertEqual(out["y_prob"].shape, (n_steps, 1))
            self.assertTrue(torch.isfinite(out["loss"]).item())

            trainer = Trainer(model=model, metrics=["roc_auc"], device="cpu", enable_logging=False)
            trainer.train(train_dataloader=loader, epochs=2)
            scores = trainer.evaluate(loader)
            self.assertIn("roc_auc", scores)
            self.assertIn("loss", scores)

    def test_per_step_sequence_length_is_strictly_causal(self):
        ds = _make_jagged_timeseries_dataset(per_step=True)
        model = SequenceLengthBaseline(dataset=ds, standardize=False)
        loader = get_dataloader(ds, batch_size=4, shuffle=False)
        batch = next(iter(loader))
        out = model(**batch, embed=True)
        # First sample has hours [0, 1] -> causal lengths [1, 2]; second [0, 1, 2] -> [1, 2, 3].
        offsets = batch["label"][2]
        first_len = int((offsets[1] - offsets[0]).item())
        self.assertEqual(
            out["embed"][:first_len, 0].tolist(),
            [float(i + 1) for i in range(first_len)],
        )
        # Observed measurement counts: h=0 has 2 observed, h=1 has 1 (second value is NaN).
        count_model = CountBaseline(
            dataset=ds, count_mode="codes", standardize=False, log1p=False
        )
        count_out = count_model(**batch, embed=True)
        self.assertEqual(count_out["embed"][:2, 0].tolist(), [2.0, 3.0])

    def test_nested_visits_and_codes_and_demographics(self):
        ds = _make_nested_code_dataset()
        loader = get_dataloader(ds, batch_size=5, shuffle=False)
        batch = next(iter(loader))

        m_visits = CountBaseline(
            dataset=ds, feature_key="conditions", count_mode="visits", standardize=False, log1p=False
        )
        m_codes = CountBaseline(
            dataset=ds, feature_key="conditions", count_mode="codes", standardize=False, log1p=False
        )
        m_demo = DemographicsBaseline(dataset=ds)

        emb_v = m_visits(**batch, embed=True)["embed"][:, 0].tolist()
        emb_c = m_codes(**batch, embed=True)["embed"][:, 0].tolist()
        # idx=0..4 have n_visits = [1, 2, 3, 4, 1], code counts = [1, 3, 6, 10, 1]
        self.assertEqual(emb_v, [1.0, 2.0, 3.0, 4.0, 1.0])
        self.assertEqual(emb_c, [1.0, 3.0, 6.0, 10.0, 1.0])
        self.assertEqual(m_demo(**batch)["logit"].shape, (5, 1))

    def test_sequence_length_recovers_length_shortcut(self):
        ds = _make_jagged_timeseries_dataset(per_step=False)
        loader = get_dataloader(ds, batch_size=24, shuffle=False)
        model = SequenceLengthBaseline(dataset=ds)
        trainer = Trainer(model=model, metrics=["roc_auc"], device="cpu", enable_logging=False)
        trainer.train(
            train_dataloader=loader,
            epochs=40,
            optimizer_params={"lr": 0.2},
        )
        scores = trainer.evaluate(loader)
        self.assertGreater(scores["roc_auc"], 0.99)

    def test_model_benchmark_config_resolution(self):
        cfg = {
            "task": {"id": "demo_trivial"},
            "models": [
                {
                    "id": "seq_length",
                    "version": "dev",
                    "target": "pyhealth.benchmarks.trivial_baselines.SequenceLengthBaseline",
                    "params": {},
                },
                {
                    "id": "demographics",
                    "version": "dev",
                    "target": "pyhealth.benchmarks.trivial_baselines.DemographicsBaseline",
                    "params": {},
                },
            ],
        }
        bench = ModelBenchmark({"compute": {"device": "cpu"}}, [cfg])
        self.assertEqual(
            [ev.params["model_id"] for ev in bench.run_configs],
            ["seq_length", "demographics"],
        )


if __name__ == "__main__":
    unittest.main()
