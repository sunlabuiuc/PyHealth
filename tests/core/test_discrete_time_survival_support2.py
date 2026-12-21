# Author: Trustan Price (NetID: tpric5).
# Let the Experts Speak, Morrill et al., ML4H 2025.
# https://proceedings.mlr.press/v297/morrill26a.html
"""Discrete-time SUPPORT2 survival task and bin fitting, on synthetic rows.

Patients are built in memory from four synthetic records, so no CSV or demo
data is read and each test runs in milliseconds.
"""

import unittest

import numpy as np
import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import AdjustableSurvivalMoE
from pyhealth.tasks import (
    DiscreteTimeSurvivalSupport2,
    SurvivalTimeToEventSupport2,
    fit_time_bin_edges,
)
from pyhealth.tasks.discrete_time_survival_support2 import (
    SUPPORT2_EXTENDED_FEATURES,
    SUPPORT2_FEATURE_SETS,
)


def record(sno: int, **overrides: str) -> dict:
    """Synthetic SUPPORT2 row with every task covariate filled in."""
    values = {
        "age": f"{60 + sno}.0",
        "meanbp": "90.0",
        "hrt": "85",
        "resp": "22",
        "temp": "37.0",
        "sod": "138",
        "wblc": "8.5",
        "crea": "1.2",
        "sex": "female" if sno % 2 else "male",
        "num.co": "1",
        "race": "white",
        "diabetes": "0",
        "dementia": "0",
        "ca": "no",
        "d.time": "100",
        "death": "1",
        "scoma": "0",
        "sps": "25.5",
        "aps": "40",
        "hday": "1",
        "adlsc": "1.5",
        "pafi": "250",
        "alb": "",
        "bili": "0.8",
        "bun": "20",
        "urine": "",
        "dzgroup": "CHF",
        "avtisst": "20",
        "ph": "7.4",
        "glucose": "",
        "edu": "12",
        "adls": "2",
        "adlp": "",
        "prg2m": "0.7",
        "prg6m": "0.5",
        "income": "",
        "charges": "30000",
        "totcst": "",
        "totmcst": "15000",
        "surv2m": "0.8",
        "surv6m": "0.6",
        "dnr": "dnr after sadm",
        "dnrday": "5",
    }
    values.update(overrides)
    return values


def patient(sno: int, **overrides: str) -> Patient:
    """Wrap one synthetic record as a PyHealth Patient with one event."""
    attrs = {
        f"support2/{k}": (v if v != "" else None)
        for k, v in record(sno, **overrides).items()
    }
    event = {
        "patient_id": str(sno),
        "event_type": "support2",
        "timestamp": None,
        **attrs,
    }
    return Patient(str(sno), pl.DataFrame([event]))


class TestFitTimeBinEdges(unittest.TestCase):
    def test_uniform_edges_split_range_evenly(self):
        edges = fit_time_bin_edges([5.0, 40.0, 100.0], num_bins=4)
        self.assertEqual(edges, [25.0, 50.0, 75.0, 100.0])

    def test_quantile_edges_balance_skewed_times(self):
        times = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 1000.0]
        uniform = fit_time_bin_edges(times, 4, spacing="uniform")
        quantile = fit_time_bin_edges(times, 4, spacing="quantile")
        uniform_counts = np.bincount(np.searchsorted(uniform, times), minlength=4)
        quantile_counts = np.bincount(np.searchsorted(quantile, times), minlength=4)
        self.assertEqual(uniform_counts[0], 7)  # skew piles into one bin
        self.assertLessEqual(quantile_counts.max(), 3)
        self.assertEqual(quantile[-1], 1000.0)
        self.assertTrue(np.all(np.diff(quantile) > 0))

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            fit_time_bin_edges([1.0, 2.0], num_bins=0)
        with self.assertRaises(ValueError):
            fit_time_bin_edges([1.0, 2.0], num_bins=True)
        with self.assertRaises(ValueError):
            fit_time_bin_edges([1.0, 2.0], 2, spacing="log")
        with self.assertRaises(ValueError):
            fit_time_bin_edges([], 2)
        with self.assertRaises(ValueError):
            fit_time_bin_edges([1.0, -2.0], 2)
        with self.assertRaises(ValueError):
            fit_time_bin_edges([1.0, float("nan")], 2)
        with self.assertRaisesRegex(ValueError, "collapse"):
            fit_time_bin_edges([3.0, 3.0, 3.0, 3.0, 9.0], 4, spacing="quantile")

    def test_merge_ties_returns_fewer_distinct_edges(self):
        times = [3.0, 3.0, 3.0, 3.0, 5.0, 9.0]
        edges = fit_time_bin_edges(times, 4, spacing="quantile", merge_ties=True)
        self.assertEqual(edges, sorted(set(edges)))
        self.assertLess(len(edges), 4)
        self.assertEqual(edges[-1], 9.0)
        self.assertEqual(fit_time_bin_edges(times, 2, merge_ties=True), [4.5, 9.0])


class TestDiscreteTimeSurvivalSupport2(unittest.TestCase):
    def setUp(self):
        self.task = DiscreteTimeSurvivalSupport2(bin_edges=[50.0, 200.0, 600.0])

    def test_schema_and_categories(self):
        self.assertEqual(self.task.task_name, "DiscreteTimeSurvivalSupport2")
        self.assertEqual(self.task.input_schema, {"features": "tensor"})
        self.assertEqual(
            set(self.task.output_schema), {"time_bin", "event", "duration"}
        )
        self.assertEqual(self.task.num_categories, 4)

    def test_bin_boundaries_are_right_inclusive(self):
        for time, expected in [(1, 0), (50, 0), (50.5, 1), (600, 2), (601, 3)]:
            self.assertEqual(self.task.time_to_bin(time), expected)

    def test_labels_for_event_and_censored_patients(self):
        (death,) = self.task(patient(1, **{"d.time": "120", "death": "1"}))
        (censored,) = self.task(patient(2, **{"d.time": "700", "death": "0"}))
        self.assertEqual((death["time_bin"], death["event"]), ([1], [1]))
        self.assertEqual(death["duration"], [120.0])
        self.assertEqual((censored["time_bin"], censored["event"]), ([3], [0]))
        self.assertEqual(censored["patient_id"], "2")

    def test_features_match_parent_task(self):
        parent = SurvivalTimeToEventSupport2()
        p = patient(3, race="asian", ca="metastatic")
        (child_sample,) = self.task(p)
        (parent_sample,) = parent(p)
        self.assertEqual(child_sample["features"], parent_sample["features"])
        self.assertEqual(len(child_sample["features"]), 27)

    def test_horizon_censors_late_deaths(self):
        task = DiscreteTimeSurvivalSupport2(bin_edges=[30.0, 90.0], horizon=90.0)
        (late,) = task(patient(4, **{"d.time": "400", "death": "1"}))
        (early,) = task(patient(5, **{"d.time": "20", "death": "1"}))
        self.assertEqual((late["duration"], late["event"]), ([90.0], [0]))
        self.assertEqual(late["time_bin"], [1])
        self.assertEqual((early["time_bin"], early["event"]), ([0], [1]))

    def test_time_transform_applies_before_binning(self):
        task = DiscreteTimeSurvivalSupport2(bin_edges=[0.5, 1.0], time_divisor=365.0)
        (sample,) = task(patient(6, **{"d.time": "300"}))
        self.assertAlmostEqual(sample["duration"][0], 300 / 365)
        self.assertEqual(sample["time_bin"], [1])

    def test_missing_numeric_covariate_is_outside_cohort(self):
        self.assertEqual(self.task(patient(7, wblc="")), [])

    def test_extended_features_encoding(self):
        task = DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set="extended")
        p = patient(8)
        (sample,) = task(p)
        (base,) = self.task(p)
        features = dict(zip(task.feature_names, sample["features"]))
        self.assertEqual(len(sample["features"]), 49)
        self.assertEqual(task.feature_names, SUPPORT2_EXTENDED_FEATURES)
        self.assertEqual(sample["features"][:27], base["features"])
        self.assertEqual((features["sps"], features["aps"]), (25.5, 40.0))
        self.assertEqual((features["pafi"], features["pafi_missing"]), (250.0, 0.0))
        self.assertEqual((features["alb"], features["alb_missing"]), (3.5, 1.0))
        self.assertEqual((features["urine"], features["urine_missing"]), (2502.0, 1.0))
        self.assertEqual(features["dzgroup=CHF"], 1.0)
        self.assertEqual(features["dzgroup=Coma"], 0.0)

    def test_extended_reference_group_and_missing_scores(self):
        task = DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set="extended")
        (sample,) = task(patient(9, dzgroup="ARF/MOSF w/Sepsis"))
        groups = [
            v
            for name, v in zip(task.feature_names, sample["features"])
            if name.startswith("dzgroup=")
        ]
        self.assertEqual(groups, [0.0] * 7)
        self.assertEqual(task(patient(10, sps="")), [])
        with self.assertRaisesRegex(ValueError, "dzgroup"):
            task(patient(11, dzgroup="Flu"))

    def test_day3_and_reference_feature_sets(self):
        p = patient(13)
        out = {}
        for name in ("extended", "day3", "reference"):
            task = DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set=name)
            (sample,) = task(p)
            self.assertEqual(len(sample["features"]), len(task.feature_names))
            out[name] = dict(zip(task.feature_names, sample["features"]))
        self.assertEqual(
            [len(SUPPORT2_FEATURE_SETS[k]) for k in ("day3", "reference")], [69, 84]
        )
        day3, ref = out["day3"], out["reference"]
        self.assertEqual((day3["prg2m"], day3["prg2m_missing"]), (0.7, 0.0))
        self.assertEqual((day3["glucose"], day3["glucose_missing"]), (0.0, 1.0))
        self.assertEqual(day3["income=missing"], 1.0)
        self.assertNotIn("charges", day3)
        self.assertEqual((ref["charges"], ref["totcst_missing"]), (30000.0, 1.0))
        self.assertEqual((ref["dnr=dnr after sadm"], ref["dnrday"]), (1.0, 5.0))
        for name, value in out["day3"].items():
            self.assertEqual(ref[name], value)
        task = DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set="day3")
        with self.assertRaisesRegex(ValueError, "income"):
            task(patient(14, income="lots"))

    def test_scaling_uses_feature_set_width(self):
        task = DiscreteTimeSurvivalSupport2(
            bin_edges=[50.0],
            feature_set="extended",
            feature_mean=[1.0] * 49,
            feature_scale=[2.0] * 49,
        )
        (raw,) = DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set="extended")(
            patient(12)
        )
        (scaled,) = task(patient(12))
        expected = [(v - 1.0) / 2.0 for v in raw["features"]]
        self.assertEqual(scaled["features"], expected)
        with self.assertRaises(ValueError):
            DiscreteTimeSurvivalSupport2(
                bin_edges=[50.0], feature_mean=[0.0] * 49, feature_scale=[1.0] * 49
            )
        with self.assertRaises(ValueError):
            DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_set="all")
        with self.assertRaises(ValueError):
            DiscreteTimeSurvivalSupport2(bin_edges=[50.0], feature_mean=[0.0] * 27)

    def test_invalid_configuration_raises(self):
        for edges in ([], [10.0, 5.0], [0.0, 5.0], [1.0, float("inf")]):
            with self.assertRaises(ValueError):
                DiscreteTimeSurvivalSupport2(bin_edges=edges)
        with self.assertRaises(ValueError):
            DiscreteTimeSurvivalSupport2(bin_edges=[1.0], horizon=0.0)

    def test_samples_feed_a_survival_moe(self):
        samples = [s for i in range(1, 5) for s in self.task(patient(i))]
        dataset = create_sample_dataset(
            samples,
            input_schema=self.task.input_schema,
            output_schema=self.task.output_schema,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=4)))
        self.assertEqual(tuple(batch["features"].shape), (4, 27))
        torch.manual_seed(0)
        model = AdjustableSurvivalMoE(
            dataset,
            input_dim=27,
            num_time_bins=self.task.num_categories,
            hidden_dim=8,
            num_experts=2,
            num_hidden_layers=1,
        )
        out = model(**batch)
        self.assertEqual(tuple(out["pmf"].shape), (4, 4))
        self.assertTrue(torch.isfinite(out["loss"]))


if __name__ == "__main__":
    unittest.main()
