# Author: Zhenshuo Xu (zx65).
# MENSA: A Multi-Event Network for Survival Analysis with Trajectory-based
# Likelihood Estimation, Lillelund et al. https://arxiv.org/abs/2409.06525
"""Helpers of the Rotterdam MENSA example, on small hand-worked cases.

C-index: four patients with (recurrence, death) times and predicted median
times, the same case as the example's ``self_check``:

    A: (5, event; 15, event), predicted (10, 30)
    B: (25, censored; 25, event), predicted (20, 40)
    C: (12, event; 35, censored), predicted (30, 20)
    D: (40, censored; 40, censored), predicted (40, 40)

Global, recurrence: A beats B, C and D; C loses to B, beats D -> 4 of 5.
Global, death: A beats B and D, loses to C; B loses to C, ties D -> 2.5 of 5.
Local: A 1 of 1, B 0 of 1, C 0 of 1, D has no pairs -> 1 of 3.
Recurrence first for every patient (no model): A 1, B 0, C 1 -> 2 of 3.

Cox partial likelihood: log hazards (log 2, 0, 0), times (1, 2, 3), events
(1, 1, 0). Patient 1: log 2 - log(2 + 1 + 1) = -log 2. Patient 2:
0 - log(1 + 1) = -log 2. Loss = 2 log 2 / 2 = log 2.

Breslow: log hazards (log 3, 0), times (2, 1), events (1, 1). At t = 1 the
risk set sums to 1 + 3 = 4, at t = 2 to 3, so the cumulative hazard is
1/4, then 1/4 + 1/3 = 7/12.
"""

import functools
import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

EXAMPLE = (
    Path(__file__).parents[2] / "examples" / "rotterdam_multi_event_survival_mensa.py"
)
HAS_SKMULTILEARN = importlib.util.find_spec("skmultilearn") is not None


@functools.lru_cache(maxsize=1)
def _load_example():
    spec = importlib.util.spec_from_file_location("rotterdam_mensa_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRotterdamExampleCIndex(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = _load_example()
        cls.predicted = np.array([[10.0, 30], [20, 40], [30, 20], [40, 40]])
        cls.times = np.array([[5.0, 15], [25, 25], [12, 35], [40, 40]])
        cls.events = np.array([[1, 1], [0, 1], [1, 0], [0, 0]])

    def test_pairs_per_event(self):
        pairs = self.example.concordance_pairs
        for k, expected in enumerate([(4.0, 5), (2.5, 5)]):
            got = pairs(self.times[:, k], self.events[:, k], self.predicted[:, k])
            self.assertEqual(got, expected)

    def test_global_c_index(self):
        got = self.example.global_c_index(self.predicted, self.times, self.events)
        self.assertEqual(got, (0.65, 6.5, 10))

    def test_local_c_index(self):
        c_index, concordant, pairs, patients = self.example.local_c_index(
            self.predicted, self.times, self.events
        )
        self.assertAlmostEqual(c_index, 1 / 3)
        self.assertEqual((concordant, pairs, patients), (1.0, 3, 3))

    def test_constant_order_reference(self):
        got = self.example.constant_order_local_ci(self.times, self.events)
        self.assertAlmostEqual(got["local_ci"], 2 / 3)
        self.assertEqual(
            (got["local_concordant"], got["local_pairs"], got["local_patients"]),
            (2.0, 3.0, 3.0),
        )

    def test_reference_is_not_an_upper_bound(self):
        right_order = np.array([[1.0, 2], [2, 1], [1, 2], [1, 2]])
        c_index, _, _, _ = self.example.local_c_index(
            right_order, self.times, self.events
        )
        self.assertEqual(c_index, 1.0)

    def test_ties_and_no_pairs(self):
        pairs = self.example.concordance_pairs
        tied_prediction = pairs(
            np.array([1.0, 2]), np.array([1, 1]), np.array([5.0, 5])
        )
        self.assertEqual(tied_prediction, (0.5, 1))
        tied_events = pairs(np.array([3.0, 3]), np.array([1, 1]), np.array([1.0, 2]))
        self.assertEqual(tied_events, (0.0, 0))
        c_index, _, pairs_count, patients = self.example.local_c_index(
            np.array([[1.0, 2]]), np.array([[3.0, 3]]), np.array([[1, 1]])
        )
        self.assertTrue(math.isnan(c_index))
        self.assertEqual((pairs_count, patients), (0, 0))
        c_index, _, _ = self.example.global_c_index(
            np.array([[1.0, 2]]), np.array([[3.0, 3]]), np.array([[0, 0]])
        )
        self.assertTrue(math.isnan(c_index))


class TestRotterdamExampleBaselines(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = _load_example()

    def test_cox_nll_hand_worked(self):
        log_hazard = torch.tensor([math.log(2), 0.0, 0.0])
        times = torch.tensor([1.0, 2.0, 3.0])
        events = torch.tensor([1.0, 1.0, 0.0])
        loss = self.example.cox_nll(log_hazard, times, events)
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)
        column = self.example.cox_nll(log_hazard[:, None], times, events)
        self.assertAlmostEqual(column.item(), loss.item(), places=6)

    def test_cox_nll_tied_times(self):
        loss = self.example.cox_nll(
            torch.zeros(2), torch.tensor([1.0, 1.0]), torch.tensor([1.0, 1.0])
        )
        self.assertAlmostEqual(loss.item(), math.log(2), places=6)

    def test_cox_nll_weight_penalty(self):
        model = nn.Linear(2, 1)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[3.0, 4.0]]))
            model.bias.fill_(10.0)
        args = (torch.zeros(2), torch.tensor([1.0, 2.0]), torch.tensor([1.0, 1.0]))
        plain = self.example.cox_nll(*args)
        penalized = self.example.cox_nll(*args, model=model, c1=0.1)
        self.assertAlmostEqual((penalized - plain).item(), 0.1 / 2 * 5.0, places=6)

    def test_breslow_baseline_hand_worked(self):
        times, survival = self.example.breslow_baseline(
            np.array([math.log(3), 0.0]), np.array([2.0, 1.0]), np.array([1.0, 1.0])
        )
        np.testing.assert_allclose(times, [0.0, 1.0, 2.0])
        np.testing.assert_allclose(
            survival, [1.0, math.exp(-1 / 4), math.exp(-7 / 12)], rtol=1e-12
        )

    def test_breslow_baseline_ties_and_censoring(self):
        times, survival = self.example.breslow_baseline(
            np.zeros(3), np.array([1.0, 1.0, 2.0]), np.array([1.0, 1.0, 0.0])
        )
        np.testing.assert_allclose(times, [0.0, 1.0, 2.0])
        expected = math.exp(-2 / 3)
        np.testing.assert_allclose(survival, [1.0, expected, expected], rtol=1e-12)

    def test_curves_on_grid(self):
        on_grid = self.example.curves_on_grid(
            np.array([[1.0, 0.5], [0.9, 0.5]]),
            np.array([10.0, 20.0]),
            np.array([0.0, 15.0, 20.0, 40.0]),
        )
        np.testing.assert_allclose(
            on_grid, [[1.0, 0.75, 0.5, 0.0], [1.0, 0.7, 0.5, 0.0]], atol=1e-12
        )

    def test_curves_on_grid_never_increases(self):
        on_grid = self.example.curves_on_grid(
            np.array([[1.0, 0.5, 0.6]]),
            np.array([0.0, 1.0, 2.0]),
            np.array([0.0, 1.0, 2.0]),
        )
        np.testing.assert_allclose(on_grid, [[1.0, 0.5, 0.5]])


class TestRotterdamExampleSplits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.example = _load_example()
        rng = np.random.default_rng(0)
        cls.ids = [f"p{i}" for i in range(100)]
        cls.times = rng.uniform(1, 100, size=(100, 2))
        cls.events = rng.integers(0, 2, size=(100, 2))

    @unittest.skipUnless(HAS_SKMULTILEARN, "needs scikit-multilearn")
    def test_stratified_split_ids(self):
        split = self.example.stratified_split_ids(
            self.ids, self.times, self.events, seed=0
        )
        parts = [split[name] for name in ("train", "val", "test")]
        everyone = [pid for part in parts for pid in part]
        self.assertEqual(sorted(everyone, key=str), sorted(self.ids, key=str))
        for part, size in zip(parts, (70, 10, 20)):
            self.assertEqual(part, sorted(part, key=str))
            self.assertLessEqual(abs(len(part) - size), 2)
        again = self.example.stratified_split_ids(
            self.ids, self.times, self.events, seed=0
        )
        self.assertEqual(again, split)
        other = self.example.stratified_split_ids(
            self.ids, self.times, self.events, seed=1
        )
        self.assertNotEqual(other["test"], split["test"])

    @unittest.skipUnless(HAS_SKMULTILEARN, "needs scikit-multilearn")
    def test_stratified_split_ids_rejects_bad_input(self):
        split = self.example.stratified_split_ids
        with self.assertRaises(ValueError):
            split(self.ids, self.times, self.events, 0, fractions=(0.7, 0.2, 0.2))
        with self.assertRaises(ValueError):
            split(["p0"] * 100, self.times, self.events, 0)
        with self.assertRaises(ValueError):
            split(self.ids, self.times, self.events[:99], 0)

    def test_nested_training_subsets(self):
        groups = [(1, 1)] * 12 + [(1, 0)] * 8 + [(0, 1)] * 4 + [(0, 0)] * 16
        ids = [f"p{i}" for i in range(40)]
        events = np.array(groups)
        subsets = self.example.nested_training_subsets(ids, events, seed=0)
        self.assertEqual([len(subsets[f]) for f in (0.25, 0.5, 1.0)], [10, 20, 40])
        self.assertTrue(set(subsets[0.25]) <= set(subsets[0.5]) <= set(subsets[1.0]))
        group_of = dict(zip(ids, groups))
        for fraction, counts in ((0.25, (4, 1, 2, 3)), (0.5, (8, 2, 4, 6))):
            got = [group_of[pid] for pid in subsets[fraction]]
            self.assertEqual(
                tuple(got.count(g) for g in [(0, 0), (0, 1), (1, 0), (1, 1)]), counts
            )
        again = self.example.nested_training_subsets(ids, events, seed=0)
        self.assertEqual(again, subsets)

    def test_nested_training_subsets_keeps_small_groups(self):
        events = np.array([[1, 1], [0, 0], [0, 0], [0, 0], [0, 0]])
        subsets = self.example.nested_training_subsets(
            list("abcde"), events, seed=0, fractions=(0.25,)
        )
        self.assertIn("a", subsets[0.25])
        self.assertEqual(len(subsets[0.25]), 2)

    def test_nested_training_subsets_rejects_bad_fraction(self):
        for fraction in (0.0, 1.5):
            with self.assertRaises(ValueError):
                self.example.nested_training_subsets(
                    ["a"], np.array([[1, 0]]), seed=0, fractions=(fraction,)
                )


if __name__ == "__main__":
    unittest.main()
