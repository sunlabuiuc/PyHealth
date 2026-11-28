# Author: Zhenshuo Xu (zx65).
# MENSA: A Multi-Event Network for Survival Analysis with Trajectory-based
# Likelihood Estimation, Lillelund et al. https://arxiv.org/abs/2409.06525
"""C-index helpers of the Rotterdam MENSA example, on a hand-worked case.

Four patients with (recurrence, death) times and predicted median times, the
same case as the example's ``self_check``:

    A: (5, event; 15, event), predicted (10, 30)
    B: (25, censored; 25, event), predicted (20, 40)
    C: (12, event; 35, censored), predicted (30, 20)
    D: (40, censored; 40, censored), predicted (40, 40)

Global, recurrence: A beats B, C and D; C loses to B, beats D -> 4 of 5.
Global, death: A beats B and D, loses to C; B loses to C, ties D -> 2.5 of 5.
Local: A 1 of 1, B 0 of 1, C 0 of 1, D has no pairs -> 1 of 3.
Recurrence first for every patient (no model): A 1, B 0, C 1 -> 2 of 3.
"""

import importlib.util
import math
import unittest
from pathlib import Path

import numpy as np

EXAMPLE = (
    Path(__file__).parents[2] / "examples" / "rotterdam_multi_event_survival_mensa.py"
)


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


if __name__ == "__main__":
    unittest.main()
