# Author: Vlad Voropaev
"""Synthetic controls for the proposed RQ2 YAIB regression scores."""

import unittest
from math import inf, nan

from examples.interpretability.yaib_regression_probe import run_probe, summarize_changes


class TestYAIBRegressionProbe(unittest.TestCase):
    """Check that the scores distinguish opposite feature rankings."""

    def test_opposite_effects_cancel_only_in_the_signed_mean(self) -> None:
        scores = run_probe()
        self.assertEqual(
            scores["signal_first"],
            {
                "remove_abs_change": 0.5,
                "keep_abs_change": 0.0,
                "remove_signed_drop": 0.0,
            },
        )
        self.assertEqual(
            scores["distractor_first"],
            {
                "remove_abs_change": 0.0,
                "keep_abs_change": 0.5,
                "remove_signed_drop": 0.0,
            },
        )

    def test_unbounded_predictions_are_not_probabilities(self) -> None:
        scores = summarize_changes([2.0, 4.0], [1.0, 2.0], [2.0, 3.5])
        self.assertEqual(scores["remove_signed_drop"], 1.5)
        self.assertEqual(scores["remove_abs_change"], 1.5)
        self.assertEqual(scores["keep_abs_change"], 0.25)

    def test_empty_or_unequal_batches_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            summarize_changes([], [], [])
        for index in range(3):
            batches = [[1.0], [1.0], [1.0]]
            batches[index].append(2.0)
            with self.subTest(index=index), self.assertRaises(ValueError):
                summarize_changes(*batches)

    def test_nonfinite_predictions_are_rejected(self) -> None:
        for value in (nan, inf, -inf):
            for index in range(3):
                batches = [[1.0], [1.0], [1.0]]
                batches[index][0] = value
                with (
                    self.subTest(value=value, index=index),
                    self.assertRaisesRegex(ValueError, "finite"),
                ):
                    summarize_changes(*batches)
