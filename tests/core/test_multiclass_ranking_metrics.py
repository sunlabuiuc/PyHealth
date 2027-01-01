import math
import unittest
import warnings

import numpy as np

from pyhealth.metrics.multiclass import multiclass_metrics_fn


class TestMulticlassRankingMetrics(unittest.TestCase):
    def setUp(self):
        # True-class ranks are 1, 2, 3 and 4 respectively (no ties).
        self.y_true = np.array([0, 1, 2, 3])
        self.y_prob = np.array(
            [
                [0.70, 0.10, 0.15, 0.05],
                [0.60, 0.25, 0.10, 0.05],
                [0.50, 0.30, 0.15, 0.05],
                [0.40, 0.30, 0.20, 0.10],
            ]
        )

    def test_hits_at_custom_k(self):
        result = multiclass_metrics_fn(
            self.y_true, self.y_prob, metrics=["hits@2", "hits@3"]
        )
        self.assertEqual(set(result), {"HITS@2", "HITS@3"})
        self.assertAlmostEqual(result["HITS@2"], 0.5)
        self.assertAlmostEqual(result["HITS@3"], 0.75)

    def test_hits_at_k_larger_than_num_classes(self):
        result = multiclass_metrics_fn(self.y_true, self.y_prob, metrics=["hits@20"])
        self.assertAlmostEqual(result["HITS@20"], 1.0)

    def test_hits_at_n_backward_compatible(self):
        result = multiclass_metrics_fn(self.y_true, self.y_prob, metrics=["hits@n"])
        self.assertEqual(set(result), {"HITS@1", "HITS@5", "HITS@10"})
        self.assertAlmostEqual(result["HITS@1"], 0.25)
        self.assertAlmostEqual(result["HITS@5"], 1.0)
        self.assertAlmostEqual(result["HITS@10"], 1.0)

    def test_invalid_hits_cutoff_raises(self):
        for bad in ["hits@0", "hits@-1", "hits@abc", "hits@", "hits@2.5"]:
            with self.subTest(metric=bad), self.assertRaises(ValueError):
                multiclass_metrics_fn(self.y_true, self.y_prob, metrics=[bad])

    def test_mean_rank(self):
        result = multiclass_metrics_fn(self.y_true, self.y_prob, metrics=["mean_rank"])
        self.assertAlmostEqual(result["mean_rank"], 2.5)
        self.assertAlmostEqual(
            result["mean_reciprocal_rank"], np.mean([1, 1 / 2, 1 / 3, 1 / 4])
        )

    def test_hits_at_k_empty_batch_returns_nan(self):
        # Empty batches return NaN per the multiclass_metrics_fn docstring,
        # with no warning (pre-fix: ZeroDivisionError on NumPy 1.x,
        # RuntimeWarning on NumPy 2.x).
        y_true = np.array([], dtype=int)
        y_prob = np.empty((0, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = multiclass_metrics_fn(y_true, y_prob, metrics=["hits@3"])
        self.assertTrue(math.isnan(result["HITS@3"]))

    def test_hits_at_n_empty_batch_returns_nan(self):
        y_true = np.array([], dtype=int)
        y_prob = np.empty((0, 3))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result = multiclass_metrics_fn(y_true, y_prob, metrics=["hits@n"])
        self.assertEqual(set(result), {"HITS@1", "HITS@5", "HITS@10"})
        for value in result.values():
            self.assertTrue(math.isnan(value))

    def test_tied_classes_share_their_average_rank(self):
        # Every class ties for first, so the true class takes the average of
        # ranks 1 to 4 wherever its column sits.
        y_prob = np.array([[0.25, 0.25, 0.25, 0.25]] * 4)
        for label in range(4):
            with self.subTest(label=label):
                result = multiclass_metrics_fn(
                    np.array([label] * 4), y_prob, metrics=["mean_rank", "hits@1"]
                )
                self.assertAlmostEqual(result["mean_rank"], 2.5)
                self.assertAlmostEqual(result["HITS@1"], 0.0)

    def test_two_way_tie_at_the_top_averages_both_ranks(self):
        # Two classes share the top probability, so the true class ranks 1.5
        # and is outside the top 1.
        y_true = np.array([1])
        y_prob = np.array([[0.5, 0.5, 0.0]])
        result = multiclass_metrics_fn(y_true, y_prob, metrics=["mean_rank", "hits@1"])
        self.assertAlmostEqual(result["mean_rank"], 1.5)
        self.assertAlmostEqual(result["HITS@1"], 0.0)

    def test_non_finite_true_probability_ranks_last(self):
        # A diverged model that emits NaN for the true class must not collect
        # the best rank.
        y_true = np.array([1])
        y_prob = np.array([[0.6, np.nan, 0.3]])
        result = multiclass_metrics_fn(y_true, y_prob, metrics=["mean_rank", "hits@1"])
        self.assertAlmostEqual(result["mean_rank"], 3.0)
        self.assertAlmostEqual(result["HITS@1"], 0.0)

    def test_tied_class_ranks_below_strictly_higher_classes(self):
        # Two classes score strictly higher, and the tie at 0.05 takes the
        # average of ranks 3 and 4.
        y_true = np.array([2])
        y_prob = np.array([[0.6, 0.3, 0.05, 0.05]])
        result = multiclass_metrics_fn(y_true, y_prob, metrics=["mean_rank"])
        self.assertAlmostEqual(result["mean_rank"], 3.5)

    def test_float_labels_are_accepted(self):
        # The other metrics in this function accept float labels, so the rank
        # helpers must not be the one place that rejects them.
        y_true = np.array([0.0, 1.0, 2.0, 3.0])
        y_prob = np.array(
            [
                [0.7, 0.1, 0.1, 0.1],
                [0.1, 0.6, 0.2, 0.1],
                [0.1, 0.2, 0.5, 0.2],
                [0.1, 0.1, 0.2, 0.6],
            ]
        )
        result = multiclass_metrics_fn(
            y_true, y_prob, metrics=["mean_rank", "hits@1"]
        )
        self.assertAlmostEqual(result["mean_rank"], 1.0)
        self.assertAlmostEqual(result["HITS@1"], 1.0)

    def test_non_integer_label_raises(self):
        with self.assertRaises(ValueError):
            multiclass_metrics_fn(
                np.array([0.5]), np.array([[0.6, 0.4]]), metrics=["mean_rank"]
            )

    def test_out_of_range_label_raises(self):
        y_true = np.array([2])
        y_prob = np.array([[0.6, 0.4]])
        with self.assertRaises(ValueError):
            multiclass_metrics_fn(y_true, y_prob, metrics=["hits@1"])


if __name__ == "__main__":
    unittest.main()
