"""Tests for the gIoU score (pyhealth/tasks/barttender_giou.py).

Paper: Singla, Isaac, and Patel. "Barttender: An approachable & interpretable
way to compare medical imaging and non-imaging data." ML4H 2025.
https://proceedings.mlr.press/v259/singla25a.html

Authors:
    <Your Name> (<gt-username>), <Partner Name> (<gt-username>)

Every expected number below can be worked out by hand. The picture is 10 x 10
(100 pixels), so the top 10% is 10 pixels. The layout has the image (80
pixels) on top and two bars, "a" and "b", below it (10 pixels each).
"""

import unittest

import numpy as np

from pyhealth.tasks.barttender_encoding import get_layout
from pyhealth.tasks.barttender_giou import (
    giou,
    region_scores,
    summarize,
    top_fraction_mask,
)

LAYOUT = get_layout(["a", "b"], image_size=10)
# {"image": (0, 8, 0, 10), "a": (8, 10, 0, 5), "b": (8, 10, 5, 10)}


def scores_for(attention, **kwargs):
    """gIoU scores of one 10 x 10 attention map, with no blur."""
    kwargs.setdefault("blur_sigma", 0)
    return region_scores(attention, LAYOUT, **kwargs)


class TestTopFractionMask(unittest.TestCase):
    def test_marks_exactly_the_requested_number_of_pixels(self):
        values = np.arange(100, dtype=float).reshape(10, 10)
        self.assertEqual(top_fraction_mask(values, 0.1).sum(), 10)
        self.assertEqual(top_fraction_mask(np.zeros((4, 4)), 0.25).sum(), 4)

    def test_rounds_up(self):
        self.assertEqual(top_fraction_mask(np.zeros((5, 5)), 0.1).sum(), 3)

    def test_marks_the_biggest_values(self):
        values = np.arange(100, dtype=float).reshape(10, 10)
        mask = top_fraction_mask(values, 0.1)
        self.assertTrue(np.all(values[mask] >= 90))

    def test_ties_always_give_the_same_pixels(self):
        first = top_fraction_mask(np.ones((10, 10)), 0.1)
        second = top_fraction_mask(np.ones((10, 10)), 0.1)
        np.testing.assert_array_equal(first, second)
        self.assertTrue(first.ravel()[:10].all())  # the first 10 pixels win ties

    def test_bad_fraction_raises(self):
        for bad in (0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                top_fraction_mask(np.zeros((3, 3)), bad)


class TestRegionScores(unittest.TestCase):
    def test_giou_rejects_nonfinite_heatmap(self):
        heatmap = np.array([[1.0, np.nan], [0.0, 0.0]])
        with self.assertRaisesRegex(ValueError, "finite 2D"):
            region_scores(heatmap, {"image": (0, 2, 0, 2)})

    def test_all_attention_on_one_bar(self):
        attention = np.zeros((10, 10))
        attention[8:10, 5:10] = 1.0  # bar b: exactly the 10 top pixels
        scores = scores_for(attention)
        self.assertEqual(scores["b"], 1.0)  # fills the bar: IoU is 10/10
        self.assertEqual(scores["a"], 0.0)
        self.assertEqual(scores["image"], 0.0)

    def test_all_attention_inside_the_image(self):
        attention = np.zeros((10, 10))
        attention[0, :] = 1.0  # 10 pixels in the image (80 pixels)
        scores = scores_for(attention)
        self.assertAlmostEqual(scores["image"], 10 / 80)
        self.assertEqual(scores["a"], 0.0)
        self.assertEqual(scores["b"], 0.0)

    def test_attention_split_between_image_and_bar(self):
        attention = np.zeros((10, 10))
        attention[0, 0:6] = 1.0  # 6 pixels in the image
        attention[8, 5:9] = 1.0  # 4 pixels in bar b
        scores = scores_for(attention)
        self.assertAlmostEqual(scores["image"], 6 / (80 + 10 - 6))
        self.assertAlmostEqual(scores["b"], 4 / (10 + 10 - 4))
        self.assertEqual(scores["a"], 0.0)

    def test_stronger_attention_scores_higher(self):
        attention = np.zeros((10, 10))
        attention[8, 5:10] = 1.0  # 5 pixels at full strength
        attention[9, 5:10] = 0.5  # 5 pixels at half strength
        scores = scores_for(attention)
        # Mean strength 0.75 times IoU 10/10.
        self.assertAlmostEqual(scores["b"], 0.75)

    def test_attention_on_a_bar_beats_attention_spread_around(self):
        focused = np.zeros((10, 10))
        focused[8:10, 5:10] = 1.0
        spread = np.zeros((10, 10))
        spread[8, 5:10] = 1.0
        spread[0, 0:5] = 1.0
        self.assertGreater(scores_for(focused)["b"], scores_for(spread)["b"])

    def test_all_zero_map_gives_zero_everywhere(self):
        scores = scores_for(np.zeros((10, 10)))
        self.assertEqual(scores, {"image": 0.0, "a": 0.0, "b": 0.0})

    def test_scaling_the_map_changes_nothing(self):
        rng = np.random.default_rng(0)
        attention = rng.random((10, 10))
        before = scores_for(attention)
        after = scores_for(attention * 7.5)
        for name in before:
            self.assertAlmostEqual(before[name], after[name])

    def test_the_sign_of_the_map_does_not_matter(self):
        rng = np.random.default_rng(1)
        attention = rng.random((10, 10))
        self.assertEqual(scores_for(attention), scores_for(-attention))

    def test_blur_keeps_the_attention_near_a_single_hot_pixel(self):
        attention = np.zeros((10, 10))
        attention[3, 5] = 1.0  # one hot pixel in the middle of the image
        scores = region_scores(attention, LAYOUT, blur_sigma=1.0)
        self.assertGreater(scores["image"], 0.0)
        self.assertEqual(scores["a"], 0.0)
        self.assertEqual(scores["b"], 0.0)

    def test_a_smaller_fraction_keeps_fewer_pixels(self):
        attention = np.zeros((10, 10))
        attention[8:10, 5:10] = 1.0  # bar b, 10 pixels
        scores = scores_for(attention, fraction=0.05)  # keeps 5 pixels
        self.assertAlmostEqual(scores["b"], 5 / 10)

    def test_bad_input_raises(self):
        with self.assertRaises(ValueError):
            region_scores(np.zeros((9, 10)), LAYOUT)  # wrong size
        with self.assertRaises(ValueError):
            region_scores(np.zeros((10, 10, 3)), LAYOUT)  # not 2D
        with self.assertRaises(ValueError):
            region_scores(np.zeros((10, 10)), LAYOUT, fraction=0.0)


class TestGiou(unittest.TestCase):
    def test_one_score_per_picture_for_every_region(self):
        maps = np.zeros((3, 10, 10))
        maps[0, 8:10, 5:10] = 1.0  # looks at bar b
        maps[1, 8:10, 0:5] = 1.0  # looks at bar a
        maps[2, 0, :] = 1.0  # looks at the image
        scores = giou(maps, LAYOUT, blur_sigma=0)
        self.assertEqual(set(scores), {"image", "a", "b"})
        self.assertEqual(scores["b"].tolist(), [1.0, 0.0, 0.0])
        self.assertEqual(scores["a"].tolist(), [0.0, 1.0, 0.0])
        self.assertEqual(scores["image"].tolist(), [0.0, 0.0, 0.125])

    def test_no_pictures_gives_empty_arrays(self):
        scores = giou(np.zeros((0, 10, 10)), LAYOUT)
        self.assertEqual(len(scores["image"]), 0)


class TestSummarize(unittest.TestCase):
    def setUp(self):
        self.scores = {"b": np.array([0.4, 0.2, 0.1, 0.3])}
        self.labels = [1, 1, 0, 0]

    def test_averages_over_all_cases_and_controls(self):
        row = summarize(self.scores, self.labels)["b"]
        self.assertAlmostEqual(row["all"], 0.25)
        self.assertAlmostEqual(row["cases"], 0.3)
        self.assertAlmostEqual(row["controls"], 0.2)
        self.assertAlmostEqual(row["cases_minus_controls"], 0.1)

    def test_labels_can_be_floats_in_a_column(self):
        labels = np.array([[1.0], [1.0], [0.0], [0.0]])
        row = summarize(self.scores, labels)["b"]
        self.assertAlmostEqual(row["cases"], 0.3)

    def test_a_group_with_no_pictures_is_nan(self):
        row = summarize(self.scores, [1, 1, 1, 1])["b"]
        self.assertTrue(np.isnan(row["controls"]))
        self.assertTrue(np.isnan(row["cases_minus_controls"]))

    def test_wrong_number_of_labels_raises(self):
        with self.assertRaises(ValueError):
            summarize(self.scores, [1, 0])


if __name__ == "__main__":
    unittest.main()
