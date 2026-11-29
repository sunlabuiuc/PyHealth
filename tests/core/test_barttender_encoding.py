"""Tests for the Barttender bar encoding (pyhealth/tasks/barttender_encoding.py).

Each test name states the rule from the paper that it checks.
Paper: Singla, Isaac, and Patel. "Barttender: An approachable & interpretable
way to compare medical imaging and non-imaging data." ML4H 2025.
https://proceedings.mlr.press/v259/singla25a.html

Authors:
    <Your Name> (<gt-username>), <Partner Name> (<gt-username>)

Everything is tiny and synthetic, so the file runs in milliseconds.
"""

import unittest

import numpy as np
from PIL import Image

from pyhealth.tasks.barttender_encoding import (
    bar_to_number,
    categorical_to_number,
    check_bars,
    draw_barttender,
    fit_quantiles,
    get_layout,
    learns_from_data,
    number_to_color,
    quantile_to_number,
    scaled_to_number,
)

MISSING_VALUES = [None, "", "  ", "nan", "NaN", float("nan")]
AGE = {"name": "age", "type": "numeric", "max": 100}
SEX = {"name": "sex", "type": "categorical", "labels": ["F", "M"]}
BMI = {"name": "bmi", "type": "numeric"}


class TestScaledToNumber(unittest.TestCase):
    def test_value_is_divided_by_the_max(self):
        self.assertAlmostEqual(scaled_to_number(57, 100), 0.57)
        self.assertAlmostEqual(scaled_to_number("42", 100), 0.42)
        self.assertAlmostEqual(scaled_to_number(5, 20), 0.25)

    def test_values_above_the_max_become_1(self):
        self.assertEqual(scaled_to_number(101, 100), 1.0)
        self.assertEqual(scaled_to_number(411, 100), 1.0)

    def test_negative_values_become_0(self):
        self.assertEqual(scaled_to_number(-3, 100), 0.0)

    def test_missing_value_is_none(self):
        for value in MISSING_VALUES + ["abc"]:
            self.assertIsNone(scaled_to_number(value, 100), value)


class TestCategoricalToNumber(unittest.TestCase):
    def test_two_labels_are_0_2_and_1_0(self):
        self.assertEqual(categorical_to_number("F", ["F", "M"]), 0.2)
        self.assertEqual(categorical_to_number("M", ["F", "M"]), 1.0)

    def test_two_labels_work_for_any_pair(self):
        self.assertEqual(categorical_to_number("yes", ["no", "yes"]), 1.0)
        self.assertEqual(categorical_to_number("no", ["no", "yes"]), 0.2)

    def test_three_or_more_labels_are_equally_spaced_and_the_last_is_1(self):
        labels = ["a", "b", "c", "d"]
        numbers = [categorical_to_number(label, labels) for label in labels]
        np.testing.assert_allclose(numbers, [0.25, 0.5, 0.75, 1.0])

    def test_custom_numbers_can_be_given(self):
        labels = ["never", "former", "current"]
        result = categorical_to_number("former", labels, numbers=[0.1, 0.4, 0.9])
        self.assertEqual(result, 0.4)

    def test_capitalization_and_spaces_do_not_matter(self):
        self.assertEqual(categorical_to_number(" f ", ["F", "M"]), 0.2)

    def test_missing_or_unknown_label_is_none(self):
        for value in MISSING_VALUES + ["X"]:
            self.assertIsNone(categorical_to_number(value, ["F", "M"]), value)


class TestQuantileToNumber(unittest.TestCase):
    def setUp(self):
        self.training = fit_quantiles([10, 20, 30, 40])

    def test_training_values_are_sorted_and_missing_ones_skipped(self):
        values = fit_quantiles([3, None, "", 1, float("nan"), 2])
        self.assertEqual(values.tolist(), [1.0, 2.0, 3.0])

    def test_no_usable_training_values_raises(self):
        with self.assertRaises(ValueError):
            fit_quantiles([None, "", float("nan")])

    def test_the_middle_value_is_0_5(self):
        self.assertEqual(quantile_to_number(25, self.training), 0.5)

    def test_bigger_values_get_bigger_numbers_between_0_and_1(self):
        values = [-5, 10, 15, 20, 25, 30, 35, 40, 100]
        numbers = [quantile_to_number(v, self.training) for v in values]
        self.assertEqual(numbers, sorted(numbers))
        self.assertEqual(numbers[0], 0.0)
        self.assertEqual(numbers[-1], 1.0)

    def test_one_huge_outlier_does_not_squash_the_others(self):
        training = fit_quantiles(list(range(100)) + [10**6])
        self.assertLess(quantile_to_number(99, training), 1.0)
        self.assertGreater(quantile_to_number(50, training), 0.45)

    def test_equal_values_share_the_middle_rank(self):
        training = fit_quantiles([5, 5, 5, 5])
        self.assertEqual(quantile_to_number(5, training), 0.5)

    def test_missing_value_is_none(self):
        self.assertIsNone(quantile_to_number(None, self.training))


class TestBarToNumber(unittest.TestCase):
    def test_numeric_bar_with_a_max_is_divided_by_it(self):
        self.assertAlmostEqual(bar_to_number(AGE, 50), 0.5)

    def test_numeric_bar_without_a_max_uses_quantiles(self):
        training = fit_quantiles([1, 2, 3])
        self.assertEqual(bar_to_number(BMI, 2, training), 0.5)

    def test_numeric_bar_without_a_max_needs_training_values(self):
        with self.assertRaises(ValueError):
            bar_to_number(BMI, 25)

    def test_categorical_bar_uses_its_labels(self):
        self.assertEqual(bar_to_number(SEX, "M"), 1.0)
        race = {"name": "race", "type": "categorical", "labels": ["a", "b", "c"]}
        self.assertAlmostEqual(bar_to_number(race, "b"), 2 / 3)

    def test_unknown_type_raises(self):
        with self.assertRaises(ValueError):
            bar_to_number({"name": "x", "type": "oops"}, 1)

    def test_only_quantile_bars_learn_from_the_data(self):
        self.assertTrue(learns_from_data(BMI))
        self.assertFalse(learns_from_data(AGE))
        self.assertFalse(learns_from_data(SEX))


class TestCheckBars(unittest.TestCase):
    def test_good_bars_pass(self):
        check_bars([AGE, SEX, BMI])

    def test_bad_bars_raise(self):
        bad_lists = [
            [],
            [AGE, AGE],  # same name twice
            [{"name": "image", "type": "numeric"}],  # 'image' is taken
            [{"type": "numeric"}],  # no name
            [{"name": "x", "type": "oops"}],
            [{"name": "x"}],  # no type
            [{"name": "x", "type": "numeric", "max": 0}],
            [{"name": "x", "type": "categorical", "labels": ["a"]}],
            [{"name": "x", "type": "categorical"}],  # no labels
            [
                {
                    "name": "x",
                    "type": "categorical",
                    "labels": ["a", "b"],
                    "numbers": [0],  # one number for two labels
                }
            ],
            [
                {
                    "name": "x",
                    "type": "categorical",
                    "labels": ["a", "b"],
                    "numbers": [0.5, 2.0],
                }
            ],
        ]
        for bars in bad_lists:
            with self.assertRaises(ValueError, msg=str(bars)):
                check_bars(bars)


class TestNumberToColor(unittest.TestCase):
    def test_0_is_white_and_1_is_black(self):
        self.assertEqual(number_to_color(0.0).tolist(), [1.0, 1.0, 1.0])
        self.assertEqual(number_to_color(1.0).tolist(), [0.0, 0.0, 0.0])

    def test_in_between_is_gray(self):
        self.assertEqual(number_to_color(0.5).tolist(), [0.5, 0.5, 0.5])

    def test_missing_is_red(self):
        self.assertEqual(number_to_color(None).tolist(), [1.0, 0.0, 0.0])


class TestGetLayout(unittest.TestCase):
    def test_zero_area_regions_raise(self):
        with self.assertRaisesRegex(ValueError, "space for every region"):
            get_layout(["age", "sex"], image_size=10, bar_fraction=0.01)
        with self.assertRaisesRegex(ValueError, "space for every region"):
            get_layout(["a", "b", "c"], image_size=2, bar_fraction=0.5)

    def test_image_is_on_top_and_bars_are_side_by_side_below(self):
        layout = get_layout(["age", "sex"], image_size=10)
        self.assertEqual(layout["image"], (0, 8, 0, 10))
        self.assertEqual(layout["age"], (8, 10, 0, 5))
        self.assertEqual(layout["sex"], (8, 10, 5, 10))

    def test_bars_take_about_20_percent_of_the_picture(self):
        layout = get_layout(["age", "sex"], image_size=224)
        image_height = layout["image"][1]
        self.assertAlmostEqual(1 - image_height / 224, 0.2, delta=0.01)

    def test_bar_order_follows_the_names_given(self):
        layout = get_layout(["sex", "age"], image_size=10)
        self.assertLess(layout["sex"][2], layout["age"][2])

    def test_every_pixel_belongs_to_exactly_one_region(self):
        layout = get_layout(["age", "sex", "extra"], image_size=224)
        count = np.zeros((224, 224), dtype=int)
        for row_start, row_end, col_start, col_end in layout.values():
            count[row_start:row_end, col_start:col_end] += 1
        self.assertTrue(np.all(count == 1))

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            get_layout([])
        with self.assertRaises(ValueError):
            get_layout(["age", "age"])
        with self.assertRaises(ValueError):
            get_layout(["image"])
        with self.assertRaises(ValueError):
            get_layout(["age"], bar_fraction=1.0)


class TestDrawBarttender(unittest.TestCase):
    def setUp(self):
        self.gray_image = Image.new("L", (6, 4), color=128)

    def test_blank_mode_has_a_white_image_and_the_bars(self):
        picture = draw_barttender(
            None, [0.0, 1.0], ["age", "sex"], mode="blank", image_size=10
        )
        layout = get_layout(["age", "sex"], image_size=10)
        self.assertEqual(picture.shape, (10, 10, 3))
        row_start, row_end, col_start, col_end = layout["image"]
        self.assertTrue(np.all(picture[row_start:row_end, col_start:col_end] == 1.0))
        row_start, row_end, col_start, col_end = layout["age"]
        self.assertTrue(np.all(picture[row_start:row_end, col_start:col_end] == 1.0))
        row_start, row_end, col_start, col_end = layout["sex"]
        self.assertTrue(np.all(picture[row_start:row_end, col_start:col_end] == 0.0))

    def test_missing_value_is_drawn_as_a_red_bar(self):
        picture = draw_barttender(
            None, [0.5, None], ["age", "sex"], mode="blank", image_size=10
        )
        layout = get_layout(["age", "sex"], image_size=10)
        row_start, row_end, col_start, col_end = layout["sex"]
        red_bar = picture[row_start:row_end, col_start:col_end]
        self.assertTrue(np.all(red_bar == [1.0, 0.0, 0.0]))

    def test_image_mode_puts_the_image_above_the_bars(self):
        picture = draw_barttender(
            self.gray_image, [1.0], ["age"], mode="image", image_size=10
        )
        layout = get_layout(["age"], image_size=10)
        row_start, row_end, col_start, col_end = layout["image"]
        image_part = picture[row_start:row_end, col_start:col_end]
        np.testing.assert_allclose(image_part, 128 / 255, atol=1e-6)
        row_start, row_end, col_start, col_end = layout["age"]
        self.assertTrue(np.all(picture[row_start:row_end, col_start:col_end] == 0.0))

    def test_image_and_blank_modes_have_identical_bars(self):
        names = ["age", "sex"]
        layout = get_layout(names, image_size=20)
        with_image = draw_barttender(
            self.gray_image, [0.3, None], names, mode="image", image_size=20
        )
        blank = draw_barttender(None, [0.3, None], names, mode="blank", image_size=20)
        for name in names:
            row_start, row_end, col_start, col_end = layout[name]
            np.testing.assert_array_equal(
                with_image[row_start:row_end, col_start:col_end],
                blank[row_start:row_end, col_start:col_end],
            )

    def test_image_only_mode_is_just_the_image(self):
        picture = draw_barttender(
            self.gray_image, [], [], mode="image_only", image_size=12
        )
        self.assertEqual(picture.shape, (12, 12, 3))
        np.testing.assert_allclose(picture, 128 / 255, atol=1e-6)

    def test_swapping_the_names_swaps_the_bars(self):
        age_first = draw_barttender(
            None, [0.0, 1.0], ["age", "sex"], mode="blank", image_size=10
        )
        sex_first = draw_barttender(
            None, [1.0, 0.0], ["sex", "age"], mode="blank", image_size=10
        )
        self.assertFalse(np.array_equal(age_first, sex_first))
        self.assertTrue(np.array_equal(age_first[9, ::-1], sex_first[9]))

    def test_same_input_gives_the_same_picture(self):
        first = draw_barttender(self.gray_image, [0.2], ["age"], image_size=10)
        second = draw_barttender(self.gray_image, [0.2], ["age"], image_size=10)
        np.testing.assert_array_equal(first, second)

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            draw_barttender(None, [0.1], ["age"], mode="image")  # no image
        with self.assertRaises(ValueError):
            draw_barttender(None, [], [], mode="image_only")  # no image
        with self.assertRaises(ValueError):
            draw_barttender(self.gray_image, [0.1], ["age", "sex"])  # count mismatch
        with self.assertRaises(ValueError):
            draw_barttender(self.gray_image, [0.1], ["age"], mode="oops")


if __name__ == "__main__":
    unittest.main()
