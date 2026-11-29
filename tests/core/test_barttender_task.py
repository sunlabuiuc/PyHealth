"""Tests for BarttenderProcessor and BarttenderChestXray14Classification.

Paper: Singla, Isaac, and Patel. "Barttender: An approachable & interpretable
way to compare medical imaging and non-imaging data." ML4H 2025.
https://proceedings.mlr.press/v259/singla25a.html

Authors:
    <Your Name> (<gt-username>), <Partner Name> (<gt-username>)

Uses fake patients and tiny 8 x 6 pixel images in a temporary folder (no real
data). Pictures are 32 x 32 to keep the tests fast.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image

from pyhealth.tasks import BarttenderChestXray14Classification
from pyhealth.tasks.barttender_chestxray14 import BarttenderProcessor
from pyhealth.tasks.barttender_encoding import get_layout

SIZE = 32
AGE = {"name": "age", "type": "numeric", "max": 100}
SEX = {"name": "sex", "type": "categorical", "labels": ["F", "M"]}
BMI = {"name": "bmi", "type": "numeric"}


def fake_patient(events):
    """A stand-in for a Patient that holds ChestX-ray14 events."""
    return SimpleNamespace(patient_id="p1", get_events=lambda event_type: events)


def bar_of(picture, name, bars):
    """Cut one bar out of a (3, H, W) picture."""
    layout = get_layout([bar["name"] for bar in bars], SIZE)
    row_start, row_end, col_start, col_end = layout[name]
    return picture[:, row_start:row_end, col_start:col_end]


class TestBarttenderProcessor(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.mkdtemp()
        self.image_path = str(Path(self.folder) / "xray.png")
        Image.new("L", (8, 6), color=128).save(self.image_path)
        self.sample = {
            "image": self.image_path,
            "features": {"age": 80, "sex": "M"},
        }

    def tearDown(self):
        shutil.rmtree(self.folder, ignore_errors=True)

    def make(self, bars=(AGE, SEX), **kwargs):
        return BarttenderProcessor(list(bars), image_size=SIZE, **kwargs)

    def test_output_is_a_3_channel_picture_with_values_0_to_1(self):
        picture = self.make(mode="image").process(self.sample)
        self.assertEqual(tuple(picture.shape), (3, SIZE, SIZE))
        self.assertEqual(picture.dtype, torch.float32)
        self.assertGreaterEqual(float(picture.min()), 0.0)
        self.assertLessEqual(float(picture.max()), 1.0)

    def test_image_and_blank_modes_have_identical_bars(self):
        with_image = self.make(mode="image").process(self.sample)
        blank = self.make(mode="blank").process(self.sample)
        for name in ("age", "sex"):
            self.assertTrue(
                torch.equal(
                    bar_of(with_image, name, [AGE, SEX]),
                    bar_of(blank, name, [AGE, SEX]),
                )
            )

    def test_blank_mode_does_not_need_the_image_file(self):
        sample = {"image": "/no/such/file.png", "features": {"age": 5, "sex": "F"}}
        picture = self.make(mode="blank").process(sample)
        self.assertEqual(tuple(picture.shape), (3, SIZE, SIZE))

    def test_image_only_mode_is_just_the_image(self):
        processor = self.make(mode="image_only")
        picture = processor.process(self.sample)
        self.assertEqual(processor.layout, {"image": (0, SIZE, 0, SIZE)})
        self.assertTrue(torch.allclose(picture, torch.full_like(picture, 128 / 255)))

    def test_missing_age_is_drawn_as_a_red_bar(self):
        sample = {"features": {"age": None, "sex": "M"}}
        picture = self.make(mode="blank").process(sample)
        age_bar = bar_of(picture, "age", [AGE, SEX])
        self.assertTrue(torch.all(age_bar[0] == 1.0))  # red channel is on
        self.assertTrue(torch.all(age_bar[1:] == 0.0))  # green and blue are off

    def test_it_works_with_any_bars_not_just_age_and_sex(self):
        bars = [
            {"name": "smoker", "type": "categorical", "labels": ["no", "yes"]},
            {"name": "race", "type": "categorical", "labels": ["a", "b", "c"]},
        ]
        sample = {"features": {"smoker": "yes", "race": "b"}}
        picture = self.make(bars=bars, mode="blank").process(sample)
        smoker_bar = bar_of(picture, "smoker", bars)
        race_bar = bar_of(picture, "race", bars)
        self.assertTrue(torch.all(smoker_bar == 0.0))  # yes = 1.0 = black
        self.assertTrue(torch.allclose(race_bar, torch.tensor(1 - 2 / 3), atol=1e-6))

    def test_numeric_bar_without_a_max_ranks_values_among_training_values(self):
        processor = self.make(bars=[BMI], mode="blank")
        self.assertTrue(processor.learns_statistics)
        training = [{"f": {"features": {"bmi": b}}} for b in (10, 20, 30, 40)]
        processor.fit(training, "f")
        picture = processor.process({"features": {"bmi": 25}})
        # 25 is in the middle, so the number is 0.5 and the bar is mid-gray.
        bmi_bar = bar_of(picture, "bmi", [BMI])
        self.assertTrue(torch.allclose(bmi_bar, torch.tensor(0.5)))

    def test_numeric_bar_without_a_max_needs_fitting_first(self):
        processor = self.make(bars=[BMI], mode="blank")
        with self.assertRaises(ValueError):
            processor.process({"features": {"bmi": 25}})

    def test_fit_without_usable_values_names_the_bar(self):
        processor = self.make(bars=[BMI], mode="blank")
        with self.assertRaisesRegex(ValueError, "bmi"):
            processor.fit([{"f": {"features": {"bmi": None}}}], "f")

    def test_only_quantile_bars_learn_from_the_data(self):
        self.assertFalse(self.make(mode="blank").learns_statistics)
        self.assertTrue(self.make(bars=[AGE, BMI], mode="image").learns_statistics)
        self.assertFalse(self.make(bars=[BMI], mode="image_only").learns_statistics)

    def test_image_only_mode_works_with_an_unfitted_numeric_bar(self):
        sample = {"image": self.image_path, "features": {"bmi": 25}}
        picture = self.make(bars=[BMI], mode="image_only").process(sample)
        self.assertEqual(tuple(picture.shape), (3, SIZE, SIZE))

    def test_layout_matches_get_layout(self):
        processor = self.make(bars=[SEX, AGE], mode="blank")
        self.assertEqual(processor.layout, get_layout(["sex", "age"], SIZE))

    def test_missing_image_file_raises(self):
        sample = {"image": str(Path(self.folder) / "nope.png"), "features": {}}
        with self.assertRaises(FileNotFoundError):
            self.make(mode="image").process(sample)

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            self.make(mode="oops")
        with self.assertRaises(ValueError):
            self.make(bars=[])
        with self.assertRaises(ValueError):
            self.make(bars=[{"name": "x", "type": "oops"}])


class TestBarttenderChestXray14Classification(unittest.TestCase):
    def setUp(self):
        self.events = [
            {
                "path": "a.png",
                "patient_age": "57",
                "patient_sex": "M",
                "view_position": "PA",
                "cardiomegaly": "1",
            },
            {
                "path": "b.png",
                "patient_age": "",
                "patient_sex": "F",
                "view_position": "AP",
                "cardiomegaly": "0",
            },
        ]
        self.task = BarttenderChestXray14Classification("cardiomegaly")

    def test_one_sample_per_xray_with_label_and_raw_values(self):
        samples = self.task(fake_patient(self.events))
        self.assertEqual(len(samples), 2)
        self.assertEqual(
            samples[0],
            {
                "patient_id": "p1",
                "barttender": {
                    "image": "a.png",
                    "features": {"age": "57", "sex": "M"},
                },
                "label": 1,
            },
        )
        self.assertEqual(samples[1]["label"], 0)

    def test_missing_values_are_passed_on_to_be_drawn_red(self):
        samples = self.task(fake_patient(self.events))
        self.assertEqual(samples[1]["barttender"]["features"]["age"], "")
        events = [{"path": "a.png", "patient_sex": "M", "cardiomegaly": "0"}]
        features = self.task(fake_patient(events))[0]["barttender"]["features"]
        self.assertIsNone(features["age"])  # the age column is absent

    def test_view_positions_keeps_only_those_views(self):
        task = BarttenderChestXray14Classification(
            "cardiomegaly", view_positions=("PA",)
        )
        samples = task(fake_patient(self.events))
        self.assertEqual([s["barttender"]["image"] for s in samples], ["a.png"])

    def test_impossible_age_is_missing(self):
        for age in (411, -1, float("nan")):
            event = {**self.events[0], "patient_age": age}
            values = self.task(fake_patient([event]))[0]["barttender"]["features"]
            self.assertIsNone(values["age"])

    def test_distinct_features_are_required(self):
        for features in ((), ("age", "age")):
            with self.assertRaisesRegex(ValueError, "distinct features"):
                BarttenderChestXray14Classification("cardiomegaly", features=features)

    def test_features_sets_which_bars_and_in_what_order(self):
        task = BarttenderChestXray14Classification(
            "cardiomegaly", features=("sex", "age")
        )
        features = task(fake_patient(self.events))[0]["barttender"]["features"]
        self.assertEqual(list(features), ["sex", "age"])

    def test_patient_without_xrays_gives_no_samples(self):
        self.assertEqual(self.task(fake_patient([])), [])

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            BarttenderChestXray14Classification("not_a_disease")
        with self.assertRaises(ValueError):
            BarttenderChestXray14Classification("cardiomegaly", features=("race",))
        with self.assertRaises(ValueError):
            BarttenderChestXray14Classification("cardiomegaly", mode="oops")

    def test_schemas_tell_pyhealth_how_to_build_the_picture(self):
        task = BarttenderChestXray14Classification("cardiomegaly", mode="blank")
        processor_class, settings = task.input_schema["barttender"]
        self.assertIs(processor_class, BarttenderProcessor)
        self.assertEqual(settings["mode"], "blank")
        self.assertEqual(settings["bars"], [AGE, SEX])
        self.assertEqual(task.output_schema, {"label": "binary"})

    def test_different_settings_are_stored_so_caches_do_not_mix(self):
        # PyHealth builds the cache folder name from vars(task).
        blank = BarttenderChestXray14Classification("cardiomegaly", mode="blank")
        self.assertNotEqual(vars(self.task), vars(blank))

    def test_task_output_works_with_the_processor(self):
        folder = tempfile.mkdtemp()
        try:
            path = str(Path(folder) / "a.png")
            Image.new("L", (8, 6), color=200).save(path)
            self.events[0]["path"] = path
            task = BarttenderChestXray14Classification("cardiomegaly", image_size=SIZE)
            sample = task(fake_patient(self.events))[0]
            processor_class, settings = task.input_schema["barttender"]
            picture = processor_class(**settings).process(sample["barttender"])
            self.assertEqual(tuple(picture.shape), (3, SIZE, SIZE))
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
