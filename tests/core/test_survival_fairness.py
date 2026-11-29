# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""FLC dataset, survival fairness tasks and preprocessing on synthetic data."""

import csv
import math
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import (
    FLCDataset,
    Support2Dataset,
    prepare_flc_csv,
    prepare_support2_csv,
)
from pyhealth.datasets.flc import FLC_COLUMNS
from pyhealth.tasks import (
    SurvivalFairnessFLC,
    SurvivalFairnessSupport2,
    fit_survival_preprocessing,
    survival_split_ids,
)
from tests.core.survival_test_utils import threaded_csv_loading

CONFIGS = Path(__file__).parents[2] / "pyhealth/datasets/configs"


def flc_row(i, **overrides):
    values = {
        "age": str(60 + 5 * i),
        "sex": "F" if i % 2 else "M",
        "sample.yr": "1997",
        "kappa": str(1.0 + i),
        "lambda": "2.0",
        "flc.grp": str(i + 1),
        "creatinine": "NA" if i == 0 else "1.1",
        "mgus": "no",
        "futime": str(100 * i),  # the first patient has zero follow-up
        "death": "dead" if i % 2 else "alive",
        "chapter": "NA",
    }
    values.update(overrides)
    return values


def support_row(**overrides):
    values = {
        "age": "65",
        "sex": "female",
        "race": "white",
        "num.co": "2",
        "diabetes": "0",
        "dementia": "1",
        "ca": "metastatic",
        "meanbp": "90",
        "hrt": "80",
        "resp": "20",
        "temp": "37",
        "wblc": "",
        "sod": "140",
        "crea": "1.2",
        "d.time": "30",
        "death": "1",
    }
    values.update(overrides)
    return values


def patient(table, values, patient_id="p"):
    row = {
        "patient_id": patient_id,
        "event_type": table,
        "timestamp": datetime(2000, 1, 1),
    }
    row.update({f"{table}/{k}": v for k, v in values.items()})
    return Patient(patient_id, pl.DataFrame([row]))


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class TestPrepareFLC(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def read(self, path):
        with path.open(newline="") as stream:
            return list(csv.DictReader(stream))

    def test_csv_source_normalizes_labels_and_missing(self):
        source = self.root / "flchain.csv"
        write_csv(source, FLC_COLUMNS, [flc_row(0), flc_row(1, mgus="1")])
        rows = self.read(prepare_flc_csv(source, self.root / "out"))
        self.assertEqual([r["source_id"] for r in rows], ["flc_0", "flc_1"])
        self.assertEqual([r["death"] for r in rows], ["0", "1"])
        self.assertEqual([r["mgus"] for r in rows], ["0", "1"])
        self.assertEqual(rows[0]["creatinine"], "")

    def test_arff_source(self):
        source = self.root / "flchain.arff"
        header = ["@relation flchain"]
        header += [f"@attribute {name} string" for name in FLC_COLUMNS]
        values = flc_row(1, chapter="'External Causes'", creatinine="?")
        data = ",".join(values[name] for name in FLC_COLUMNS)
        source.write_text("\n".join([*header, "@data", data]) + "\n")
        rows = self.read(prepare_flc_csv(source, self.root / "out"))
        self.assertEqual(rows[0]["chapter"], "External Causes")
        self.assertEqual(rows[0]["creatinine"], "")

    def test_rejects_bad_input(self):
        source = self.root / "raw.csv"
        write_csv(source, FLC_COLUMNS, [flc_row(0, death="maybe")])
        with self.assertRaisesRegex(ValueError, "unknown death"):
            prepare_flc_csv(source, self.root / "out")
        write_csv(source, ["age"], [{"age": "1"}])
        with self.assertRaisesRegex(ValueError, "missing columns"):
            prepare_flc_csv(source, self.root / "out")
        write_csv(source, FLC_COLUMNS, [])
        with self.assertRaisesRegex(ValueError, "no data rows"):
            prepare_flc_csv(source, self.root / "out")

    def test_does_not_overwrite_source(self):
        source = self.root / "flc.csv"
        write_csv(source, FLC_COLUMNS, [flc_row(0)])
        with self.assertRaisesRegex(ValueError, "overwrite"):
            prepare_flc_csv(source, self.root)

    def test_dataset_rejects_duplicate_ids_and_tables(self):
        columns = ["source_id", *FLC_COLUMNS]
        rows = [{"source_id": "a", **flc_row(i)} for i in range(2)]
        write_csv(self.root / "flc.csv", columns, rows)
        with self.assertRaisesRegex(ValueError, "unique"):
            FLCDataset(root=str(self.root))
        with self.assertRaisesRegex(ValueError, "tables"):
            FLCDataset(root=str(self.root), tables=["other"])


class TestTasks(unittest.TestCase):
    def test_flc_features_labels_and_groups(self):
        row = flc_row(0, death="0", creatinine="1.4")
        sample = SurvivalFairnessFLC()(patient("flc", row))[0]
        self.assertEqual(sample["features"], [60.0, 1.4, 1.0, 1.0, 2.0, 1.0])
        self.assertEqual((sample["duration"], sample["event"]), ([0.0], [0.0]))
        self.assertEqual((sample["age_group"], sample["gender_group"]), (0, 1))

    def test_support_keeps_missing_and_codes_categories(self):
        sample = SurvivalFairnessSupport2()(patient("support2", support_row()))[0]
        features = dict(zip(SurvivalFairnessSupport2.features, sample["features"]))
        self.assertTrue(math.isnan(features["wblc"]))
        self.assertEqual(features["ca"], 2.0)
        # Age 65 belongs to the younger group, and enters the model as 0.
        self.assertEqual(features["age"], 0.0)
        self.assertEqual(
            [sample[k] for k in ("age_group", "gender_group", "race_group")],
            [0, 0, 1],
        )

    def test_support_race_group_and_feature(self):
        task = SurvivalFairnessSupport2()
        for race in ("black", "other", ""):
            sample = task(patient("support2", support_row(race=race)))[0]
            self.assertEqual(sample["race_group"], 0, race)
            self.assertEqual(sample["features"][2], 0.0, race)

    def test_imputation_uses_group_row_then_scales(self):
        n = len(SurvivalFairnessSupport2.features)
        medians = [[float(g)] * n for g in range(8)]
        task = SurvivalFairnessSupport2(medians, [1.0] * n, [2.0] * n)
        # Old (4), male (2), white (1): imputation row 7.
        row = support_row(age="80", sex="male")
        sample = task(patient("support2", row))[0]
        features = dict(zip(task.features, sample["features"]))
        self.assertEqual(features["wblc"], 3.0)
        self.assertEqual(features["age"], 0.0)
        self.assertEqual(sample["age_group"], 1)

    def test_scaling_without_imputation_rejects_missing(self):
        n = len(SurvivalFairnessSupport2.features)
        task = SurvivalFairnessSupport2(feature_mean=[0] * n, feature_scale=[1] * n)
        with self.assertRaisesRegex(ValueError, "impute_values"):
            task(patient("support2", support_row()))

    def test_invalid_records(self):
        task = SurvivalFairnessSupport2()
        for overrides in (
            {"d.time": "-1"},
            {"d.time": ""},
            {"death": "2"},
            {"sex": "x"},
            {"hrt": "high"},
            {"age": ""},
        ):
            with self.subTest(overrides), self.assertRaises(ValueError):
                task(patient("support2", support_row(**overrides)))

    def test_exclude_features_keeps_groups(self):
        task = SurvivalFairnessSupport2(exclude_features=("age", "sex", "race"))
        sample = task(patient("support2", support_row(age="80", sex="male")))[0]
        self.assertEqual(len(sample["features"]), 11)
        self.assertNotIn("age", task.features)
        self.assertEqual((sample["age_group"], sample["gender_group"]), (1, 1))
        self.assertEqual(sample["race_group"], 1)

    def test_continuous_age(self):
        task = SurvivalFairnessSupport2(binarize_age=False)
        sample = task(patient("support2", support_row(age="72.5")))[0]
        self.assertEqual(sample["features"][task.features.index("age")], 72.5)
        self.assertEqual(sample["age_group"], 1)

    def test_statistics_match_the_remaining_features(self):
        task = SurvivalFairnessFLC(
            feature_mean=[0] * 4,
            feature_scale=[1] * 4,
            exclude_features=("age", "sex"),
        )
        self.assertEqual(task.features, ("creatinine", "flc.grp", "kappa", "lambda"))
        for options in (
            {"exclude_features": ("height",)},
            {"exclude_features": SurvivalFairnessFLC.features},
            {
                "exclude_features": ("age",),
                "feature_mean": [0] * 6,
                "feature_scale": [1] * 6,
            },
        ):
            with self.assertRaises(ValueError):
                SurvivalFairnessFLC(**options)

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "both"):
            SurvivalFairnessFLC(feature_mean=[0] * 6)
        with self.assertRaisesRegex(ValueError, "positive"):
            SurvivalFairnessFLC(feature_mean=[0] * 6, feature_scale=[0] * 6)
        with self.assertRaisesRegex(ValueError, "shape"):
            SurvivalFairnessFLC(impute_values=[0.0] * 6)


class TestSplitAndFit(unittest.TestCase):
    def setUp(self):
        self.ids = [str(i) for i in range(50)]
        self.events = [i % 2 for i in range(50)]

    def test_split_is_fixed_test_and_varying_validation(self):
        first = survival_split_ids(self.ids, self.events, 0)
        second = survival_split_ids(self.ids[::-1], self.events[::-1], 1)
        self.assertEqual(first["test"], second["test"])
        self.assertNotEqual(set(first["val"]), set(second["val"]))
        self.assertEqual(first, survival_split_ids(self.ids, self.events, 0))
        self.assertEqual(
            sorted(i for part in first.values() for i in part), sorted(self.ids)
        )

    def test_split_is_stratified(self):
        split = survival_split_ids(self.ids, self.events, 0)
        for part in split.values():
            share = sum(int(i) % 2 for i in part) / len(part)
            self.assertAlmostEqual(share, 0.5, delta=0.1)

    def test_split_errors(self):
        for args, message in (
            ((["a", "a"], [0, 1], 0), "unique"),
            ((["a", "b"], [0], 0), "length"),
            ((["a", "b"], [0, 1], -1), "non-negative"),
        ):
            with self.assertRaisesRegex(ValueError, message):
                survival_split_ids(*args)

    def samples(self):
        values = [
            ("a", [1.0, 5.0], 0),
            ("b", [np.nan, 5.0], 0),
            ("c", [3.0, 5.0], 0),
            ("d", [10.0, 5.0], 1),
            ("e", [np.nan, 5.0], 1),
            ("held_out", [1000.0, 5.0], 1),
        ]
        return [{"patient_id": i, "features": x, "age_group": g} for i, x, g in values]

    def test_fit_group_medians_from_training_only(self):
        stats = fit_survival_preprocessing(self.samples(), list("abcde"))
        self.assertEqual(stats["impute_values"], [[2.0, 5.0], [10.0, 5.0]])
        self.assertEqual(stats["feature_mean"], [26 / 5, 5.0])
        self.assertEqual(stats["feature_scale"][1], 1.0)

    def test_fit_can_use_other_patients_for_medians(self):
        ids = [*"abcde", "held_out"]
        stats = fit_survival_preprocessing(self.samples(), list("abcde"), ids)
        self.assertEqual(stats["impute_values"][1][0], 505.0)

    def test_empty_group_uses_overall_median(self):
        stats = fit_survival_preprocessing(self.samples(), list("abc"))
        self.assertEqual(stats["impute_values"][1], [2.0, 5.0])

    def test_fit_errors(self):
        samples = [{"patient_id": "a", "features": [np.nan], "age_group": 0}]
        with self.assertRaisesRegex(ValueError, "in samples"):
            fit_survival_preprocessing(samples, ["b"])
        with self.assertRaisesRegex(ValueError, "every imputation"):
            fit_survival_preprocessing(samples, ["a"])


class TestPrepareSupport2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_names_leading_number(self):
        source = self.root / "raw.csv"
        source.write_text('age,death\n1,60,0\n2,"7,0",1\n')
        path = prepare_support2_csv(source, self.root / "out")
        with path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["sno"] for r in rows], ["1", "2"])
        self.assertEqual(rows[1]["age"], "7,0")

    def test_rejects_bad_layouts(self):
        source = self.root / "raw.csv"
        for text, message in (
            ("age,death\n60,0\n", "sno column"),
            ("age,death\n", "no data"),
            ("age\n1,60\n1,61\n", "unique"),
        ):
            source.write_text(text)
            with self.assertRaisesRegex(ValueError, message):
                prepare_support2_csv(source, self.root / "out")


class TestPipelines(unittest.TestCase):
    """CSV to model-ready samples through the real BaseDataset machinery."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def run_pipeline(self, dataset, task_class):
        raw = dataset.set_task(task_class(), num_workers=1)
        try:
            train = sorted(sample["patient_id"] for sample in raw)[:4]
            stats = fit_survival_preprocessing(raw, train)
        finally:
            raw.close()
        ready = dataset.set_task(task_class(**stats), num_workers=1)
        try:
            return train, list(ready)
        finally:
            ready.close()

    def check(self, samples, train_ids, width):
        self.assertEqual(len(samples), 5)
        x = np.stack([np.asarray(s["features"]) for s in samples])
        self.assertEqual(x.shape, (5, width))
        self.assertTrue(np.isfinite(x).all())
        train = [s for s in samples if s["patient_id"] in train_ids]
        means = np.stack([np.asarray(s["features"]) for s in train]).mean(axis=0)
        np.testing.assert_allclose(means, 0.0, atol=1e-5)
        self.assertTrue(all(s["age_group"] in (0, 1) for s in samples))

    def test_flc_end_to_end(self):
        source = self.root / "raw.csv"
        write_csv(source, FLC_COLUMNS, [flc_row(i) for i in range(5)])
        prepare_flc_csv(source, self.root)
        with threaded_csv_loading():
            dataset = FLCDataset(
                root=str(self.root), cache_dir=self.root / "cache", num_workers=1
            )
            train, samples = self.run_pipeline(dataset, SurvivalFairnessFLC)
        self.check(samples, train, 6)

    def test_support2_end_to_end(self):
        config = yaml.safe_load((CONFIGS / "support2.yaml").read_text())
        columns = ["sno", *config["tables"]["support2"]["attributes"]]
        rows = [
            {"sno": str(i), **support_row(age=str(55 + 5 * i), wblc=str(5 + i))}
            for i in range(5)
        ]
        for i, row in enumerate(rows):
            row["death"] = str(i % 2)
        rows[0]["wblc"] = ""  # one missing value to impute
        write_csv(self.root / "support2.csv", columns, rows)
        with threaded_csv_loading():
            dataset = Support2Dataset(
                root=str(self.root),
                tables=["support2"],
                cache_dir=self.root / "cache",
                num_workers=1,
            )
            train, samples = self.run_pipeline(dataset, SurvivalFairnessSupport2)
        self.check(samples, train, 14)


if __name__ == "__main__":
    unittest.main()
