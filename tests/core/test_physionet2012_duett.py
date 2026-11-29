"""Fast synthetic DuETT preprocessing tests; no downloads or patient data.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

import copy
import functools
import json
import operator
import os
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl

from pyhealth.data import Patient
from pyhealth.datasets import (
    BaseDataset,
    PhysioNet2012Dataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.datasets.physionet2012 import (
    EVENTS_CSV,
    PATIENTS_CSV,
    prepare_physionet2012,
    validate_physionet2012,
)
from pyhealth.tasks import (
    DuETTPreprocessor,
    PhysioNet2012DuETTMortality,
    build_duett_sample,
    duett_patient_split,
)
from pyhealth.tasks.physionet2012_duett import DUETT_STATIC_FEATURES, DUETT_VARIABLES


def _sample(pid="p1", value=10.0):
    result = build_duett_sample(
        [0, 90, 180],
        ["HR"] * 3,
        [value, value + 2, 0],
        n_bins=2,
        observation_hours=3,
        variables=["HR", "Temp"],
    )
    return {"patient_id": pid, **result, "static": np.full(8, np.nan), "mortality": 0}


def _patient(label=1, icu=3, gender=1, observations=None, patient_id="100001"):
    if observations is None:
        observations = [
            (10, "HR", 70),
            (10, "HR", 80),
            (90, "HR", 90),
            (2880, "MechVent", 0),
            (180, "Weight", 100),
        ]
    origin = datetime(2012, 1, 1)
    rows = [
        {
            "patient_id": patient_id,
            "event_type": "patients",
            "timestamp": origin,
            "_source_row": 0,
            "patients/weight": 80.0,
            "patients/age": 60.0,
            "patients/gender": gender,
            "patients/height": -1.0,
            "patients/icutype": icu,
            "patients/in_hospital_death": label,
            "patients/saps_i": 999,
            "patients/survival": 123,
        }
    ]
    rows += [
        {
            "patient_id": patient_id,
            "event_type": "events",
            "timestamp": origin + timedelta(minutes=time),
            "_source_row": i,
            "events/minutes": time,
            "events/parameter": name,
            "events/value": value,
        }
        for i, (time, name, value) in enumerate(observations)
    ]
    return Patient(patient_id, pl.DataFrame(rows, infer_schema_length=None))


def _write_root(root):
    folder = root / "set-a"
    folder.mkdir(parents=True)
    for pid, observations in [
        (100001, "00:10,HR,70\n00:10,HR,80\n"),
        (100002, "01:30,MechVent,0\n"),
        (100003, "00:10,HR,-1\n"),
    ]:
        (folder / f"{pid}.txt").write_text(
            f"Time,Parameter,Value\n00:00,RecordID,{pid}\n00:00,Age,60\n"
            "00:00,Gender,1\n00:00,Height,-1\n00:00,ICUType,3\n00:00,Weight,80\n"
            + observations,
            encoding="utf-8",
        )
    (root / "Outcomes-a.txt").write_text(
        "RecordID,In-hospital_death\n100001,1\n100002,0\n100003,0\n",
        encoding="utf-8",
    )


class TestDuETTBinning(unittest.TestCase):
    def test_last_value_boundary_and_source_order_ties(self):
        sample = build_duett_sample(
            [90, 5, 5, 180, 181, -1],
            ["HR"] * 6,
            [90, 70, 80, 0, 99, 98],
            n_bins=2,
            observation_hours=3,
            variables=["HR"],
        )
        np.testing.assert_array_equal(sample["values"][:, 0], [80, 0])
        np.testing.assert_array_equal(sample["counts"][:, 0], [2, 2])
        np.testing.assert_allclose(sample["bin_times"], [1.5 / 24, 3 / 24])

    def test_filters_invalid_measurements_and_retains_observed_zero(self):
        sample = build_duett_sample(
            [0, 1, 2, 3, 4, 5, np.nan, 6],
            ["MechVent", "HR", "HR", "HR", "", "SAPS-I", "HR", "HR"],
            [0, -1, -2, np.inf, 4, 999, 30, np.nan],
        )
        self.assertEqual(sample["counts"].sum(), 1)
        self.assertEqual(sample["counts"][0, DUETT_VARIABLES.index("MechVent")], 1)
        self.assertEqual(sample["values"].sum(), 0)

    def test_empty_policy(self):
        self.assertIsNone(build_duett_sample([], [], []))
        kept = build_duett_sample([], [], [], keep_empty=True)
        self.assertEqual(kept["counts"].sum(), 0)
        self.assertEqual(kept["bin_times"][-1], 2)

    def test_feature_dimensions_and_weight_policy(self):
        self.assertEqual(len(DUETT_VARIABLES), 36)
        self.assertEqual(len(DUETT_STATIC_FEATURES), 8)
        self.assertIn("MechVent", DUETT_VARIABLES)
        self.assertNotIn("Weight", DUETT_VARIABLES)

    def test_missingness_is_before_aggregation_and_does_not_change_global_rng(self):
        np.random.seed(123)
        before = np.random.get_state()
        found_earlier = False
        for seed in range(30):
            sample = build_duett_sample(
                [5, 10],
                ["HR"] * 2,
                [70, 80],
                missingness_rate=0.5,
                corruption_seed=seed,
                patient_id="p",
                keep_empty=True,
            )
            found_earlier |= sample["values"][0, DUETT_VARIABLES.index("HR")] == 70
        self.assertTrue(found_earlier)
        after = np.random.get_state()
        np.testing.assert_array_equal(before[1], after[1])
        self.assertEqual(before[2:], after[2:])

    def test_corruption_reproducibility_across_bins_and_rates(self):
        kwargs = {
            "minutes": np.arange(100),
            "parameters": ["HR"] * 100,
            "values": np.arange(100),
            "corruption_seed": 3,
            "patient_id": "p",
        }
        a = build_duett_sample(**kwargs, n_bins=32, missingness_rate=0.3)
        b = build_duett_sample(**kwargs, n_bins=16, missingness_rate=0.3)
        c = build_duett_sample(**kwargs, n_bins=32, missingness_rate=0.5)
        self.assertEqual(a["counts"].sum(), b["counts"].sum())
        self.assertLessEqual(c["counts"].sum(), a["counts"].sum())
        np.testing.assert_array_equal(
            a["values"],
            build_duett_sample(**kwargs, n_bins=32, missingness_rate=0.3)["values"],
        )

    def test_input_validation(self):
        for kwargs in (
            {"n_bins": 0},
            {"n_bins": 1.5},
            {"observation_hours": 49},
            {"missingness_rate": 1.1},
            {"corruption_seed": -1},
            {"variables": ["HR", "HR"]},
            {"variables": ["RecordID"]},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                build_duett_sample([], [], [], **kwargs)
        with self.assertRaises(ValueError):
            build_duett_sample([0], [], [])


class TestDuETTTask(unittest.TestCase):
    def test_task_preprocessor_and_batch_integration(self):
        task = PhysioNet2012DuETTMortality()
        raw = [
            task(_patient(label=1))[0],
            task(_patient(label=0, patient_id="100002"))[0],
        ]
        prep = DuETTPreprocessor().fit(raw[:1])
        samples = create_sample_dataset(
            [prep.transform(s) for s in raw], task.input_schema, task.output_schema
        )
        batch = next(iter(get_dataloader(samples, batch_size=2)))
        self.assertEqual(tuple(batch["values"].shape), (2, 32, 36))
        self.assertEqual(tuple(batch["mortality"].shape), (2, 1))
        self.assertEqual(float(batch["counts"][0, 0, DUETT_VARIABLES.index("HR")]), 2)
        self.assertTrue(np.isfinite(batch["values"].numpy()).all())

    def test_patient_labels_static_and_no_outcome_leakage(self):
        task = PhysioNet2012DuETTMortality()
        sample = task(_patient())[0]
        self.assertEqual(sample["patient_id"], "100001")
        self.assertEqual(sample["mortality"], 1)
        self.assertEqual(sample["values"].shape, (32, 36))
        self.assertEqual(sample["counts"].sum(), 4)
        np.testing.assert_array_equal(
            sample["static"][[0, 1, 2, 4, 5, 6, 7]], [80, 60, 1, 0, 0, 1, 0]
        )
        self.assertTrue(np.isnan(sample["static"][3]))
        self.assertEqual(
            set(sample),
            {"patient_id", "values", "counts", "bin_times", "static", "mortality"},
        )

    def test_nonbinary_unknown_and_infinite_labels_are_skipped(self):
        for label in (0.5, -1, None, np.nan, np.inf, 2):
            with self.subTest(label=label):
                self.assertEqual(
                    PhysioNet2012DuETTMortality()(_patient(label=label)), []
                )

    def test_missing_categorical_descriptors_remain_missing_until_transform(self):
        sample = PhysioNet2012DuETTMortality()(_patient(icu=-1, gender=-1))[0]
        self.assertTrue(np.isnan(sample["static"][[2, 4, 5, 6, 7]]).all())

    def test_fully_corrupted_cohort_keeps_static_and_labels(self):
        patient = _patient()
        clean = PhysioNet2012DuETTMortality()(patient)[0]
        corrupt = PhysioNet2012DuETTMortality(missingness_rate=1, keep_empty=True)(
            patient
        )[0]
        self.assertEqual(corrupt["counts"].sum(), 0)
        np.testing.assert_array_equal(clean["static"], corrupt["static"])
        self.assertEqual(clean["mortality"], corrupt["mortality"])
        self.assertEqual(PhysioNet2012DuETTMortality()(_patient(observations=[])), [])


class TestDuETTNormalization(unittest.TestCase):
    def prep(self, clip=None):
        return DuETTPreprocessor(
            n_bins=2, observation_hours=3, variables=["HR", "Temp"], clip=clip
        )

    def test_training_only_stats_and_missingness(self):
        training = _sample()
        training["static"][0] = 80
        prep = self.prep().fit([training])
        # Last values are [10, 0]; the measured zero participates in fitting.
        np.testing.assert_array_equal(prep.to_dict()["center"], [5, 0])
        np.testing.assert_array_equal(prep.to_dict()["scale"], [5, 1])
        heldout = _sample("test", 1000)
        transformed = prep.transform(heldout)
        np.testing.assert_array_equal(transformed["values"][:, 0], [199, -1])
        self.assertEqual(transformed["values"][:, 1].sum(), 0)
        self.assertTrue(np.isfinite(transformed["static"]).all())
        self.assertEqual(prep.to_dict()["training_patient_ids"], ["p1"])

    def test_clipping_constant_features_and_no_input_mutation(self):
        training, heldout = _sample(), _sample("test", 1000)
        original = copy.deepcopy(heldout)
        prep = self.prep(clip=5).fit([training])
        transformed = prep.transform(heldout)
        self.assertEqual(transformed["values"][0, 0], 5)
        for key in ("values", "counts", "static", "bin_times"):
            np.testing.assert_array_equal(heldout[key], original[key])
            self.assertFalse(np.shares_memory(transformed[key], heldout[key]))

    def test_json_checkpoint_round_trip(self):
        prep = self.prep().fit([_sample()])
        restored = DuETTPreprocessor.from_dict(json.loads(json.dumps(prep.to_dict())))
        for key in ("values", "counts", "static", "bin_times"):
            np.testing.assert_array_equal(
                prep.transform(_sample())[key], restored.transform(_sample())[key]
            )
        broken = prep.to_dict()
        broken["scale"][0] = 0
        with self.assertRaises(ValueError):
            DuETTPreprocessor.from_dict(broken)

    def test_fitting_and_schema_errors(self):
        with self.assertRaises(RuntimeError):
            self.prep().transform(_sample())
        with self.assertRaises(ValueError):
            self.prep().fit([])
        with self.assertRaises(ValueError):
            self.prep().fit([_sample(), _sample()])
        for field, value in (
            ("counts", np.full((2, 2), -1)),
            ("values", np.zeros((3, 2))),
            ("bin_times", np.array([1, 2])),
        ):
            sample = _sample()
            sample[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.prep().fit([sample])


class TestDuETTSplits(unittest.TestCase):
    def test_stratification_order_independence_and_training_cap(self):
        samples = [{"patient_id": str(i), "mortality": i % 2} for i in range(80)]
        full = duett_patient_split(samples, seed=9, train_limit=None)
        capped = duett_patient_split(reversed(samples), seed=9, train_limit=10)
        self.assertEqual(capped["val"], full["val"])
        self.assertEqual(capped["test"], full["test"])
        self.assertEqual(len(capped["train"]), 10)
        self.assertEqual(
            sorted(capped["train"] + capped["unused_train"]), full["train"]
        )
        all_ids = functools.reduce(operator.iadd, capped.values(), [])
        self.assertEqual(len(set(all_ids)), len(samples))
        self.assertEqual(len(all_ids), len(samples))
        for part in ("train", "val", "test"):
            self.assertEqual({int(pid) % 2 for pid in capped[part]}, {0, 1})

    def test_duplicate_labels_and_invalid_configuration(self):
        for rows in (
            [{"patient_id": "a", "mortality": 0}] * 2,
            [{"patient_id": "a", "mortality": 0.5}],
        ):
            with self.assertRaises(ValueError):
                duett_patient_split(rows)
        with self.assertRaises(ValueError):
            duett_patient_split([], train_limit=1)


class TestPhysioNetDuETTSourceValidation(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        _write_root(self.root)

    def load(self, sets=("a",)):
        # Exercise real source validation/preparation without starting Dask.
        # The full unmocked path is exercised by the runnable synthetic example.
        with patch.object(BaseDataset, "__init__", return_value=None):
            return PhysioNet2012Dataset(str(self.root), sets=sets, validate=True)

    def test_valid_sources_and_negative_value_report(self):
        report = validate_physionet2012(self.root, sets=["a"])
        self.assertEqual(report["records"], 3)
        self.assertEqual(report["sets"]["a"]["negative_dynamic_rows"], 1)

    def test_bad_records_fail_with_source_context(self):
        path = self.root / "set-a" / "100001.txt"
        original = path.read_text()
        for bad in (
            "xx:10,HR,1",
            "00:60,HR,1",
            "48:01,HR,1",
            "00:10,HR,nan",
            "00:10,HR",
            "00:00,RecordID,100001",
        ):
            path.write_text(original + bad + "\n")
            with (
                self.subTest(row=bad),
                self.assertRaisesRegex(ValueError, "100001.txt"),
            ):
                validate_physionet2012(self.root, sets=["a"])

    def test_record_filename_and_label_integrity(self):
        path = self.root / "Outcomes-a.txt"
        for contents in (
            "RecordID,In-hospital_death\n100001,0.5\n",
            "RecordID,In-hospital_death\n100001,1\n100001,0\n",
            "RecordID,In-hospital_death\n100001,1\n",
            "bad,columns\n1,0\n",
        ):
            path.write_text(contents)
            with self.assertRaises(ValueError):
                validate_physionet2012(self.root, sets=["a"])

    def test_missing_outcomes_and_sets(self):
        with self.assertRaises(FileNotFoundError):
            validate_physionet2012(self.root, sets=["b"])
        (self.root / "Outcomes-a.txt").unlink()
        with self.assertRaises(FileNotFoundError):
            validate_physionet2012(self.root, sets=["a"])

    def test_loader_rebuilds_missing_or_stale_generated_tables(self):
        # Strict mode must rebuild stale tables from the validated raw sources.
        for name in (
            "physionet2012-pyhealth-events.csv",
            "physionet2012-pyhealth-patients.csv",
        ):
            (self.root / name).write_text("stale\n")
        dataset = self.load()
        self.assertEqual(dataset.validation_report["records"], 3)
        events = pl.read_csv(self.root / EVENTS_CSV)
        self.assertEqual(
            events.filter(pl.col("parameter") == "HR")["value"].to_list(), [70, 80, -1]
        )
        (self.root / EVENTS_CSV).unlink()
        self.load()
        self.assertEqual(pl.read_csv(self.root / EVENTS_CSV).height, events.height)

    def test_unchanged_sources_preserve_csv_timestamps(self):
        self.load()
        paths = [self.root / name for name in (EVENTS_CSV, PATIENTS_CSV)]
        before = [(p.stat().st_mtime_ns, p.read_bytes()) for p in paths]
        with patch("pyhealth.datasets.physionet2012.prepare_physionet2012") as prepare:
            self.load()
            prepare.assert_not_called()
        self.assertEqual(
            before, [(p.stat().st_mtime_ns, p.read_bytes()) for p in paths]
        )

    def test_modified_raw_measurement_or_outcome_rebuilds(self):
        self.load()
        path = self.root / "set-a/100001.txt"
        path.write_text(path.read_text() + "00:20,HR,95\n")
        self.load()
        events = pl.read_csv(self.root / EVENTS_CSV)
        self.assertEqual(
            events.filter(pl.col("parameter") == "HR")["value"].to_list(),
            [70, 80, 95, -1],
        )
        outcome = self.root / "Outcomes-a.txt"
        before = outcome.stat()
        outcome.write_text(outcome.read_text().replace("100001,1", "100001,0"))
        os.utime(outcome, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000))
        self.load()
        self.assertEqual(
            pl.read_csv(self.root / PATIENTS_CSV)["in_hospital_death"].sum(), 0
        )

    def test_added_and_deleted_sources_are_detected_even_with_old_timestamps(self):
        self.load()
        added = self.root / "set-a/100004.txt"
        added.write_text(
            (self.root / "set-a/100003.txt").read_text().replace("100003", "100004")
        )
        outcome = self.root / "Outcomes-a.txt"
        original, stat = outcome.read_text(), outcome.stat()
        outcome.write_text(original + "100004,0\n")
        os.utime(outcome, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.load()
        self.assertEqual(pl.read_csv(self.root / PATIENTS_CSV).height, 4)
        added.unlink()
        outcome.write_text(original)
        os.utime(outcome, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        self.load()
        self.assertEqual(pl.read_csv(self.root / PATIENTS_CSV).height, 3)

    def test_selected_source_sets_change_generated_cohort(self):
        folder = self.root / "set-b"
        folder.mkdir()
        (folder / "100004.txt").write_text(
            (self.root / "set-a/100003.txt").read_text().replace("100003", "100004")
        )
        (self.root / "Outcomes-b.txt").write_text(
            "RecordID,In-hospital_death\n100004,0\n"
        )
        for sets, expected in ((("a",), 3), (("a", "b"), 4), (("b",), 1)):
            with self.subTest(sets=sets):
                self.load(sets)
                self.assertEqual(pl.read_csv(self.root / PATIENTS_CSV).height, expected)

    def test_invalid_manifest_or_modified_tables_require_rebuilding(self):
        prepare_physionet2012(self.root, sets=["a"])
        for name in ("physionet2012-pyhealth-sources.json", PATIENTS_CSV):
            (self.root / name).write_text("invalid\n")
            self.load()
            self.assertEqual(pl.read_csv(self.root / PATIENTS_CSV).height, 3)

    def test_cached_tables_do_not_skip_source_validation(self):
        self.load()
        path = self.root / "Outcomes-a.txt"
        path.write_text(path.read_text().replace("100001,1", "100001,0.5"))
        with self.assertRaises(ValueError):
            self.load()


if __name__ == "__main__":
    unittest.main()
