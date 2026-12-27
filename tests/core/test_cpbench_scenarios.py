"""Deployment-shift scenarios: patient groups from registered axes and ShiftSplit."""

import gzip
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml

from pyhealth.benchmarks.cpbench.registry import load_specs
from pyhealth.benchmarks.cpbench.registry.datasets import DatasetRootError
from pyhealth.benchmarks.cpbench.scenarios import (
    SiteSplit,
    ShiftSplit,
    available_groups,
    patient_groups,
)
from pyhealth.benchmarks.cpbench.scenarios import splits as splits_module
from pyhealth.datasets import eICUDataset
from pyhealth.tasks import LengthOfStayPredictioneICU

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core"
EICU = DEMO / "eicudemo"
MIMIC4 = DEMO / "mimic4demo"


def expected_groups(csv, patient, column):
    frame = pd.read_csv(csv, usecols=[patient, column], dtype=str).dropna()
    return frame.drop_duplicates(subset=[patient]).set_index(patient)[column].to_dict()


def patient_index(groups, per_patient=2):
    """Each patient owns ``per_patient`` consecutive sample indices."""
    return {
        patient: list(range(i * per_patient, (i + 1) * per_patient))
        for i, patient in enumerate(sorted(groups))
    }


class ScenarioCase(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(
            os.environ, {"CPBENCH_ROOT_EICU": str(EICU), "CPBENCH_ROOT_MIMIC4": str(MIMIC4)}
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        splits_module._read_groups.cache_clear()


class TestRegistryAxes(unittest.TestCase):
    def test_every_declared_axis_has_a_source(self):
        for name, spec in load_specs().items():
            for axis in spec.shift_axes:
                with self.subTest(dataset=name, axis=axis):
                    self.assertLessEqual(
                        {"file", "patient_id", "column"}, set(spec.axis_sources[axis])
                    )

    def test_invalid_axis_sources_are_rejected(self):
        base = {"dataset_class": "X", "modality": "ehr", "root_marker": "a",
                "shift_axes": {"site": "t.c"}}
        cases = {
            "source for an undeclared axis": {**base, "axis_sources": {"era": {"file": "f", "patient_id": "p", "column": "c"}}},
            "missing key": {**base, "axis_sources": {"site": {"file": "f", "column": "c"}}},
            "extra key": {**base, "axis_sources": {"site": {"file": "f", "patient_id": "p", "column": "c", "x": "y"}}},
            "not a mapping": {**base, "axis_sources": {"site": "f"}},
            **{
                f"lookup {lookup}": {**base, "axis_sources": {
                    "site": {"file": "f", "patient_id": "p", "column": "c", "lookup": lookup}
                }}
                for lookup in (None, "f", {"file": "f"}, {"file": "f", "column": "c", "x": "y"})
            },
        }
        for label, raw in cases.items():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    path = Path(tmp) / "d.yaml"
                    path.write_text(yaml.safe_dump({"datasets": {"demo": raw}}))
                    with self.assertRaises(ValueError):
                        load_specs(path)


class TestPatientGroups(ScenarioCase):
    def test_eicu_sites_match_an_independent_read(self):
        got = patient_groups("eicu", "site")
        want = expected_groups(EICU / "patient.csv", "uniquepid", "hospitalid")
        self.assertEqual(got, want)
        self.assertGreater(len(got), 1)

    def test_eicu_regions_come_from_the_hospital_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({
                "uniquepid": ["a", "b", "c", "d", "a"], "hospitalid": ["1", "2", "3", "9", "2"],
            }).to_csv(root / "patient.csv", index=False)
            pd.DataFrame({
                "hospitalid": ["1", "2", "3"], "region": ["South", "West", None],
            }).to_csv(root / "hospital.csv", index=False)
            got = patient_groups("eicu", "region", roots={"eicu": root})
            # a's first hospital decides; a blank or missing region is "unknown"
            self.assertEqual(got, {"a": "South", "b": "West", "c": "unknown", "d": "unknown"})
            self.assertEqual(patient_groups("eicu", "site", roots={"eicu": root})["a"], "1")
            parts = ShiftSplit("eicu", "region", ["West"], ratios=[0.5, 0.5])
            with mock.patch.dict(os.environ, {"CPBENCH_ROOT_EICU": str(root)}):
                *source, target = parts.split_indices({p: [i] for i, p in enumerate("abcd")})
        self.assertEqual(target.tolist(), [1])
        self.assertEqual(sorted(i for part in source for i in part), [0, 2, 3])

    def test_mimic4_periods_match_an_independent_read(self):
        got = patient_groups("mimic4", "temporal")
        want = expected_groups(MIMIC4 / "hosp" / "patients.csv", "subject_id", "anchor_year_group")
        self.assertEqual(got, want)
        self.assertTrue(all(" - " in g for g in got.values()))

    def test_available_groups_counts_patients(self):
        counts = available_groups("eicu", "site")
        groups = patient_groups("eicu", "site")
        self.assertEqual(sum(counts.values()), len(groups))
        self.assertEqual(list(counts), sorted(counts))

    def test_unknown_axes_and_datasets_are_errors(self):
        with self.assertRaisesRegex(ValueError, "no shift axis 'era'"):
            patient_groups("eicu", "era")
        with self.assertRaisesRegex(ValueError, "no shift axis"):
            patient_groups("mimic3", "site")
        with self.assertRaises(KeyError):
            patient_groups("not_a_dataset", "site")

    def test_a_missing_root_is_the_registrys_error(self):
        with mock.patch.dict(os.environ, {"CPBENCH_ROOT_EICU": "/nowhere"}):
            with self.assertRaises(DatasetRootError):
                patient_groups("eicu", "site")

    def test_a_compressed_table_is_found_without_the_gz_suffix_in_the_demo(self):
        with tempfile.TemporaryDirectory() as tmp:
            copy_root = Path(tmp) / "eicu"
            shutil.copytree(EICU, copy_root)
            table = copy_root / "patient.csv"
            with open(table, "rb") as source, gzip.open(f"{table}.gz", "wb") as packed:
                shutil.copyfileobj(source, packed)
            table.unlink()
            with mock.patch.dict(os.environ, {"CPBENCH_ROOT_EICU": str(copy_root)}):
                self.assertEqual(
                    patient_groups("eicu", "site"),
                    expected_groups(EICU / "patient.csv", "uniquepid", "hospitalid"),
                )


class TestShiftSplit(ScenarioCase):
    def setUp(self):
        super().setUp()
        self.groups = patient_groups("eicu", "site")
        self.index = patient_index(self.groups)
        self.counts = available_groups("eicu", "site")
        self.held = [max(self.counts, key=self.counts.get)]

    def parts(self, **kwargs):
        split = ShiftSplit("eicu", "site", self.held, **kwargs)
        return split.split_indices(self.index)

    def owners(self, indices):
        by_sample = {i: p for p, idx in self.index.items() for i in idx}
        return {by_sample[i] for i in indices}

    def test_the_test_part_is_exactly_the_held_out_groups(self):
        train, calibration, test = self.parts(seed=1)
        target = {p for p, g in self.groups.items() if g in self.held}
        self.assertEqual(self.owners(test), target)
        self.assertEqual(len(test), 2 * len(target))

    def test_source_patients_are_split_into_disjoint_train_and_calibration(self):
        train, calibration, test = self.parts(seed=1)
        source = {p for p, g in self.groups.items() if g not in self.held}
        self.assertEqual(self.owners(train) | self.owners(calibration), source)
        self.assertFalse(self.owners(train) & self.owners(calibration))
        self.assertFalse((self.owners(train) | self.owners(calibration)) & self.owners(test))
        self.assertTrue(len(train) > 0 and len(calibration) > 0)

    def test_no_patient_straddles_parts(self):
        parts = self.parts(seed=2)
        seen = {}
        for number, part in enumerate(parts):
            for patient in self.owners(part):
                self.assertNotIn(patient, seen, patient)
                seen[patient] = number

    def test_ratios_set_the_source_split(self):
        for ratios in ((0.5, 0.5), (0.8, 0.2)):
            with self.subTest(ratios=ratios):
                train, calibration, _ = self.parts(ratios=list(ratios), seed=3)
                n_train, n_cal = len(self.owners(train)), len(self.owners(calibration))
                self.assertLessEqual(abs(n_train / (n_train + n_cal) - ratios[0]), 1 / (n_train + n_cal) + 1e-9)

    def test_three_ratios_add_a_validation_part_before_calibration(self):
        two = self.parts(ratios=[0.5, 0.5], seed=3)
        train, validation, calibration, test = self.parts(ratios=[0.5, 0.25, 0.25], seed=3)
        np.testing.assert_array_equal(test, two[-1])
        np.testing.assert_array_equal(train, two[0])  # same training patients
        np.testing.assert_array_equal(np.sort(np.concatenate([validation, calibration])), two[1])
        self.assertFalse(set(validation) & set(calibration))
        for part in (validation, calibration):
            self.assertGreater(len(part), 0)
        # tiny shares still leave every part at least one patient
        parts = self.parts(ratios=[0.999998, 0.000001, 0.000001], seed=3)
        self.assertEqual(len(parts), 4)
        self.assertTrue(all(len(p) for p in parts))

    def test_the_seed_changes_the_source_split_but_never_the_test_part(self):
        first, second = self.parts(seed=1), self.parts(seed=2)
        np.testing.assert_array_equal(first[2], second[2])
        self.assertFalse(np.array_equal(first[0], second[0]))
        again = self.parts(seed=1)
        for a, b in zip(first, again):
            np.testing.assert_array_equal(a, b)

    def test_indices_are_sorted_int64(self):
        for part in self.parts(seed=1):
            self.assertEqual(part.dtype, np.int64)
            np.testing.assert_array_equal(part, np.sort(part))

    def test_patients_without_a_group_are_left_out(self):
        index = dict(self.index)
        index["ghost"] = [10_000, 10_001]
        parts = ShiftSplit("eicu", "site", self.held, seed=1).split_indices(index)
        for part in parts:
            self.assertNotIn(10_000, part)

    def test_unknown_test_groups_list_the_available_ones(self):
        with self.assertRaisesRegex(ValueError, "not groups of eicu.site"):
            ShiftSplit("eicu", "site", ["no-such-hospital"]).split_indices(self.index)

    def test_holding_out_everything_or_nothing_is_an_error(self):
        everything = list(self.counts)
        with self.assertRaisesRegex(ValueError, "both parts need patients"):
            ShiftSplit("eicu", "site", everything).split_indices(self.index)
        with self.assertRaisesRegex(ValueError, "both parts need patients"):
            ShiftSplit("eicu", "site", self.held).split_indices({})

    def test_invalid_construction(self):
        for kwargs in (
            {"test_groups": []},
            {"test_groups": ["a", "a"]},
            {"test_groups": ["a"], "ratios": [0.5]},
            {"test_groups": ["a"], "ratios": [0.25, 0.25, 0.25, 0.25]},
            {"test_groups": ["a"], "ratios": [0.6, 0.6]},
            {"test_groups": ["a"], "ratios": [0.0, 1.0]},
            {"test_groups": ["a"], "seed": True},
            {"test_groups": ["a"], "seed": 1.5},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    ShiftSplit("eicu", "site", **kwargs)

    def test_the_description_changes_with_everything_that_changes_the_parts(self):
        base = ShiftSplit("eicu", "site", self.held, seed=1).to_dict()
        self.assertEqual(base["kind"], "shift")
        variants = [
            ShiftSplit("eicu", "site", self.held, seed=2),
            ShiftSplit("eicu", "site", self.held, ratios=[0.5, 0.5], seed=1),
            ShiftSplit("eicu", "site", list(self.counts)[:2], seed=1),
        ]
        for variant in variants:
            self.assertNotEqual(variant.to_dict(), base)
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp) / "eicu"
            shutil.copytree(EICU, other)
            frame = pd.read_csv(other / "patient.csv", dtype=str)
            frame.loc[0, "hospitalid"] = "999999"
            frame.to_csv(other / "patient.csv", index=False)
            with mock.patch.dict(os.environ, {"CPBENCH_ROOT_EICU": str(other)}):
                changed = ShiftSplit("eicu", "site", self.held, seed=1).to_dict()
        self.assertNotEqual(changed["groups_sha256"], base["groups_sha256"])

    def test_equal_splits_have_equal_descriptions(self):
        a = ShiftSplit("eicu", "site", ["x", "y"], seed=1).to_dict()
        b = ShiftSplit("eicu", "site", ["y", "x"], seed=1).to_dict()
        self.assertEqual(a, b)

    def test_mimic4_can_hold_out_the_latest_period(self):
        # The demo has a single anchor-year group, so give half the patients an earlier one.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "mimic4"
            shutil.copytree(MIMIC4, root)
            frame = pd.read_csv(root / "hosp" / "patients.csv", dtype=str)
            frame.loc[: len(frame) // 2 - 1, "anchor_year_group"] = "2008 - 2010"
            frame.loc[len(frame) // 2 :, "anchor_year_group"] = "2017 - 2019"
            frame.to_csv(root / "hosp" / "patients.csv", index=False)
            with mock.patch.dict(os.environ, {"CPBENCH_ROOT_MIMIC4": str(root)}):
                groups = patient_groups("mimic4", "temporal")
                self.assertEqual(sorted(set(groups.values())), ["2008 - 2010", "2017 - 2019"])
                index = patient_index(groups)
                train, calibration, test = ShiftSplit(
                    "mimic4", "temporal", ["2017 - 2019"], ratios=[0.5, 0.5], seed=0
                ).split_indices(index)
        by_sample = {i: p for p, idx in index.items() for i in idx}
        self.assertTrue(all(groups[by_sample[i]] == "2017 - 2019" for i in test))
        source = np.concatenate([train, calibration])
        self.assertTrue(all(groups[by_sample[i]] == "2008 - 2010" for i in source))


class TestRootsArgument(ScenarioCase):
    def test_a_split_reads_the_roots_it_is_given_and_does_not_record_them(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            expected = patient_groups("eicu", "region")
            roots = {"eicu": os.environ.pop("CPBENCH_ROOT_EICU")}
            os.environ.pop("CPBENCH_DATA_ROOTS", None)
            split = ShiftSplit("eicu", "region", (sorted(set(expected.values()))[0],), roots=roots)
            described = split.to_dict()
        self.assertNotIn("roots", described)
        self.assertNotIn(roots["eicu"], str(described) + repr(split))


class TestSplitThroughSetTask(ScenarioCase):
    def test_set_task_holds_out_the_region(self):
        region_of = patient_groups("eicu", "region")
        held_out = sorted(set(region_of.values()))[0]
        with tempfile.TemporaryDirectory() as tmp:
            dataset = eICUDataset(root=str(EICU), tables=["diagnosis", "medication", "physicalexam"], cache_dir=tmp)
            parts = dataset.set_task(LengthOfStayPredictioneICU(), split=ShiftSplit("eicu", "region", (held_out,)))
            patients = [set(part.patient_to_index) for part in parts]
        self.assertEqual({region_of[p] for p in patients[2]}, {held_out})
        self.assertNotIn(held_out, {region_of[p] for p in patients[0] | patients[1]})


class TestSiteSplit(unittest.TestCase):
    def setUp(self):
        self.patients = {f"{site}:{i}": [n * 10 + i] for n, site in enumerate(("a", "b")) for i in range(6)}

    def test_the_held_out_site_is_the_test_part(self):
        train, calibration, test = SiteSplit(("b",), ratios=(0.5, 0.5), seed=1).split_indices(self.patients)
        self.assertEqual(test.tolist(), [10, 11, 12, 13, 14, 15])
        self.assertEqual(sorted(train.tolist() + calibration.tolist()), [0, 1, 2, 3, 4, 5])
        self.assertEqual((len(train), len(calibration)), (3, 3))

    def test_its_description_and_checks(self):
        split = SiteSplit(("b",), ratios=(0.6, 0.2, 0.2), seed=2)
        self.assertEqual(split.to_dict(), {"kind": "site", "test_sites": ["b"], "ratios": [0.6, 0.2, 0.2], "seed": 2})
        self.assertEqual(len(split.split_indices(self.patients)), 4)
        with self.assertRaisesRegex(ValueError, "not sites of the data"):
            SiteSplit(("c",)).split_indices(self.patients)
        with self.assertRaisesRegex(ValueError, "both parts need patients"):
            SiteSplit(("a", "b")).split_indices(self.patients)
        with self.assertRaisesRegex(ValueError, "no 'site:' prefix"):
            SiteSplit(("b",)).split_indices({"a:1": [0], "b:2": [1], "3": [2]})
        with self.assertRaisesRegex(ValueError, "ratios must be"):
            SiteSplit(("b",), ratios=(1.0,))
        for build in (lambda: SiteSplit("b"), lambda: ShiftSplit("eicu", "site", "59")):
            with self.assertRaisesRegex(ValueError, "must be a list"):
                build()


if __name__ == "__main__":
    unittest.main()
