"""Tests for the PhysioNet 2012 step-wise mortality task (synthetic data only).

Authors: Dheer Toprani, Jun Ou (Georgia Tech, CSE 6250 project).

Paper: Kuznetsova et al., "On the Importance of Step-wise Embeddings for
Heterogeneous Clinical Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html

Covers the sentinel-drop path, hourly binning, the reduced input schema, the
organ-group partition and the frozen variable order, end to end through
``set_task``.
"""

import gc
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import PhysioNet2012Dataset
from pyhealth.tasks import ORGAN_GROUPS, StepWiseMortality, group_indices
from pyhealth.tasks.physionet2012_inhospital_mortality import (
    MORTALITY_VARIABLES,
)

HEADER = "Time,Parameter,Value\n"


def _record(record_id, age, gender, height, icu_type, lines):
    descriptors = (
        f"00:00,Age,{age}\n00:00,Gender,{gender}\n00:00,Height,{height}\n"
        f"00:00,ICUType,{icu_type}\n00:00,Weight,80\n"
    )
    return HEADER + f"00:00,RecordID,{record_id}\n" + descriptors + "".join(lines)


def _write_fake_root(root: Path) -> None:
    """Three synthetic stays; 100002 holds only negative sentinels.

    100001 and 100003 survive, with labels 1 and 0; 100002 has no usable
    observation, so the task drops it.
    """
    folder = root / "set-a"
    folder.mkdir(parents=True)
    (folder / "100001.txt").write_text(_record(100001, 60, 1, 170, 3, [
        "00:10,HR,70\n", "00:20,HR,-1\n", "01:10,HR,90\n",
        "00:30,Temp,-1\n", "00:15,Na,-5\n",
    ]))
    (folder / "100002.txt").write_text(_record(100002, 40, 0, -1, 1, [
        "00:20,HR,-1\n", "00:30,Temp,-1\n",
    ]))
    (folder / "100003.txt").write_text(_record(100003, 75, 1, 160, 4, [
        "02:00,GCS,15\n", "05:30,Creatinine,1.0\n",
    ]))
    (root / "Outcomes-a.txt").write_text(
        "RecordID,SAPS-I,SOFA,Length_of_stay,Survival,In-hospital_death\n"
        "100001,6,1,5,-1,1\n100002,16,8,8,-1,0\n100003,10,3,4,3,0\n"
    )


class TestStepWiseMortalityDefinition(unittest.TestCase):
    """Pure definition checks; no dataset, cache or disk work."""

    def test_organ_groups_partition_mortality_variables(self):
        flat = [v for members in ORGAN_GROUPS.values() for v in members]
        self.assertEqual(sorted(flat), sorted(MORTALITY_VARIABLES))
        self.assertEqual(len(flat), len(set(flat)))
        self.assertEqual(len(flat), 36)
        self.assertNotIn("MechVent", flat)

    def test_group_indices(self):
        indices = group_indices()
        self.assertEqual(sorted(indices), sorted(ORGAN_GROUPS))
        self.assertEqual(indices["nervous"], [MORTALITY_VARIABLES.index("GCS")])
        self.assertEqual(
            sorted(i for vs in indices.values() for i in vs), list(range(36))
        )
        subset = group_indices(["HR", "GCS", "Temp"])
        self.assertEqual(subset["circulatory"], [0])
        self.assertEqual(subset["nervous"], [1])
        self.assertEqual(subset["other"], [2])
        self.assertEqual(subset["renal"], [])

    def test_overriding_feature_groups_raises(self):
        with self.assertRaises(ValueError):
            StepWiseMortality(feature_groups=("vitals",))
        with self.assertRaises(ValueError):
            StepWiseMortality(vital_variables=["HR"])


class TestStepWiseMortality(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Windows keeps memory-mapped cache files open; do not fail on cleanup.
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        cls.root = Path(cls.tmp.name) / "p12"
        _write_fake_root(cls.root)
        cls.dataset = PhysioNet2012Dataset(
            root=str(cls.root), cache_dir=Path(cls.tmp.name) / "cache"
        )
        cls.dataset.get_patient("100001")  # build the lazy event cache once

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def samples(self, **kwargs):
        task = StepWiseMortality(**kwargs)
        out = {}
        for pid in self.dataset.unique_patient_ids:
            for sample in task(self.dataset.get_patient(pid)):
                out[pid] = sample
        return out

    def test_schema_and_shapes(self):
        self.assertEqual(StepWiseMortality.task_name,
                         "PhysioNet2012StepWiseMortality")
        self.assertEqual(StepWiseMortality.input_schema, {
            "measurements": "tensor",
            "observed": "tensor",
            "static": "tensor",
        })
        out = self.samples()
        self.assertEqual(sorted(out), ["100001", "100003"])
        self.assertEqual([out[p]["mortality"] for p in sorted(out)], [1, 0])
        s = out["100001"]
        self.assertEqual(
            set(s),
            {"patient_id", "measurements", "observed", "static", "mortality"},
        )
        self.assertEqual(s["measurements"].shape, (48, 36))
        self.assertEqual(s["observed"].shape, (48, 36))
        self.assertEqual(s["static"].shape, (8,))
        self.assertEqual(s["measurements"].dtype, np.float32)

    def test_negative_values_dropped_before_binning(self):
        s = self.samples()["100001"]
        hr = MORTALITY_VARIABLES.index("HR")
        # 00:10,HR,70 and 00:20,HR,-1: the sentinel must not enter the mean.
        self.assertAlmostEqual(float(s["measurements"][0, hr]), 70.0)
        for name in ("Temp", "Na"):
            column = MORTALITY_VARIABLES.index(name)
            self.assertEqual(float(s["observed"][:, column].sum()), 0.0)
            self.assertEqual(float(s["measurements"][:, column].sum()), 0.0)

    def test_hourly_binning(self):
        out = self.samples()
        hr = MORTALITY_VARIABLES.index("HR")
        self.assertAlmostEqual(float(out["100001"]["measurements"][0, hr]), 70.0)
        self.assertAlmostEqual(float(out["100001"]["measurements"][1, hr]), 90.0)
        self.assertEqual(float(out["100001"]["observed"][2:, hr].sum()), 0.0)
        gcs = MORTALITY_VARIABLES.index("GCS")
        self.assertAlmostEqual(float(out["100003"]["measurements"][2, gcs]), 15.0)

    def test_only_negative_stay_yields_no_sample(self):
        self.assertNotIn("100002", self.samples())

    def test_icu_type_filter(self):
        samples = self.samples(icu_types=(3,))
        self.assertEqual(set(samples), {"100001"})

    def test_set_task_end_to_end(self):
        samples = self.dataset.set_task(StepWiseMortality())
        self.assertEqual(len(samples), 2)
        item = samples[0]
        self.assertEqual(item["measurements"].dtype, torch.float32)
        self.assertEqual(tuple(item["measurements"].shape), (48, 36))
        self.assertIn(float(item["mortality"]), (0.0, 1.0))
        del item, samples  # release the memory-mapped cache before cleanup
        gc.collect()


if __name__ == "__main__":
    unittest.main()
