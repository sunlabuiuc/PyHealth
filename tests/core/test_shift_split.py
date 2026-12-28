"""ShiftSplit: train on source groups, test on a shifted target population.

Synthetic data only. The end-to-end test gives target-site patients a code
that never occurs at the source site, so a processor fitted on anything but
source training patients would show it in its vocabulary. (Label
vocabularies are built from every part by design, so only input processors
are checked.)
"""

import json
import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import numpy as np

from pyhealth.datasets import (
    BaseDataset,
    PatientSplit,
    ShiftSplit,
    patient_groups,
)
from pyhealth.tasks import BaseTask

GROUPS = {f"a{i:02d}": "A" for i in range(20)}
GROUPS |= {f"b{i:02d}": "B" for i in range(6)}
GROUPS |= {f"c{i:02d}": "C" for i in range(4)}


def _index(groups):
    """Two samples per patient, numbered in sorted patient order."""
    return {pid: [2 * i, 2 * i + 1] for i, pid in enumerate(sorted(groups))}


def _patients(part, index):
    owner = {i: pid for pid, indices in index.items() for i in indices}
    return sorted({owner[int(i)] for i in part})


class TestShiftSplitIndices(unittest.TestCase):
    def test_source_parts_then_all_target_patients(self):
        index = _index(GROUPS)
        parts = ShiftSplit(GROUPS, source="A", target="B", seed=1).split_indices(index)
        self.assertEqual(len(parts), 4)
        source_patients = [p for part in parts[:3] for p in _patients(part, index)]
        self.assertEqual(
            sorted(source_patients), sorted(p for p in GROUPS if p[0] == "a")
        )
        self.assertEqual(_patients(parts[3], index), [f"b{i:02d}" for i in range(6)])
        # C is in neither population, so it is left out.
        everything = np.concatenate(parts)
        self.assertEqual(len(everything), len(set(everything.tolist())))
        self.assertEqual(len(everything), 2 * 26)
        for part in parts:
            self.assertEqual(part.dtype, np.int64)
            self.assertTrue(np.all(np.diff(part) > 0))

    def test_source_parts_match_patient_split_on_source_alone(self):
        index = _index(GROUPS)
        source_only = {p: idx for p, idx in index.items() if GROUPS[p] == "A"}
        for seed in (0, 7):
            shift = ShiftSplit(GROUPS, "A", "B", ratios=(0.6, 0.2, 0.2), seed=seed)
            expected = PatientSplit(ratios=(0.6, 0.2, 0.2), seed=seed).split_indices(
                source_only
            )
            got = shift.split_indices(index)[:3]
            for g, e in zip(got, expected):
                np.testing.assert_array_equal(g, e)

    def test_several_groups_and_numeric_values(self):
        groups = {"p1": 1, "p2": 2, "p3": 3, "p4": 3, "p5": 4}
        split = ShiftSplit(groups, source=[1, 2], target=[3, "4"], ratios=(0.5, 0.5))
        self.assertEqual(split.source, ("1", "2"))
        self.assertEqual(split.target, ("3", "4"))
        index = {pid: [i] for i, pid in enumerate(sorted(groups))}
        parts = split.split_indices(index)
        self.assertEqual(sorted(int(i) for i in np.concatenate(parts[:2])), [0, 1])
        self.assertEqual(parts[2].tolist(), [2, 3, 4])

    def test_patients_without_samples_or_group_are_ignored(self):
        index = {"a00": [0], "a01": [1], "b00": [2], "unknown": [3]}
        parts = ShiftSplit(GROUPS, "A", "B", ratios=(0.5, 0.5)).split_indices(index)
        self.assertEqual(sorted(int(i) for i in np.concatenate(parts[:2])), [0, 1])
        self.assertEqual(parts[2].tolist(), [2])

    def test_same_seed_same_parts(self):
        index = _index(GROUPS)
        first = ShiftSplit(GROUPS, "A", "B", seed=3).split_indices(index)
        again = ShiftSplit(
            dict(reversed(GROUPS.items())), "A", "B", seed=3
        ).split_indices(index)
        for f, a in zip(first, again):
            np.testing.assert_array_equal(f, a)

    def test_invalid_arguments(self):
        with self.assertRaisesRegex(ValueError, "share groups"):
            ShiftSplit(GROUPS, source=["A", "B"], target="B")
        with self.assertRaisesRegex(ValueError, "names no group"):
            ShiftSplit(GROUPS, source=[], target="B")
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            ShiftSplit(GROUPS, "A", "B", ratios=(0.5, 0.2))
        with self.assertRaisesRegex(ValueError, "No patient with samples is in source"):
            ShiftSplit(GROUPS, "Z", "B").split_indices(_index(GROUPS))
        with self.assertRaisesRegex(ValueError, "No patient with samples is in target"):
            ShiftSplit(GROUPS, "A", "Z").split_indices(_index(GROUPS))

    def test_to_dict_is_json_and_tracks_groups(self):
        split = ShiftSplit(GROUPS, "A", "B", seed=5)
        described = split.to_dict()
        json.dumps(described)
        self.assertEqual(described["kind"], "shift")
        self.assertEqual(described["source_split"]["seed"], 5)
        moved = dict(GROUPS, a00="B")
        self.assertNotEqual(
            described["groups_sha256"],
            ShiftSplit(moved, "A", "B", seed=5).to_dict()["groups_sha256"],
        )
        self.assertEqual(
            described, ShiftSplit(dict(GROUPS), "A", "B", seed=5).to_dict()
        )


CONFIG = """version: "1.0"
tables:
  stays:
    file_path: "stays.csv"
    patient_id: "patient_id"
    timestamp: "time"
    attributes:
      - "site"
      - "code"
      - "label"
"""


class StayTask(BaseTask):
    task_name = "shift_split_test_task"
    input_schema: ClassVar[dict] = {"codes": "sequence"}
    output_schema: ClassVar[dict] = {"label": "binary"}

    def __call__(self, patient):
        return [
            {
                "patient_id": patient.patient_id,
                "visit_id": f"{patient.patient_id}-{i}",
                "codes": [event.code],
                "label": int(event.label),
            }
            for i, event in enumerate(patient.get_events("stays"))
        ]


class TestShiftSplitSetTask(unittest.TestCase):
    """End to end: processors are fitted on source training patients only."""

    @classmethod
    def setUpClass(cls):
        # Windows keeps the cache's chunk files open until the process exits.
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name) / "data"
        root.mkdir()
        (root / "config.yaml").write_text(CONFIG)
        rows = ["patient_id,time,site,code,label"]
        for i in range(12):
            rows.append(f"a{i:02d},2020-01-01 00:00:00,A,source_code,{i % 2}")
            rows.append(f"a{i:02d},2020-01-02 00:00:00,A,shared_code,{(i + 1) % 2}")
        for i in range(5):
            rows.append(f"b{i:02d},2020-01-01 00:00:00,B,target_only_code,{i % 2}")
        (root / "stays.csv").write_text("\n".join(rows) + "\n")
        cls.dataset = BaseDataset(
            root=str(root),
            tables=["stays"],
            dataset_name="ShiftSplitDataset",
            config_path=str(root / "config.yaml"),
            cache_dir=str(Path(cls.tmp.name) / "cache"),
            num_workers=1,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_patient_groups_reads_one_value_per_patient(self):
        groups = patient_groups(self.dataset, "stays/site")
        self.assertEqual(len(groups), 17)
        self.assertEqual(groups["a00"], "A")
        self.assertEqual(groups["b04"], "B")
        with self.assertRaisesRegex(ValueError, "more than one"):
            patient_groups(self.dataset, "stays/code")
        with self.assertRaisesRegex(ValueError, "<table>/<column>"):
            patient_groups(self.dataset, "site")

    def test_set_task_fits_on_source_training_patients_only(self):
        split = ShiftSplit.from_dataset(
            self.dataset,
            "stays/site",
            source="A",
            target="B",
            ratios=(0.5, 0.25, 0.25),
            seed=0,
        )
        train, val, id_test, shifted = self.dataset.set_task(StayTask(), split=split)
        self.assertEqual(
            sorted({s["patient_id"] for s in shifted}), [f"b{i:02d}" for i in range(5)]
        )
        source_ids = [s["patient_id"] for part in (train, val, id_test) for s in part]
        self.assertTrue(all(pid.startswith("a") for pid in source_ids))
        vocabulary = train.input_processors["codes"].code_vocab
        self.assertIn("source_code", vocabulary)
        self.assertNotIn("target_only_code", vocabulary)


if __name__ == "__main__":
    unittest.main()
