"""MedNLIDataset tests on 4 made-up pairs (no real data)."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pyhealth.datasets import MedNLIDataset, MedNLIOfficialSplit

PAIRS = {
    "train": [("t1", "He has a fever.", "He is febrile.", "entailment"),
              ("t2", "She denies pain.", "She has pain.", "contradiction")],
    "dev": [("d1", "BP is normal.", "He smokes.", "neutral")],
    "test": [("x1", "No cough.", "He coughs.", "contradiction")],
}  # fmt: skip


def write_pairs(root: Path, pairs: dict) -> None:
    for split, rows in pairs.items():
        with open(root / f"mli_{split}_v1.jsonl", "w") as f:
            for pid, s1, s2, label in rows:
                row = {"pairID": pid, "sentence1": s1, "sentence2": s2,
                       "gold_label": label}  # fmt: skip
                f.write(json.dumps(row) + "\n")


class TestMedNLIDataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(tempfile.mkdtemp())
        write_pairs(cls.root, PAIRS)
        cls.dataset = MedNLIDataset(str(cls.root), cache_dir=str(cls.root / "cache"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.root, ignore_errors=True)

    def test_records(self):
        self.assertEqual(
            set(self.dataset.unique_patient_ids),
            {"train:t1", "train:t2", "dev:d1", "test:x1"},
        )
        event = self.dataset.get_patient("train:t2").get_events("mednli")[0]
        self.assertEqual(event.premise, "She denies pain.")
        self.assertEqual(event.gold_label, "contradiction")

    def test_official_split(self):
        train, dev, test = self.dataset.set_task(split=MedNLIOfficialSplit())
        self.assertEqual((len(train), len(dev), len(test)), (2, 1, 1))
        self.assertEqual(dev[0]["pair_id"], "d1")
        self.assertEqual(test[0]["split"], "test")

    def test_split_indices(self):
        parts = MedNLIOfficialSplit().split_indices(
            {"test:c": [3], "train:a": [2, 0], "dev:b": [1]}
        )
        self.assertEqual([p.tolist() for p in parts], [[0, 2], [1], [3]])

    def test_missing_file(self):
        root = Path(tempfile.mkdtemp())
        write_pairs(root, {"train": PAIRS["train"]})
        with self.assertRaises(FileNotFoundError):
            MedNLIDataset.prepare_metadata(str(root))
        shutil.rmtree(root)


if __name__ == "__main__":
    unittest.main()
