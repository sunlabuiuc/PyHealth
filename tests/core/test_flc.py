# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Distributionally Robust Survival Analysis: A Novel Fairness Loss Without
# Demographics, Hu and Chen, ML4H 2022. https://arxiv.org/abs/2211.10508
"""FLC dataset and source file preparation on 2-5 synthetic patients."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pyhealth.datasets import FLCDataset, prepare_flc_csv
from pyhealth.datasets.flc import FLC_COLUMNS
from pyhealth.tasks import SurvivalFairnessFLC, fit_survival_preprocessing
from tests.core.survival_test_utils import threaded_csv_loading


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


def write_csv(path, fieldnames, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


class PipelineHelpers:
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


class TestFLCDataset(PipelineHelpers, unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
