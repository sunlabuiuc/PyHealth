"""Fast tests for the MIMIC-CXR run helpers in examples/camchex_mimic_cxr.

All data is invented: a handful of fake patients and fake result files.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from examples.camchex_mimic_cxr.make_subset import FILES, build_subset
from examples.camchex_mimic_cxr.summarize import (
    END,
    START,
    load_runs,
    summarize,
    write_between_markers,
)


def write_source(folder: Path, split_of_subject: dict[str, str]) -> None:
    """Writes fake metadata, chexpert and split CSVs, two images per study."""
    meta, labels, split = [], [], []
    for k, (subject, name) in enumerate(split_of_subject.items()):
        study = str(50000000 + k)
        for j, view in enumerate(["PA", "LATERAL", "SWIMMERS"]):
            dicom = f"{study}-{j}"
            meta.append({"dicom_id": dicom, "subject_id": subject,
                         "study_id": study, "ViewPosition": view})
            split.append({"dicom_id": dicom, "study_id": study,
                          "subject_id": subject, "split": name})
        labels.append({"subject_id": subject, "study_id": study, "Edema": "1.0"})
    for key, rows in (("metadata", meta), ("chexpert", labels), ("split", split)):
        pd.DataFrame(rows).to_csv(folder / FILES[key], index=False)


class TestMakeSubset(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.source = self.tmp / "source"
        self.source.mkdir()
        subjects = {"10000001": "train", "10000002": "train", "10000003": "train",
                    "10000004": "validate", "10000005": "test"}
        write_source(self.source, subjects)
        self.counts = {"train": 2, "validate": None, "test": None}

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_counts_views_and_urls(self):
        summary = build_subset(self.source, self.tmp / "out", self.counts, seed=0)
        self.assertEqual(summary["splits"]["train"]["patients"], 2)
        self.assertEqual(summary["splits"]["test"],
                         {"patients": 1, "studies": 1, "images": 2})
        self.assertEqual(summary["images_to_download"], 8)  # SWIMMERS dropped
        urls = (self.tmp / "out" / "image_urls.txt").read_text().split()
        self.assertIn(
            "https://physionet.org/files/mimic-cxr-jpg/2.1.0/files/p10/"
            "p10000005/s50000004/50000004-0.jpg",
            urls,
        )
        meta = pd.read_csv(self.tmp / "out" / FILES["metadata"], dtype=str)
        self.assertEqual(set(meta["ViewPosition"]), {"PA", "LATERAL"})

    def test_same_seed_same_subset(self):
        first = build_subset(self.source, self.tmp / "a", self.counts, seed=3)
        second = build_subset(self.source, self.tmp / "b", self.counts, seed=3)
        self.assertEqual(first, second)
        self.assertEqual(
            (self.tmp / "a" / "image_urls.txt").read_text(),
            (self.tmp / "b" / "image_urls.txt").read_text(),
        )

    def test_rejects_leakage_and_too_many(self):
        with self.assertRaisesRegex(ValueError, "only 3 exist"):
            build_subset(self.source, self.tmp / "out",
                         {"train": 9, "validate": None, "test": None}, seed=0)
        split = pd.read_csv(self.source / FILES["split"], dtype=str)
        split.loc[0, "split"] = "test"  # one image of a train patient in test
        split.to_csv(self.source / FILES["split"], index=False)
        with self.assertRaisesRegex(ValueError, "more than one official split"):
            build_subset(self.source, self.tmp / "out", self.counts, seed=0)


def fake_run(seed: int, map_all: float, synthetic: bool = False) -> dict:
    """A run file shaped like the example's --output-json output."""
    settings = {"synthetic": synthetic, "seed": seed, "device": "cpu",
                "uncertain_as_positive": False, "pretrained": True,
                "backbone": "convnext_tiny", "image_size": 224, "epochs": 5,
                "batch_size": 16, "lr": 1e-4, "max_images": 4,
                "view_dropout": 0.3}
    scores = {"map": map_all, "auroc": 0.8}
    row = {"model": "multi_view", "all": scores, "frontal": scores,
           "frontal_minus_all": {"map": 0.0, "auroc": 0.0},
           "eligible_labels": 14, "total_labels": 14}
    counts = {"train_used": {"studies": 10, "patients": 5},
              "test_paired": {"studies": 4, "patients": 2}}
    return {"settings": settings, "counts": counts, "results": [row]}


class TestSummarize(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def save(self, name: str, run: dict) -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(run))
        return path

    def test_mean_and_sd_over_seeds(self):
        paths = [self.save("a.json", fake_run(0, 0.40)),
                 self.save("b.json", fake_run(1, 0.50))]
        text = summarize(load_runs(paths, allow_synthetic=False))
        self.assertIn("| multi_view | 0.450 ± 0.071 |", text)
        self.assertIn("Seeds: 0, 1.", text)

    def test_refuses_synthetic_and_duplicate_seeds(self):
        fake = self.save("s.json", fake_run(0, 0.4, synthetic=True))
        with self.assertRaisesRegex(ValueError, "synthetic"):
            load_runs([fake], allow_synthetic=False)
        twice = [self.save("a.json", fake_run(0, 0.4)),
                 self.save("b.json", fake_run(0, 0.5))]
        with self.assertRaisesRegex(ValueError, "same seed"):
            summarize(load_runs(twice, allow_synthetic=False))

    def test_writes_only_between_markers(self):
        doc = self.tmp / "RESULTS.md"
        doc.write_text(f"# Title\n{START}\nold\n{END}\nfooter\n")
        write_between_markers(doc, "new table")
        self.assertEqual(doc.read_text(),
                         f"# Title\n{START}\nnew table\n{END}\nfooter\n")


if __name__ == "__main__":
    unittest.main()
