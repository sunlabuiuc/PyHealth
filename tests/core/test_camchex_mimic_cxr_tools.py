"""Fast tests for the MIMIC-CXR run helpers in examples/camchex_mimic_cxr.

All data is invented: a handful of fake patients and fake result files.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from PIL import Image

from examples.camchex_mimic_cxr.convert_iu_xray import (
    OUT_FILES,
    convert,
    labels_from_mesh,
)
from examples.camchex_mimic_cxr.make_subset import FILES, build_subset
from examples.camchex_mimic_cxr.summarize import (
    END,
    START,
    load_runs,
    summarize,
    write_between_markers,
)

# (uid, MeSH, [(file name, projection)]) shaped like the Kaggle IU release.
IU_REPORTS = [
    ("1", "normal", [("1_IM-0001-4001.dcm.png", "Frontal"),
                     ("1_IM-0001-3001.dcm.png", "Lateral")]),
    ("2", "Cardiomegaly/mild;Pleural Effusion/right;Calcinosis",
     [("2_IM-0652-1001.dcm.png", "Frontal"), ("2_IM-0652-2001.dcm.png", "Lateral")]),
    ("3", "No Indexing", [("3_IM-1384-1001.dcm.png", "Frontal")]),
    ("4", "Opacity/lung/base;Pulmonary Atelectasis/left",
     [("4_IM-2050-1001.dcm.png", "Frontal"), ("4_IM-2050-2001.dcm.png", "Oblique")]),
    ("5", "Calcified Granuloma", [("5_IM-2117-1003002.dcm.png", "Frontal")]),
]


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


def write_iu_source(folder: Path) -> None:
    """Writes fake Kaggle IU CSVs and 6x6 PNGs (one listed image is missing)."""
    projections, reports = [], []
    (folder / "images" / "images_normalized").mkdir(parents=True)
    for uid, mesh, images in IU_REPORTS:
        reports.append({"uid": uid, "MeSH": mesh, "Problems": "", "findings": ""})
        for name, projection in images:
            projections.append({"uid": uid, "filename": name,
                                "projection": projection})
            if uid != "5":  # uid 5's image was "not downloaded"
                Image.new("RGB", (6, 6)).save(
                    folder / "images" / "images_normalized" / name)
    pd.DataFrame(projections).to_csv(folder / "indiana_projections.csv", index=False)
    pd.DataFrame(reports).to_csv(folder / "indiana_reports.csv", index=False)


class TestConvertIU(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        write_iu_source(self.tmp / "kaggle")

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_labels_from_mesh(self):
        self.assertEqual(labels_from_mesh("normal"), ["No Finding"])
        self.assertIsNone(labels_from_mesh("No Indexing"))
        self.assertEqual(labels_from_mesh("Calcified Granuloma/lung"), [])
        self.assertEqual(
            labels_from_mesh("Pulmonary Edema/mild; Airspace Disease;Opacity"),
            ["Edema", "Lung Opacity"],
        )

    def test_writes_mimic_layout(self):
        out = self.tmp / "iu"
        summary = convert(self.tmp / "kaggle", out, seed=0,
                          fractions=(0.34, 0.33, 0.33))
        self.assertEqual(summary["dropped"], {"no_usable_labels": 1,
                                              "other_projection": 1,
                                              "image_missing": 1})
        meta = pd.read_csv(out / OUT_FILES["metadata"], dtype=str)
        self.assertEqual(sorted(meta["subject_id"].unique()),
                         ["20000001", "20000002", "20000004"])
        self.assertEqual(set(meta["ViewPosition"]), {"PA", "LATERAL"})
        self.assertTrue(
            (out / "files/p20/p20000002/s60000002/2-IM-0652-1001-dcm.jpg").exists()
        )
        labels = pd.read_csv(out / OUT_FILES["chexpert"], dtype=str)
        labels = labels.set_index("subject_id").fillna("")
        self.assertEqual(labels.loc["20000002", "Cardiomegaly"], "1.0")
        self.assertEqual(labels.loc["20000002", "Pleural Effusion"], "1.0")
        self.assertEqual(labels.loc["20000002", "No Finding"], "")
        self.assertEqual(labels.loc["20000001", "No Finding"], "1.0")
        split = pd.read_csv(out / OUT_FILES["split"], dtype=str)
        self.assertEqual(split.groupby("subject_id")["split"].nunique().max(), 1)
        marker = json.loads((out / "dataset_source.json").read_text())
        self.assertTrue(marker["dataset"].startswith("iu-cxr"))

    def test_seeded_split_and_refuses_full_folder(self):
        a = convert(self.tmp / "kaggle", self.tmp / "a", seed=5,
                    fractions=(0.34, 0.33, 0.33))
        b = convert(self.tmp / "kaggle", self.tmp / "b", seed=5,
                    fractions=(0.34, 0.33, 0.33))
        self.assertEqual(a, b)
        with self.assertRaisesRegex(ValueError, "not empty"):
            convert(self.tmp / "kaggle", self.tmp / "a", seed=5)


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
        iu = "<!-- results:iu:start -->\nold iu\n<!-- results:iu:end -->"
        doc.write_text(f"# Title\n{START}\nold\n{END}\n{iu}\nfooter\n")
        write_between_markers(doc, "new table")
        write_between_markers(doc, "iu table", section="iu")
        self.assertEqual(
            doc.read_text(),
            f"# Title\n{START}\nnew table\n{END}\n"
            "<!-- results:iu:start -->\niu table\n<!-- results:iu:end -->\n"
            "footer\n",
        )

    def test_datasets_get_separate_tables(self):
        iu = fake_run(0, 0.30)
        iu["settings"]["dataset"] = "iu-cxr (Open-i, Indiana University)"
        paths = [self.save("m.json", fake_run(0, 0.40)), self.save("i.json", iu)]
        text = summarize(load_runs(paths, allow_synthetic=False))
        self.assertLess(text.index("**mimic-cxr-jpg;"), text.index("**iu-cxr"))
        self.assertIn("| multi_view | 0.300 |", text)


if __name__ == "__main__":
    unittest.main()
