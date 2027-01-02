"""Tests for HAM10000Classification using synthetic images."""

import shutil
import tempfile
import unittest
from pathlib import Path

import torch

from pyhealth.calib.predictionset import GroupConditionalConformal
from pyhealth.datasets import HAM10000Dataset, PatientSplit, get_dataloader
from pyhealth.tasks import HAM10000Classification
from tests.core.test_ham10000_dataset import make_ham10000_root
from tests.core.test_ham10000_malignancy_task import write_dataverse_metadata


def _labels(samples):
    proc = samples.output_processors["diagnosis"]
    inverse = {v: k for k, v in proc.label_vocab.items()}
    return sorted(inverse[int(samples[i]["diagnosis"])] for i in range(len(samples)))


class TestHAM10000Classification(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        make_ham10000_root(cls.tmp / "isic2018")
        cls.dataset = HAM10000Dataset(
            root=str(cls.tmp / "isic2018"),
            splits=("train", "val", "test"),
            cache_dir=str(cls.tmp / "cache"),
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_ham7_samples(self):
        samples = self.dataset.set_task(
            HAM10000Classification(image_size=16, split="train")
        )
        self.assertEqual(samples.output_processors["diagnosis"].size(), 7)
        self.assertEqual(
            _labels(samples),
            ["AKIEC", "BCC", "BKL", "DF", "MEL", "MEL", "NV", "VASC"],
        )
        self.assertEqual(tuple(samples[0]["image"].shape), (3, 16, 16))
        samples.close()

    def test_climb5_merges_into_other(self):
        samples = self.dataset.set_task(
            HAM10000Classification(label_scheme="climb5", image_size=16, split="train")
        )
        self.assertEqual(samples.output_processors["diagnosis"].size(), 5)
        self.assertEqual(
            _labels(samples),
            ["AKIEC", "BCC", "MEL", "MEL", "NV", "OTHER", "OTHER", "OTHER"],
        )
        samples.close()

    def test_split_filter(self):
        samples = self.dataset.set_task(
            HAM10000Classification(image_size=16, split="val")
        )
        self.assertEqual(_labels(samples), ["MEL", "NV"])
        samples.close()

    def test_patient_split_keeps_lesions_together(self):
        parts = self.dataset.set_task(
            HAM10000Classification(image_size=16, split="train"),
            split=PatientSplit((0.5, 0.25, 0.25), seed=0),
        )
        owners = {}
        for index, part in enumerate(parts):
            for i in range(len(part)):
                owners.setdefault(part[i]["patient_id"], set()).add(index)
        self.assertEqual(len(owners["HAM_1"]), 1)
        self.assertTrue(all(len(v) == 1 for v in owners.values()))
        for part in parts:
            part.close()

    def test_no_demographics_by_default(self):
        samples = self.dataset.set_task(
            HAM10000Classification(image_size=16, split="train")
        )
        self.assertFalse({"sex", "age", "age_group"} & set(samples[0]))
        samples.close()

    def test_bad_label_scheme_raises(self):
        with self.assertRaises(ValueError):
            HAM10000Classification(label_scheme="isic8")


class TestHAM10000ClassificationDemographics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        root = cls.tmp / "isic2018"
        make_ham10000_root(root)
        write_dataverse_metadata(root)
        cls.dataset = HAM10000Dataset(
            root=str(root),
            splits=("train", "val"),
            cache_dir=str(cls.tmp / "cache"),
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _samples(self, **kwargs):
        return self.dataset.set_task(
            HAM10000Classification(image_size=16, demographics=True, **kwargs)
        )

    def test_adds_groups_and_drops_unknown(self):
        samples = self._samples()
        rows = {samples[i]["image_id"]: samples[i] for i in range(len(samples))}
        # 6 has an unknown sex, 7 no age, 9 no JPEG; val images have neither.
        self.assertEqual(sorted(k[-1] for k in rows), list("123458"))
        self.assertEqual(rows["ISIC_0000003"]["sex"], "F")
        self.assertEqual(rows["ISIC_0000003"]["age"], 30.0)
        self.assertEqual(rows["ISIC_0000004"]["age_group"], "<=60")
        self.assertEqual(rows["ISIC_0000001"]["age_group"], ">60")
        # The seven outputs stay, though DF and VASC have no sample left.
        self.assertEqual(samples.output_processors["diagnosis"].size(), 7)
        samples.close()

    def test_age_bins(self):
        samples = self._samples(age_bins=(39, 69))
        groups = {
            samples[i]["image_id"]: samples[i]["age_group"] for i in range(len(samples))
        }
        self.assertEqual(groups["ISIC_0000003"], "<=39")
        self.assertEqual(groups["ISIC_0000001"], "(39, 69]")
        self.assertEqual(groups["ISIC_0000008"], ">69")
        samples.close()

    def test_bad_age_bins_raise(self):
        with self.assertRaises(ValueError):
            HAM10000Classification(demographics=True, age_bins=(60, 40))

    def test_group_conditional_conformal_reads_the_groups(self):
        class Uniform(torch.nn.Module):
            def forward(self, diagnosis, **kwargs):
                y_prob = torch.full((len(diagnosis), 7), 1 / 7)
                return {"y_prob": y_prob, "y_true": diagnosis}

        samples = self._samples()
        for key, groups in (("sex", {"F", "M"}), ("age_group", {"<=60", ">60"})):
            conformal = GroupConditionalConformal(Uniform(), alpha=0.4, group_key=key)
            conformal.calibrate(cal_dataset=samples)
            self.assertEqual(set(conformal.q_hat), groups)
            batch = next(iter(get_dataloader(samples, batch_size=6)))
            self.assertEqual(tuple(conformal(**batch)["y_predset"].shape), (6, 7))
        samples.close()


if __name__ == "__main__":
    unittest.main()
