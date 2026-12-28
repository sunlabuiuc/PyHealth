"""
Unit tests for the ChestXray14Dataset, ChestXray14BinaryClassification, and ChestXray14MultilabelClassification classes.

Author:
    Eric Schrock (ejs9@illinois.edu)
"""
from pathlib import Path
import hashlib
import io
import os
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image

from pyhealth.datasets import ChestXray14Dataset, create_sample_dataset, get_dataloader
from pyhealth.tasks import ChestXray14BinaryClassification
from pyhealth.tasks import ChestXray14MultilabelClassification


class TestChestXray14BinaryTask(unittest.TestCase):
    def test_samples_include_patient_id_for_patient_level_splitting(self):
        patient = SimpleNamespace(
            patient_id="patient-1",
            get_events=lambda event_type: [
                {"path": "image.png", "infiltration": "1"}
            ],
        )
        samples = ChestXray14BinaryClassification("infiltration")(patient)
        self.assertEqual(
            samples,
            [{"patient_id": "patient-1", "image": "image.png", "label": 1}],
        )

class TestChestXray14Dataset(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).parent.parent.parent / "test-resources" / "core" / "chestxray14"
        cls.generate_fake_images()
        cls.cache_dir = tempfile.TemporaryDirectory()
        cls.dataset = ChestXray14Dataset(cls.root, cache_dir=cls.cache_dir.name)

        cls.samples_cardiomegaly = cls.dataset.set_task(ChestXray14BinaryClassification(disease="cardiomegaly"))
        cls.samples_hernia = cls.dataset.set_task(ChestXray14BinaryClassification(disease="hernia"))
        cls.samples_multilabel = cls.dataset.set_task()

    @classmethod
    def tearDownClass(cls):
        cls.samples_cardiomegaly.close()
        cls.samples_hernia.close()
        cls.samples_multilabel.close()

        Path(cls.dataset.root / "chestxray14-metadata-pyhealth.csv").unlink()
        cls.delete_fake_images()

    @classmethod
    def generate_fake_images(cls):
        with open(Path(cls.root / "Data_Entry_2017_v2020.csv"), 'r') as f:
            lines = f.readlines()

        for line in lines[1:]: # Skip header row
            name = line.split(',')[0]
            img = Image.fromarray(np.random.randint(0, 256, (224, 224, 4), dtype=np.uint8))
            img.save(Path(cls.root / "images" / name))

    @classmethod
    def delete_fake_images(cls):
        for png in Path(cls.root / "images").glob("*.png"):
            png.unlink()

    def test_stats(self):
        self.dataset.stats()

    def test_num_patients(self):
        self.assertEqual(len(self.dataset.unique_patient_ids), 3)

    def test_get_patient_1(self):
        events = self.dataset.get_patient('1').get_events()

        self.assertEqual(len(events), 3)

        self.assertEqual(events[0]['visit_id'], '0')
        self.assertEqual(events[0]['patient_age'], '57')
        self.assertEqual(events[0]['cardiomegaly'], '1')
        self.assertEqual(events[0]['effusion'], '0')
        self.assertEqual(events[0]['emphysema'], '0')

        self.assertEqual(events[1]['visit_id'], '1')
        self.assertEqual(events[1]['patient_age'], '58')
        self.assertEqual(events[1]['cardiomegaly'], '1')
        self.assertEqual(events[1]['effusion'], '0')
        self.assertEqual(events[1]['emphysema'], '1')

        self.assertEqual(events[2]['visit_id'], '2')
        self.assertEqual(events[2]['patient_age'], '58')
        self.assertEqual(events[2]['cardiomegaly'], '1')
        self.assertEqual(events[2]['effusion'], '1')
        self.assertEqual(events[2]['emphysema'], '0')

    def test_get_patient_2(self):
        events = self.dataset.get_patient('2').get_events()

        self.assertEqual(len(events), 1)

        self.assertEqual(events[0]['visit_id'], '0')
        self.assertEqual(events[0]['patient_age'], '80')
        self.assertEqual(events[0]['patient_sex'], 'M')
        self.assertEqual(events[0]['view_position'], 'PA')
        self.assertEqual(events[0]['original_image_width'], '2500')
        self.assertEqual(events[0]['original_image_height'], '2048')
        self.assertEqual(events[0]['original_image_pixel_spacing_x'], '0.171')
        self.assertEqual(events[0]['original_image_pixel_spacing_y'], '0.171')
        self.assertEqual(events[0]['atelectasis'], '0')
        self.assertEqual(events[0]['cardiomegaly'], '0')
        self.assertEqual(events[0]['consolidation'], '0')
        self.assertEqual(events[0]['edema'], '0')
        self.assertEqual(events[0]['effusion'], '0')
        self.assertEqual(events[0]['emphysema'], '0')
        self.assertEqual(events[0]['fibrosis'], '0')
        self.assertEqual(events[0]['hernia'], '0')
        self.assertEqual(events[0]['infiltration'], '0')
        self.assertEqual(events[0]['mass'], '0')
        self.assertEqual(events[0]['nodule'], '0')
        self.assertEqual(events[0]['pleural_thickening'], '0')
        self.assertEqual(events[0]['pneumonia'], '0')
        self.assertEqual(events[0]['pneumothorax'], '0')

    def test_get_patient_3(self):
        events = self.dataset.get_patient('3').get_events()

        self.assertEqual(len(events), 6)

        self.assertEqual(events[0]['patient_sex'], 'F')

    def test_an_up_to_date_index_is_not_rewritten(self):
        index = self.root / "chestxray14-metadata-pyhealth.csv"
        original = index.read_bytes()
        os.utime(index, (1, 1))
        self.dataset._index_data(str(self.root))
        self.assertEqual(index.stat().st_mtime, 1)
        index.write_bytes(original[: len(original) // 2])
        self.dataset._index_data(str(self.root))
        self.assertEqual(index.read_bytes(), original)
        index.unlink()
        self.dataset._index_data(str(self.root))
        self.assertEqual(index.read_bytes(), original)

    def test_rgba_files_batch_with_grayscale_ones(self):
        # 519 of the release's 112,120 images are RGBA, the rest grayscale
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for mode, color in (("L", 90), ("RGBA", (90, 90, 90, 255))):
                paths[mode] = str(Path(tmp) / f"{mode}.png")
                Image.new(mode, (32, 32), color).save(paths[mode])
            for task, label in (
                (ChestXray14BinaryClassification(disease="cardiomegaly"), {"label": [0, 1]}),
                (ChestXray14MultilabelClassification(), {"labels": [["hernia"], []]}),
            ):
                key, values = next(iter(label.items()))
                samples = create_sample_dataset(
                    [{"patient_id": str(i), "image": path, key: value}
                     for i, (path, value) in enumerate(zip(paths.values(), values))],
                    task.input_schema,
                    task.output_schema,
                )
                batch = next(iter(get_dataloader(samples, batch_size=2)))
                self.assertEqual(tuple(batch["image"].shape), (2, 1, 224, 224))
                self.assertTrue(torch.equal(batch["image"][0], batch["image"][1]))

    def test_default_task(self):
        self.assertIsInstance(self.dataset.default_task, ChestXray14MultilabelClassification)

    def test_task_given_invalid_disease(self):
        with self.assertRaises(ValueError):
            _ = ChestXray14BinaryClassification(disease="toothache")

    def test_task_classify_cardiomegaly(self):
        self.assertEqual(len(self.samples_cardiomegaly), 10)
        self.assertEqual(sum(sample["label"] for sample in self.samples_cardiomegaly), 3)
        self.assertTrue(
            all(sample["patient_id"] for sample in self.samples_cardiomegaly)
        )

    def test_task_classify_hernia(self):
        self.assertEqual(len(self.samples_hernia), 10)
        self.assertEqual(sum(sample["label"] for sample in self.samples_hernia), 6)

    def test_task_classify_all(self):
        self.assertEqual(len(self.samples_multilabel), 10)

        actual_labels = [sample["labels"].tolist() for sample in self.samples_multilabel]

        expected_labels = [
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
        ]

        self.assertCountEqual(actual_labels, expected_labels)

class TestChestXray14Download(unittest.TestCase):
    def test_download_data_streams_md5_with_file_digest_and_rejects_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = ChestXray14Dataset.__new__(ChestXray14Dataset)
            ds._label_path = str(Path(tmp) / "Data_Entry_2017_v2020.csv")
            ds._image_path = str(Path(tmp) / "images")

            fake_response = MagicMock()
            fake_response.content = b"Image Index,Finding Labels\n"

            def fake_download(_url, dest):
                Path(dest).write_bytes(b"corrupted archive bytes")
                return dest

            with (
                patch(
                    "pyhealth.datasets.chestxray14.requests.get",
                    return_value=fake_response,
                ),
                patch(
                    "pyhealth.datasets.chestxray14.download_file",
                    side_effect=fake_download,
                ),
                patch(
                    "pyhealth.datasets.chestxray14.hashlib.file_digest",
                    wraps=hashlib.file_digest,
                ) as spy_digest,
                patch("pyhealth.datasets.chestxray14.hashlib.md5") as mock_md5,
            ):
                with self.assertRaisesRegex(ValueError, "Invalid MD5 checksum"):
                    ds._download(tmp, partial=True)

            spy_digest.assert_called_once()
            self.assertEqual(spy_digest.call_args.args[1], "md5")
            mock_md5.assert_not_called()

    def test_download_data_extracts_archive_after_valid_md5(self):
        with tempfile.TemporaryDirectory() as tmp:
            ds = ChestXray14Dataset.__new__(ChestXray14Dataset)
            ds._label_path = str(Path(tmp) / "Data_Entry_2017_v2020.csv")
            ds._image_path = str(Path(tmp) / "images")

            fake_response = MagicMock()
            fake_response.content = b"Image Index,Finding Labels\n"

            def fake_download(_url, dest):
                with tarfile.open(dest, "w:gz") as tar:
                    info = tarfile.TarInfo(name="images/00000001_000.png")
                    payload = b"pngdata"
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))
                return dest

            matching_digest = MagicMock()
            matching_digest.hexdigest.return_value = "fe8ed0a6961412fddcbb3603c11b3698"

            with (
                patch(
                    "pyhealth.datasets.chestxray14.requests.get",
                    return_value=fake_response,
                ),
                patch(
                    "pyhealth.datasets.chestxray14.download_file",
                    side_effect=fake_download,
                ),
                patch(
                    "pyhealth.datasets.chestxray14.hashlib.file_digest",
                    return_value=matching_digest,
                ) as mock_digest,
            ):
                # Expects 4999 images for partial=True, so verify extraction happened
                # before the final count check raises.
                with self.assertRaisesRegex(ValueError, "Expected 4999 images"):
                    ds._download(tmp, partial=True)

            mock_digest.assert_called_once()
            self.assertTrue((Path(tmp) / "images" / "00000001_000.png").is_file())
            self.assertFalse((Path(tmp) / "images_01.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
