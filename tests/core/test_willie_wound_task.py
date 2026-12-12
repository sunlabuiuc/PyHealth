"""Tests for WILLIE wound tasks and mask-to-box helpers."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from pyhealth.datasets import WillieWoundDataset
from pyhealth.datasets.willie_wound import (
    WILLIE_WOUND_CLASSES,
    average_precision_at_iou,
    load_mask_array,
    masks_to_boxes,
)
from pyhealth.tasks import WillieWoundClassification, WillieWoundSegmentation
from tests.core.willie_wound_test_utils import build_willie_wound_root


class TestWillieWoundTasks(unittest.TestCase):
    """Classification / segmentation samples and localization helpers."""

    @classmethod
    def setUpClass(cls) -> None:
        """Build the synthetic WILLIE tree and load the dataset once."""
        cls.tmp = Path(tempfile.mkdtemp())
        root = build_willie_wound_root(cls.tmp / "willie")
        cls.dataset = WillieWoundDataset(
            root=str(root), cache_dir=str(cls.tmp / "cache")
        )
        cls.mask_path = root / "data/FUSeg/val/labels/0001.png"

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the temporary directory."""
        shutil.rmtree(cls.tmp)

    def test_classification_samples(self) -> None:
        """Classification samples have image tensors and label ids."""
        samples = self.dataset.set_task(
            WillieWoundClassification(image_size=16), num_workers=1
        )
        try:
            self.assertEqual(len(samples), 4)
            processor = samples.output_processors["label"]
            self.assertEqual(processor.size(), 5)
            self.assertEqual(processor.label_vocab["diabetic"], 0)
            self.assertEqual(processor.label_vocab["no_wound"], 4)
            self.assertEqual(tuple(samples[0]["image"].shape), (3, 16, 16))
            self.assertEqual(next(iter(WILLIE_WOUND_CLASSES)), "diabetic")
        finally:
            samples.close()

    def test_imagenet_normalize_option(self) -> None:
        """``imagenet_normalize`` adds mean and std to the image schema."""
        plain = WillieWoundClassification(image_size=16)
        normalized = WillieWoundClassification(image_size=16, imagenet_normalize=True)
        self.assertNotIn("normalize", plain.input_schema["image"][1])
        self.assertTrue(normalized.input_schema["image"][1]["normalize"])
        samples = self.dataset.set_task(normalized, num_workers=1)
        try:
            self.assertLess(float(samples[0]["image"].min()), 0.0)
        finally:
            samples.close()
        seg = WillieWoundSegmentation(image_size=16, imagenet_normalize=True)
        self.assertTrue(seg.input_schema["image"][1]["normalize"])
        self.assertNotIn("normalize", seg.input_schema["mask"][1])

    def test_segmentation_samples(self) -> None:
        """Segmentation samples pair an image with a one-channel mask."""
        samples = self.dataset.set_task(
            WillieWoundSegmentation(image_size=16), num_workers=1
        )
        try:
            self.assertEqual(len(samples), 1)
            self.assertEqual(tuple(samples[0]["image"].shape), (3, 16, 16))
            self.assertEqual(tuple(samples[0]["mask"].shape), (1, 16, 16))
        finally:
            samples.close()

    def test_masks_to_boxes_drops_small_components(self) -> None:
        """Components below the minimum size are dropped."""
        mask = load_mask_array(self.mask_path)
        boxes_keep = masks_to_boxes(mask, threshold=0.5, min_component_pixels=20)
        boxes_all = masks_to_boxes(mask, threshold=0.5, min_component_pixels=1)
        self.assertEqual(len(boxes_keep), 1)
        self.assertEqual(len(boxes_all), 2)
        self.assertGreater(boxes_keep[0][2] - boxes_keep[0][0], 0)

    def test_average_precision_self_match(self) -> None:
        """Identical boxes score 1.0, and so do two empty lists."""
        mask = load_mask_array(self.mask_path)
        boxes = masks_to_boxes(mask, threshold=0.5, min_component_pixels=20)
        self.assertAlmostEqual(average_precision_at_iou(boxes, boxes), 1.0)
        self.assertEqual(average_precision_at_iou([], []), 1.0)
        self.assertEqual(average_precision_at_iou(boxes, []), 0.0)


if __name__ == "__main__":
    unittest.main()
