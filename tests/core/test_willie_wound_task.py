"""Tests for WILLIE wound tasks and mask-to-box helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from pyhealth.datasets import WillieWoundDataset
from pyhealth.datasets.willie_wound import (
    WILLIE_WOUND_CLASSES,
    average_precision_at_iou,
    load_mask_array,
    masks_to_boxes,
)
from pyhealth.tasks import WillieWoundClassification, WillieWoundSegmentation
from tests.core.willie_wound_test_utils import build_willie_wound_root


@pytest.fixture(scope="module")
def willie_dataset(tmp_path_factory: pytest.TempPathFactory) -> WillieWoundDataset:
    """Load the synthetic WILLIE dataset once for the whole module."""
    base = tmp_path_factory.mktemp("willie_tasks")
    root = build_willie_wound_root(base / "willie")
    return WillieWoundDataset(root=str(root), cache_dir=str(base / "cache"))


@pytest.fixture(scope="module")
def mask_path(willie_dataset: WillieWoundDataset) -> Path:
    """Return the path of the synthetic FUSeg validation mask."""
    return Path(willie_dataset.source_root) / "data/FUSeg/val/labels/0001.png"


def test_classification_samples(willie_dataset: WillieWoundDataset) -> None:
    """Classification samples have image tensors and label ids."""
    samples = willie_dataset.set_task(
        WillieWoundClassification(image_size=16), num_workers=1
    )
    try:
        assert len(samples) == 4
        processor = samples.output_processors["label"]
        assert processor.size() == 5
        assert processor.label_vocab["diabetic"] == 0
        assert processor.label_vocab["no_wound"] == 4
        assert tuple(samples[0]["image"].shape) == (3, 16, 16)
        assert WILLIE_WOUND_CLASSES[0] == "diabetic"
    finally:
        samples.close()


def test_imagenet_normalize_option(willie_dataset: WillieWoundDataset) -> None:
    """``imagenet_normalize`` adds mean and std to the image schema."""
    plain = WillieWoundClassification(image_size=16)
    normalized = WillieWoundClassification(image_size=16, imagenet_normalize=True)
    assert "normalize" not in plain.input_schema["image"][1]
    assert normalized.input_schema["image"][1]["normalize"]
    samples = willie_dataset.set_task(normalized, num_workers=1)
    try:
        assert float(samples[0]["image"].min()) < 0.0
    finally:
        samples.close()
    seg = WillieWoundSegmentation(image_size=16, imagenet_normalize=True)
    assert seg.input_schema["image"][1]["normalize"]
    assert "normalize" not in seg.input_schema["mask"][1]


def test_segmentation_samples(willie_dataset: WillieWoundDataset) -> None:
    """Segmentation samples pair an image with a one-channel mask."""
    samples = willie_dataset.set_task(
        WillieWoundSegmentation(image_size=16), num_workers=1
    )
    try:
        assert len(samples) == 1
        assert tuple(samples[0]["image"].shape) == (3, 16, 16)
        assert tuple(samples[0]["mask"].shape) == (1, 16, 16)
    finally:
        samples.close()


def test_masks_to_boxes_drops_small_components(mask_path: Path) -> None:
    """Components below the minimum size are dropped."""
    mask = load_mask_array(mask_path)
    boxes_keep = masks_to_boxes(mask, threshold=0.5, min_component_pixels=20)
    boxes_all = masks_to_boxes(mask, threshold=0.5, min_component_pixels=1)
    assert len(boxes_keep) == 1
    assert len(boxes_all) == 2
    assert boxes_keep[0][2] - boxes_keep[0][0] > 0


def test_average_precision_self_match(mask_path: Path) -> None:
    """Identical boxes score 1.0, and so do two empty lists."""
    mask = load_mask_array(mask_path)
    boxes = masks_to_boxes(mask, threshold=0.5, min_component_pixels=20)
    assert average_precision_at_iou(boxes, boxes) == pytest.approx(1.0)
    assert average_precision_at_iou([], []) == 1.0
    assert average_precision_at_iou(boxes, []) == 0.0
