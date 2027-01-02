"""Synthetic WILLIE root used by dataset and task unit tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _write_rgb(path: Path, seed: int) -> None:
    """Write a random 16x16 RGB image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = np.random.default_rng(seed).integers(0, 255, (16, 16, 3), dtype=np.uint8)
    Image.fromarray(pixels, mode="RGB").save(path)


def _write_mask(path: Path, with_blob: bool) -> None:
    """Write a 32x32 mask, with a blob and a speck when ``with_blob``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    array = np.zeros((32, 32), dtype=np.uint8)
    if with_blob:
        array[8:20, 10:22] = 255
        array[2:4, 2:4] = 255
    Image.fromarray(array, mode="L").save(path)


def build_willie_wound_root(root: Path, with_fuseg_train: bool = False) -> Path:
    """Create a tiny WILLIE-like tree: 4 classification + 1 FUSeg image.

    With ``with_fuseg_train`` a second FUSeg image (train split) is added so
    that training code sees both a train and a validation mask.

    Layout::

        root/
          data/AZH/train/diabetic/a.jpg
          data/AZH/train/venous/b.jpg
          data/AZH/test/pressure/c.jpg
          data/Medetec/pressure/d.jpg
          data/FUSeg/val/images/0001.png
          data/FUSeg/val/labels/0001.png
          manifests/cls_train.csv, cls_val.csv, cls_test.csv
          manifests/det_train.csv, det_val.csv
    """
    root = Path(root)
    images = {
        "data/AZH/train/diabetic/a.jpg": 1,
        "data/AZH/train/venous/b.jpg": 2,
        "data/AZH/test/pressure/c.jpg": 3,
        "data/Medetec/pressure/d.jpg": 4,
        "data/FUSeg/val/images/0001.png": 5,
    }
    for relative, seed in images.items():
        _write_rgb(root / relative, seed)
    _write_mask(root / "data/FUSeg/val/labels/0001.png", with_blob=True)

    if with_fuseg_train:
        _write_rgb(root / "data/FUSeg/train/images/0002.png", 6)
        _write_mask(root / "data/FUSeg/train/labels/0002.png", with_blob=True)

    manifest_dir = root / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    cls_train = pd.DataFrame(
        [
            {
                "image_path": "data/AZH/train/diabetic/a.jpg",
                "original_class": "diabetic",
                "unified_label": 0,
                "unified_class": "diabetic",
                "source": "AZH-azh_train",
                "azh_split": "train",
            },
            {
                "image_path": "data/AZH/train/venous/b.jpg",
                "original_class": "venous",
                "unified_label": 3,
                "unified_class": "venous",
                "source": "AZH-azh_train",
                "azh_split": "train",
            },
            {
                "image_path": "data/Medetec/pressure/d.jpg",
                "original_class": "pressure",
                "unified_label": 1,
                "unified_class": "pressure",
                "source": "Medetec",
                "azh_split": "train",
            },
        ]
    )
    cls_val = pd.DataFrame(
        columns=[
            "image_path",
            "original_class",
            "unified_label",
            "unified_class",
            "source",
            "azh_split",
        ]
    )
    cls_test = pd.DataFrame(
        [
            {
                "image_path": "data/AZH/test/pressure/c.jpg",
                "original_class": "pressure",
                "unified_label": 1,
                "unified_class": "pressure",
                "source": "AZH-azh_test",
                "azh_split": "test",
            },
        ]
    )
    cls_train.to_csv(manifest_dir / "cls_train.csv", index=False)
    cls_val.to_csv(manifest_dir / "cls_val.csv", index=False)
    cls_test.to_csv(manifest_dir / "cls_test.csv", index=False)

    det_val = pd.DataFrame(
        [
            {
                "image_path": "data/FUSeg/val/images/0001.png",
                "mask_path": "data/FUSeg/val/labels/0001.png",
                "split": "val",
                "has_wound": True,
                "bbox_yolo": "[]",
                "wound_pixels": 100,
                "source": "FUSeg",
            }
        ]
    )
    det_train = pd.DataFrame(columns=det_val.columns)
    if with_fuseg_train:
        det_train = pd.DataFrame(
            [
                {
                    "image_path": "data/FUSeg/train/images/0002.png",
                    "mask_path": "data/FUSeg/train/labels/0002.png",
                    "split": "train",
                    "has_wound": True,
                    "bbox_yolo": "[]",
                    "wound_pixels": 100,
                    "source": "FUSeg",
                }
            ]
        )
    det_train.to_csv(manifest_dir / "det_train.csv", index=False)
    det_val.to_csv(manifest_dir / "det_val.csv", index=False)
    return root
