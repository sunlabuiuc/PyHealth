"""Tests for WillieWoundDataset on a synthetic image tree."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from pyhealth.datasets import WillieWoundDataset
from tests.core.willie_wound_test_utils import build_willie_wound_root


@pytest.fixture()
def willie_root(tmp_path: Path) -> Path:
    """Build the synthetic WILLIE tree in a temporary directory."""
    return build_willie_wound_root(tmp_path / "willie")


def _labels(meta: pd.DataFrame) -> pd.Series:
    """Return the label column with missing values replaced by ``""``."""
    return meta["label"].fillna("").astype(str)


def test_loads_classification_and_segmentation_rows(
    willie_root: Path, tmp_path: Path
) -> None:
    """Rows carry labels, splits, sources and FUSeg masks."""
    dataset = WillieWoundDataset(root=str(willie_root), cache_dir=str(tmp_path / "c"))
    meta = pd.read_csv(dataset.metadata_path)
    masks = meta["mask_path"].fillna("").astype(str)
    assert len(meta) == 5
    assert int((_labels(meta) != "").sum()) == 4
    assert int((masks != "").sum()) == 1
    assert len(dataset.unique_patient_ids) == 5
    assert not any(willie_root.rglob("*pyhealth*"))


def test_exclude_medetec(willie_root: Path, tmp_path: Path) -> None:
    """Dropping Medetec leaves no Medetec rows."""
    dataset = WillieWoundDataset(
        root=str(willie_root),
        cache_dir=str(tmp_path / "c"),
        include_medetec=False,
    )
    meta = pd.read_csv(dataset.metadata_path)
    labels = _labels(meta)
    sources = meta.loc[labels != "", "source"].astype(str)
    assert int(sources.str.contains("Medetec").sum()) == 0
    assert int((labels != "").sum()) == 3


def test_variants_share_cache_without_clobbering(
    willie_root: Path, tmp_path: Path
) -> None:
    """Two dataset variants keep separate metadata files."""
    cache = str(tmp_path / "c")
    full = WillieWoundDataset(root=str(willie_root), cache_dir=cache)
    azh_only = WillieWoundDataset(
        root=str(willie_root), cache_dir=cache, include_medetec=False
    )
    assert full.metadata_path != azh_only.metadata_path
    assert int((_labels(pd.read_csv(full.metadata_path)) != "").sum()) == 4
    assert int((_labels(pd.read_csv(azh_only.metadata_path)) != "").sum()) == 3


def test_missing_manifest_raises(willie_root: Path, tmp_path: Path) -> None:
    """A missing classification manifest raises ``FileNotFoundError``."""
    (willie_root / "manifests" / "cls_train.csv").unlink()
    with pytest.raises(FileNotFoundError):
        WillieWoundDataset(root=str(willie_root), cache_dir=str(tmp_path / "c"))


def test_invalid_arguments_raise(willie_root: Path, tmp_path: Path) -> None:
    """Unknown splits and a missing root are rejected."""
    with pytest.raises(ValueError):
        WillieWoundDataset(
            root=str(willie_root), cache_dir=str(tmp_path / "c"), splits=("bogus",)
        )
    with pytest.raises(FileNotFoundError):
        WillieWoundDataset(root=str(tmp_path / "missing"))


def test_default_task(willie_root: Path, tmp_path: Path) -> None:
    """The default task is the classification task."""
    dataset = WillieWoundDataset(root=str(willie_root), cache_dir=str(tmp_path / "c"))
    assert dataset.default_task.task_name == "WillieWoundClassification"
