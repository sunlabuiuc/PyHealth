"""WILLIE wound-image benchmark dataset (classification + FUSeg masks).

Author: Ruolong Mao (NetID: ruolong2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization
Paper link: https://arxiv.org/abs/2610.05341
Description: Loads the public WILLIE HF/GitHub manifests into PyHealth as
    one patient per image, with optional Medetec filtering for source
    ablations and FUSeg mask paths for mask-to-box localization checks.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from filelock import FileLock
from PIL import Image
from scipy import ndimage

from .base_dataset import BaseDataset
from .imaging.io import _absolute_path, _resolve_metadata_dir

logger = logging.getLogger(__name__)

WILLIE_WOUND_CLASSES: tuple[str, ...] = (
    "diabetic",
    "pressure",
    "surgical",
    "venous",
    "no_wound",
)
"""Five-class taxonomy in the released ``unified_label`` index order."""

_CLS_MANIFESTS: dict[str, str] = {
    "train": "cls_train.csv",
    "val": "cls_val.csv",
    "test": "cls_test.csv",
}
_DET_MANIFESTS: tuple[str, ...] = ("det_train.csv", "det_val.csv")
_METADATA_CSV = "willie-wound-metadata-pyhealth.csv"
_MARKER = "willie-wound-metadata-source.txt"


def masks_to_boxes(
    mask: np.ndarray,
    threshold: float = 0.5,
    min_component_pixels: int = 20,
) -> list[tuple[float, float, float, float]]:
    """Convert a binary wound mask into axis-aligned boxes.

    Matches the WILLIE inference rule: threshold the mask, drop connected
    components (8-connected, as in the released code) smaller than
    ``min_component_pixels``, and emit one ``(x1, y1, x2, y2)`` box in pixel
    coordinates per remaining component.

    Args:
        mask: 2-D array. Values in ``[0, 1]`` or ``{0, 255}``.
        threshold: Pixel threshold after scaling the mask to ``[0, 1]``.
        min_component_pixels: Minimum component area in pixels.

    Returns:
        List of ``(x1, y1, x2, y2)`` boxes. Empty when no wound remains.

    Raises:
        ValueError: If ``mask`` is not 2-D or the thresholds are invalid.

    Examples:
        >>> mask = np.zeros((8, 8), dtype=np.float32)
        >>> mask[2:6, 3:7] = 1.0
        >>> masks_to_boxes(mask, threshold=0.5, min_component_pixels=4)
        [(3.0, 2.0, 7.0, 6.0)]
    """
    if mask.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {mask.shape}")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError(f"threshold must be in [0, 1], got {threshold}")
    if min_component_pixels < 0:
        raise ValueError(
            f"min_component_pixels must be >= 0, got {min_component_pixels}"
        )

    array = mask.astype(np.float32)
    if array.max() > 1.0:
        array = array / 255.0
    binary = (array >= threshold).astype(np.uint8)
    if binary.max() == 0:
        return []

    labeled, _ = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    areas = np.bincount(labeled.ravel())
    boxes: list[tuple[float, float, float, float]] = []
    for index, region in enumerate(ndimage.find_objects(labeled), start=1):
        if region is None or areas[index] < min_component_pixels:
            continue
        rows, cols = region
        boxes.append(
            (
                float(cols.start),
                float(rows.start),
                float(cols.stop),
                float(rows.stop),
            )
        )
    return boxes


def box_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Return the intersection-over-union of two ``(x1, y1, x2, y2)`` boxes.

    Args:
        box_a: First box as ``(x1, y1, x2, y2)``.
        box_b: Second box as ``(x1, y1, x2, y2)``.

    Returns:
        The IoU in ``[0, 1]``; ``0.0`` when the boxes do not overlap.

    Examples:
        >>> round(box_iou((0, 0, 2, 2), (1, 1, 3, 3)), 3)
        0.143
    """
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0.0:
        return 0.0
    return float(inter / union)


def average_precision_at_iou(
    predictions: Sequence[tuple[float, float, float, float]],
    targets: Sequence[tuple[float, float, float, float]],
    iou_threshold: float = 0.5,
) -> float:
    """Compute the AP@IoU of one image (greedy matching, score-free).

    As in the released WILLIE notebook (``06_WILLIE_MINI.ipynb``), the value
    is precision times recall of the predicted boxes at the IoU threshold,
    not the area under a ranked precision-recall curve as in COCO.

    Args:
        predictions: Predicted boxes.
        targets: Ground-truth boxes.
        iou_threshold: Minimum IoU to count a match.

    Returns:
        Average precision in ``[0, 1]``. Empty/empty is 1.0.

    Examples:
        >>> average_precision_at_iou([(0, 0, 2, 2)], [(0, 0, 2, 2)])
        1.0
        >>> average_precision_at_iou([(0, 0, 2, 2)], [(5, 5, 7, 7)])
        0.0
    """
    if len(targets) == 0 and len(predictions) == 0:
        return 1.0
    if len(targets) == 0 or len(predictions) == 0:
        return 0.0

    matched: set[int] = set()
    true_positive = 0
    false_positive = 0
    for pred in predictions:
        best_iou = 0.0
        best_j = -1
        for j, target in enumerate(targets):
            if j in matched:
                continue
            iou = box_iou(pred, target)
            if iou > best_iou:
                best_iou = iou
                best_j = j
        if best_iou >= iou_threshold and best_j >= 0:
            true_positive += 1
            matched.add(best_j)
        else:
            false_positive += 1
    false_negative = len(targets) - len(matched)
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)
    if precision + recall <= 0:
        return 0.0
    return float(precision * recall)


def load_mask_array(path: str | Path) -> np.ndarray:
    """Load a wound mask image as a 2-D float array in ``[0, 1]``.

    Args:
        path: Path to a mask image; values above 1 are read as 0-255.

    Returns:
        A ``float32`` array of shape ``(height, width)``.

    Examples:
        >>> mask = load_mask_array("data/FUSeg/val/labels/0001.png")  # doctest: +SKIP
        >>> mask.shape  # doctest: +SKIP
        (512, 512)
    """
    with Image.open(path) as handle:
        array = np.asarray(handle.convert("L"), dtype=np.float32)
    if array.max() > 1.0:
        array = array / 255.0
    return array


class WillieWoundDataset(BaseDataset):
    """WILLIE wound photos: five-class taxonomy plus FUSeg masks.

    Loads the public WILLIE benchmark layout used by Maddikunta et al.
    (arXiv:2610.05341). Classification uses the released
    ``cls_{train,val,test}.csv`` splits (1,314 images: 918 / 162 / 234).
    The AZH test split is the official hold-out; Medetec never appears in
    it. FUSeg mask paths from ``det_*.csv`` are indexed for segmentation
    and for the paper's mask-to-box localization rule.

    Getting the data:
        - Benchmark: https://huggingface.co/datasets/QianGroup/willie-benchmark
        - Unpack ``data.tar.gz`` so ``root`` contains ``data/`` and place the
          CSVs under ``root/manifests/`` (or pass ``manifest_dir``).
        - Code / split copies: https://github.com/Qian-Group-HRI/Willie

    Args:
        root: Folder with ``data/AZH``, ``data/Medetec``, ``data/FUSeg``.
        include_medetec: Keep Medetec classification rows. Defaults to True.
        include_segmentation: Index FUSeg mask rows from detection CSVs.
            Defaults to True.
        splits: Classification splits to load. Defaults to all three.
        manifest_dir: Directory with the CSV manifests. Defaults to
            ``root/manifests``.
        dataset_name: Dataset name. Defaults to ``"willie_wound"``.
        config_path: YAML table config. Defaults to the bundled file.
        cache_dir: PyHealth cache directory.
        metadata_dir: Directory for the derived metadata CSV. Defaults to a
            per-variant folder under the cache so datasets built with
            different ``include_medetec`` / ``include_segmentation`` /
            ``splits`` settings never overwrite each other.
        num_workers: Workers for dataset processing.
        dev: Limit to 1000 patients when True.
        refresh_metadata: Rebuild the metadata CSV even if current.

    Examples:
        >>> from pyhealth.datasets import WillieWoundDataset
        >>> dataset = WillieWoundDataset(root="/data/willie")  # doctest: +SKIP
        >>> samples = dataset.set_task()  # doctest: +SKIP
    """

    default_dataset_name = "willie_wound"
    default_table = "willie_wound"

    def __init__(
        self,
        root: str,
        include_medetec: bool = True,
        include_segmentation: bool = True,
        splits: Sequence[str] = ("train", "val", "test"),
        manifest_dir: str | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        """Validate the arguments, build the metadata CSV and load it."""
        if isinstance(splits, str):
            splits = (splits,)
        unknown = set(splits) - set(_CLS_MANIFESTS)
        if unknown or not splits:
            raise ValueError(
                f"splits must be a non-empty subset of "
                f"{sorted(_CLS_MANIFESTS)}, got {list(splits)}."
            )
        self.splits = tuple(s for s in _CLS_MANIFESTS if s in splits)
        self.include_medetec = bool(include_medetec)
        self.include_segmentation = bool(include_segmentation)
        self.source_root = Path(root).expanduser().resolve()
        if not self.source_root.is_dir():
            raise FileNotFoundError(f"root does not exist: {self.source_root}")

        self.manifest_dir = (
            Path(manifest_dir).expanduser().resolve()
            if manifest_dir is not None
            else self.source_root / "manifests"
        )
        if not self.manifest_dir.is_dir():
            raise FileNotFoundError(
                f"manifest directory not found: {self.manifest_dir}. "
                "Copy the WILLIE cls_*.csv / det_*.csv files there."
            )

        name = dataset_name or self.default_dataset_name
        variant = (
            f"medetec{int(self.include_medetec)}"
            f"_seg{int(self.include_segmentation)}"
            f"_{'-'.join(self.splits)}"
        )
        self.metadata_dir = (
            Path(metadata_dir).expanduser()
            if metadata_dir is not None
            else _resolve_metadata_dir(cache_dir, name) / variant
        )
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.metadata_dir / _METADATA_CSV
        marker = self.metadata_dir / _MARKER
        source_key = self._source_key()
        with FileLock(str(self.metadata_path) + ".lock"):
            current = marker.read_text().strip() if marker.exists() else None
            if (
                refresh_metadata
                or not self.metadata_path.exists()
                or current != source_key
            ):
                self.prepare_metadata()
                marker.write_text(source_key)

        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "willie_wound.yaml")
        super().__init__(
            root=str(self.metadata_dir),
            tables=[self.default_table],
            dataset_name=name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def _source_key(self) -> str:
        """Hash of the inputs the metadata CSV depends on."""
        parts = [
            str(self.source_root),
            str(self.manifest_dir),
            f"include_medetec={self.include_medetec}",
            f"include_segmentation={self.include_segmentation}",
            f"splits={','.join(self.splits)}",
        ]
        for split in self.splits:
            path = self.manifest_dir / _CLS_MANIFESTS[split]
            if path.exists():
                stat = path.stat()
                parts.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
        if self.include_segmentation:
            for name in _DET_MANIFESTS:
                path = self.manifest_dir / name
                if path.exists():
                    stat = path.stat()
                    parts.append(f"{path}:{stat.st_size}:{stat.st_mtime_ns}")
        return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()

    def prepare_metadata(self) -> None:
        """Write one metadata row per image under ``metadata_dir``.

        Raises:
            FileNotFoundError: If a required classification CSV is missing
                or no image files resolve under ``root``.
            ValueError: If a classification row has an unknown label.
        """
        frames: list[pd.DataFrame] = []
        for split in self.splits:
            csv_path = self.manifest_dir / _CLS_MANIFESTS[split]
            if not csv_path.exists():
                raise FileNotFoundError(f"Missing classification manifest: {csv_path}")
            frame = pd.read_csv(csv_path)
            required = {
                "image_path",
                "unified_class",
                "source",
            }
            missing = required - set(frame.columns)
            if missing:
                raise ValueError(f"{csv_path.name} missing columns: {sorted(missing)}")
            if not self.include_medetec:
                frame = frame[
                    ~frame["source"]
                    .astype(str)
                    .str.contains("Medetec", case=False, na=False)
                ]
            rows = []
            for _, row in frame.iterrows():
                relative = str(row["image_path"])
                absolute = _absolute_path(self.source_root, relative)
                label = str(row["unified_class"]).strip()
                if label not in WILLIE_WOUND_CLASSES:
                    raise ValueError(
                        f"Unknown unified_class {label!r} in {csv_path.name}"
                    )
                if not Path(absolute).is_file():
                    logger.warning("Missing image, skipping: %s", absolute)
                    continue
                rows.append(
                    {
                        "patient_id": relative.replace("/", "__"),
                        "record_id": relative,
                        "path": absolute,
                        "label": label,
                        "split": split,
                        "source": str(row["source"]),
                        "mask_path": "",
                    }
                )
            if rows:
                frames.append(pd.DataFrame(rows))

        if self.include_segmentation:
            for name in _DET_MANIFESTS:
                csv_path = self.manifest_dir / name
                if not csv_path.exists():
                    logger.warning("Missing detection manifest: %s", csv_path)
                    continue
                frame = pd.read_csv(csv_path)
                if "mask_path" not in frame.columns:
                    continue
                rows = []
                for _, row in frame.iterrows():
                    mask_rel = row.get("mask_path", "")
                    if pd.isna(mask_rel) or not str(mask_rel).strip():
                        continue
                    relative = str(row["image_path"])
                    absolute = _absolute_path(self.source_root, relative)
                    mask_abs = _absolute_path(self.source_root, str(mask_rel))
                    if not Path(absolute).is_file() or not Path(mask_abs).is_file():
                        logger.warning(
                            "Missing FUSeg image/mask, skipping: %s", relative
                        )
                        continue
                    split = str(row.get("split", "train"))
                    rows.append(
                        {
                            "patient_id": f"seg__{relative.replace('/', '__')}",
                            "record_id": f"seg/{relative}",
                            "path": absolute,
                            "label": "",
                            "split": split,
                            "source": str(row.get("source", "FUSeg")),
                            "mask_path": mask_abs,
                        }
                    )
                if rows:
                    frames.append(pd.DataFrame(rows))

        if not frames:
            raise FileNotFoundError(
                f"No WILLIE images found under {self.source_root} with "
                f"manifests in {self.manifest_dir}."
            )
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(self.metadata_path, index=False)
        n_cls = int((out["label"] != "").sum())
        n_seg = int((out["mask_path"].astype(str) != "").sum())
        logger.info(
            "Wrote %d WILLIE rows to %s (%d classification, %d with masks, "
            "include_medetec=%s)",
            len(out),
            self.metadata_path,
            n_cls,
            n_seg,
            self.include_medetec,
        )

    @property
    def default_task(self) -> Any:
        """Return :class:`~pyhealth.tasks.WillieWoundClassification`."""
        from ..tasks.willie_wound_classification import WillieWoundClassification

        return WillieWoundClassification()
