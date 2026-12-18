"""WILLIE wound benchmark dataset for PyHealth.

The benchmark merges three public wound datasets (AZH, Medetec, FUSeg). The
classification images (AZH + Medetec) carry a five-class label, the FUSeg
images carry a binary wound mask.

Dataset: https://huggingface.co/datasets/QianGroup/willie-benchmark
Code and manifests: https://github.com/Qian-Group-HRI/Willie

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization. https://arxiv.org/abs/2610.05341
"""

import logging
import os
from pathlib import Path

import pandas as pd

from ..tasks import WILLIEClassification
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

# Five-class label space the released WILLIE weights were trained on
# (``unified_label`` of the classification manifests).
WILLIE_CLASSES = ["diabetic", "pressure", "surgical", "venous", "no_wound"]


class WILLIEDataset(BaseDataset):
    """Wound classification and segmentation benchmark (AZH, Medetec, FUSeg).

    ``prepare_metadata`` writes ``willie-metadata-pyhealth.csv`` into ``root``
    with one row per image (absolute paths). Rows have ``kind="cls"``
    (classification, from ``Manifests_and_Splits/manifests/cls_*.csv``) or
    ``kind="seg"`` (FUSeg segmentation, from
    ``data/processed/index/data_index.csv``). Use
    :class:`~pyhealth.tasks.WILLIEClassification` or
    :class:`~pyhealth.tasks.WILLIESegmentation` to build samples.

    Splits: ``split`` is the benchmark's ``train``/``val``/``test`` column. For
    the published 5-fold cross-validation, pass ``folds_path`` (the
    ``5fold_splits_v2.pt`` file shipped with the HF dataset); ``cv_fold`` then
    holds the fold in which a train+val row is the validation row (``-1`` for
    test rows and when no folds file is given). The fold indices refer to
    ``concat(cls_train, cls_val)`` (classification) and to the FUSeg
    train+val rows in index order (segmentation); the segmentation order is
    not verified against the original manifests.

    Args:
        root: Root of the GitHub repo checkout, with ``data/`` unpacked from
            ``data.tar.gz`` (so that ``verify_data.py`` passes).
        folds_path: Optional path to ``5fold_splits_v2.pt``.
        dataset_name: Optional name. Defaults to ``"willie"``.
        config_path: Optional yaml; defaults to ``configs/willie.yaml``.
        cache_dir: Optional cache directory.
        num_workers: Parallel workers.
        dev: Dev mode (limits the number of patients).

    Examples:
        >>> from pyhealth.datasets import WILLIEDataset
        >>> from pyhealth.tasks import WILLIEClassification
        >>> dataset = WILLIEDataset(root="/content/Willie")
        >>> samples = dataset.set_task(WILLIEClassification(split="test"))
    """

    def __init__(
        self,
        root: str,
        folds_path: str | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = Path(__file__).parent / "configs" / "willie.yaml"
        self.prepare_metadata(root, folds_path)
        super().__init__(
            root=root,
            tables=["willie"],
            dataset_name=dataset_name or "willie",
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @staticmethod
    def prepare_metadata(root: str, folds_path: str | None = None) -> pd.DataFrame:
        """Builds ``willie-metadata-pyhealth.csv`` in ``root``.

        Args:
            root: Repo root (contains ``Manifests_and_Splits`` and ``data``).
            folds_path: Optional ``5fold_splits_v2.pt``.

        Returns:
            The metadata table that was written.

        Raises:
            FileNotFoundError: If a manifest or an image is missing.
        """
        manifests = os.path.join(root, "Manifests_and_Splits", "manifests")
        parts = {
            s: pd.read_csv(os.path.join(manifests, f"cls_{s}.csv"))
            for s in ("train", "val", "test")
        }
        trainval = pd.concat([parts["train"], parts["val"]], ignore_index=True)
        trainval["split"] = ["train"] * len(parts["train"]) + ["val"] * len(
            parts["val"]
        )
        trainval["cv_fold"] = -1
        test = parts["test"].assign(split="test", cv_fold=-1)

        folds = None
        if folds_path is not None:
            import torch

            folds = torch.load(folds_path, map_location="cpu", weights_only=True)[
                "folds"
            ]
            for fold, idx in folds.items():
                if max(idx["cls_va"] + idx["cls_tr"]) >= len(trainval):
                    raise ValueError(
                        "folds_path does not match the classification manifests: "
                        f"fold {fold} indexes row {max(idx['cls_va'] + idx['cls_tr'])} "
                        f"but cls_train + cls_val has {len(trainval)} rows."
                    )
                trainval.loc[idx["cls_va"], "cv_fold"] = int(fold)

        cls = pd.concat([trainval, test], ignore_index=True)
        cls_rows = pd.DataFrame(
            {
                "image": cls["image_path"],
                "mask": "",
                "label": cls["unified_label"].astype(int),
                "label_name": cls["unified_class"],
                "source": cls["source"],
                "split": cls["split"],
                "cv_fold": cls["cv_fold"].astype(int),
                "kind": "cls",
            }
        )

        index = pd.read_csv(
            os.path.join(root, "data", "processed", "index", "data_index.csv")
        )
        seg = index[(index["task"] == "seg") & (index["is_labeled"] == 1)].reset_index(
            drop=True
        )
        seg_cv = pd.Series(-1, index=seg.index)
        if folds is not None:
            trainval_seg = seg[seg["split"].isin(["train", "val"])]
            for fold, idx in folds.items():
                if idx["seg_va"] and max(idx["seg_va"]) < len(trainval_seg):
                    seg_cv.loc[trainval_seg.index[idx["seg_va"]]] = int(fold)
        seg_rows = pd.DataFrame(
            {
                "image": seg["image_path"],
                "mask": seg["mask_path"],
                "label": -1,
                "label_name": "",
                "source": seg["dataset"],
                "split": seg["split"],
                "cv_fold": seg_cv.astype(int),
                "kind": "seg",
            }
        )

        df = pd.concat([cls_rows, seg_rows], ignore_index=True)
        for col in ("image", "mask"):
            df[col] = df[col].map(
                lambda p: (
                    os.path.abspath(os.path.join(root, p))
                    if isinstance(p, str) and p
                    else ""
                )
            )
        missing = [p for p in df["image"] if not os.path.isfile(p)]
        missing += [p for p in df["mask"] if p and not os.path.isfile(p)]
        if missing:
            raise FileNotFoundError(
                f"{len(missing)} files are missing (first: {missing[0]}). "
                "Unpack data.tar.gz in the repo root and run verify_data.py."
            )
        df.to_csv(os.path.join(root, "willie-metadata-pyhealth.csv"), index=False)
        return df

    @property
    def default_task(self) -> WILLIEClassification:
        """The default task: five-class wound classification."""
        return WILLIEClassification()
