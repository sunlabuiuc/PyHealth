"""PyHealth dataset for the ACDC cardiac cine MRI segmentation challenge.

Dataset link:
    https://www.creatis.insa-lyon.fr/Challenge/acdc/

Dataset paper: (please cite if you use this dataset)
    Bernard, O., Lalande, A., Zotti, C., et al. "Deep Learning Techniques for
    Automatic MRI Cardiac Multi-Structures Segmentation and Diagnosis: Is the
    Problem Solved?" IEEE Transactions on Medical Imaging 37(11), 2018.

Description:
    150 patients (100 in ``training/``, 50 in ``testing/``) with short-axis
    cine MRI. Each patient has an end-diastolic (ED) and an end-systolic (ES)
    frame with expert masks for the right ventricle, the myocardium and the
    left ventricle. The five diagnostic groups (normal, previous infarction,
    dilated and hypertrophic cardiomyopathy, abnormal right ventricle) are
    kept as an attribute.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from .base_dataset import BaseDataset
from .msd import MSDSegmentationDataset, _resolve_metadata_dir

logger = logging.getLogger(__name__)

ACDC_LABELS = {"0": "background", "1": "RV", "2": "myocardium", "3": "LV"}


def _read_info(path: Path) -> dict:
    """Parse a patient's ``Info.cfg`` (``key: value`` lines)."""
    info = {}
    for line in path.read_text().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            info[key.strip()] = value.strip()
    return info


class ACDCDataset(MSDSegmentationDataset):
    """ACDC cardiac cine MRI segmentation dataset.

    One case per patient and phase: the ED frame and the ES frame of a patient
    share a ``patient_id``, so patient-level splits keep them together. Only
    the labelled phases are used (the 4D series is not read). The dataset
    shares its metadata table and task with the Medical Segmentation
    Decathlon loaders, so :class:`~pyhealth.tasks.MSDSegmentationTask` builds
    its samples.

    All 150 patients are annotated (the 50 patients of ``testing/`` included), so
    every labelled case is marked ``split="train"``, which is what the shared task
    reads; the official folder is kept in ``official_split`` and benchmarks draw
    their own patient-level splits.

    Getting the data:
        - Source: https://www.creatis.insa-lyon.fr/Challenge/acdc/
        - Access: free registration; the data licence forbids redistribution.
        - ``root``: the folder holding ``training/`` and ``testing/``.

    Args:
        root: Root directory with ``training/`` and ``testing/``.
        dataset_name: Optional dataset name.
        config_path: Optional dataset table configuration.
        cache_dir: Directory for processed caches and default metadata.
        metadata_dir: Explicit directory for the generated metadata CSV.
        num_workers: Number of workers for dataset processing.
        dev: Whether to limit the dataset to 1000 patients.
        refresh_metadata: Regenerate the metadata CSV even if it exists.

    Examples:
        >>> from pyhealth.datasets import ACDCDataset
        >>> dataset = ACDCDataset(root="/path/to/ACDC")  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
    """

    default_dataset_name = "acdc"
    download_url = None

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        source_root = Path(root).expanduser().resolve()
        if not (source_root / "training").is_dir():
            raise FileNotFoundError(f"ACDC training folder not found under {source_root}.")
        name = dataset_name or self.default_dataset_name
        self.source_root = source_root
        self.metadata_dir = (
            Path(metadata_dir).expanduser() if metadata_dir is not None else _resolve_metadata_dir(cache_dir, name)
        )
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.metadata_dir / "msd-metadata-pyhealth.csv"
        if refresh_metadata or not self.metadata_path.exists():
            self.prepare_metadata()
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "msd.yaml")
        BaseDataset.__init__(
            self,
            root=str(self.metadata_dir),
            tables=[self.default_table],
            dataset_name=name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    @property
    def _specification(self) -> dict:
        return {"channel_names": {"0": "MRI"}, "labels": ACDC_LABELS}

    def prepare_metadata(self) -> None:
        """Write one metadata row per labelled frame (ED and ES) of every patient."""
        labels = json.dumps(ACDC_LABELS)
        rows = []
        for split in ("training", "testing"):
            folder = self.source_root / split
            if not folder.is_dir():
                continue
            for patient in sorted(p for p in folder.iterdir() if p.is_dir() and p.name.startswith("patient")):
                info_path = patient / "Info.cfg"
                info = _read_info(info_path) if info_path.exists() else {}
                for phase in ("ED", "ES"):
                    if phase not in info:
                        logger.warning("%s: no %s frame listed in Info.cfg; skipping it", patient.name, phase)
                        continue
                    frame = f"{int(info[phase]):02d}"
                    image = patient / f"{patient.name}_frame{frame}.nii.gz"
                    label = patient / f"{patient.name}_frame{frame}_gt.nii.gz"
                    if not image.exists():
                        logger.warning("%s: %s not found; skipping it", patient.name, image.name)
                        continue
                    rows.append(
                        {
                            "patient_id": patient.name,
                            "record_id": f"{patient.name}_{phase}",
                            "image_path": str(image),
                            "label_path": str(label) if label.exists() else "",
                            "modality": "MRI",
                            "channels": 1,
                            "split": "train",          # every ACDC frame is annotated; the shared task reads "train" rows
                            "official_split": split,
                            "labels": labels,
                            "tensor_image_size": "3D",
                            "group": info.get("Group", ""),
                        }
                    )
        if not rows:  # an empty table would be kept and reused by later runs
            raise ValueError(f"no ED or ES frames found under {self.source_root}")
        pd.DataFrame(rows).to_csv(self.metadata_path, index=False)
        logger.info("Wrote %d ACDC cases to %s", len(rows), self.metadata_path)
