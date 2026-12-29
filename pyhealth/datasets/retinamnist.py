"""PyHealth dataset for RetinaMNIST (diabetic retinopathy grading from fundus images).

Dataset link:
    https://medmnist.com/

Dataset paper: (please cite if you use this dataset)
    Yang, J., Shi, R., Wei, D., et al. "MedMNIST v2 - A large-scale lightweight
    benchmark for 2D and 3D biomedical image classification." Scientific Data
    10, 41 (2023). The images come from the DeepDRiD challenge.

Description:
    1,600 retinal fundus images graded 0 to 4 for diabetic retinopathy severity
    (no DR, mild, moderate, severe, proliferative), an ordered scale. The
    official split is 1,080 training, 120 validation and 400 test images; it is
    kept as an attribute. The images have no patient identifier, so every image
    is its own patient.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .base_dataset import BaseDataset, _default_cache_dir

logger = logging.getLogger(__name__)

RETINAMNIST_GRADES = ("0", "1", "2", "3", "4")
_SPLITS = ("train", "val", "test")
_METADATA_FILE = "retinamnist-metadata-pyhealth.csv"
_SOURCE_FILE = "retinamnist-source-pyhealth.json"


class RetinaMNISTDataset(BaseDataset):
    """RetinaMNIST fundus images graded for diabetic retinopathy (ordered, 0 to 4).

    The ``.npz`` archive is unpacked once into PNG files and a metadata table in
    ``metadata_dir``; the source archive is never modified.

    Getting the data:
        - Source: https://zenodo.org/records/10519652 (``retinamnist_224.npz`` for
          224 px images, ``retinamnist.npz`` for 28 px).
        - Access: open, CC BY 4.0.
        - ``root``: the folder holding the ``.npz`` archive.

    Args:
        root: Directory with the archive.
        archive: Archive file name. Defaults to ``retinamnist_224.npz``.
        dataset_name: Optional dataset name.
        config_path: Optional dataset table configuration.
        cache_dir: Directory for processed caches and default metadata.
        metadata_dir: Directory for the PNG files and the metadata CSV.
        num_workers: Number of workers for dataset processing.
        dev: Whether to limit the dataset to 1000 patients.
        refresh_metadata: Unpack the archive again. It is also unpacked again when the
            archive differs from the one the files were written from.

    Examples:
        >>> from pyhealth.datasets import RetinaMNISTDataset
        >>> dataset = RetinaMNISTDataset(root="/path/to/medmnist")  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
    """

    default_dataset_name = "retinamnist"

    def __init__(
        self,
        root: str,
        archive: str = "retinamnist_224.npz",
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        self.source_path = Path(root).expanduser().resolve() / archive
        if not self.source_path.exists():
            raise FileNotFoundError(f"RetinaMNIST archive not found at {self.source_path}.")
        name = dataset_name or self.default_dataset_name
        if metadata_dir is not None:
            self.metadata_dir = Path(metadata_dir).expanduser()
        elif cache_dir is not None:
            self.metadata_dir = Path(cache_dir).expanduser() / name
        else:
            self.metadata_dir = _default_cache_dir(name)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.metadata_dir / _METADATA_FILE
        if refresh_metadata or not self.metadata_path.exists() or self._unpacked_source() != self._current_source():
            self.prepare_metadata()
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "retinamnist.yaml")
        super().__init__(
            root=str(self.metadata_dir),
            tables=["retinamnist"],
            dataset_name=name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def _current_source(self) -> dict:
        stat = self.source_path.stat()
        return {"archive": str(self.source_path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}

    def _unpacked_source(self) -> dict | None:
        """The archive the files in ``metadata_dir`` were unpacked from, or None."""
        path = self.metadata_dir / _SOURCE_FILE
        return json.loads(path.read_text()) if path.is_file() else None

    def prepare_metadata(self) -> None:
        """Write the images as PNG files and one metadata row per image."""
        from PIL import Image

        images_dir = self.metadata_dir / "images"
        images_dir.mkdir(exist_ok=True)
        rows = []
        with np.load(self.source_path) as archive:
            for split in _SPLITS:
                pixels, labels = archive[f"{split}_images"], archive[f"{split}_labels"].reshape(-1)
                for index, (pixel, label) in enumerate(zip(pixels, labels)):
                    image_id = f"{split}_{index:04d}"
                    path = images_dir / f"{image_id}.png"
                    Image.fromarray(pixel).save(path)
                    rows.append({"image_id": image_id, "path": str(path), "grade": str(int(label)), "split": split})
        pd.DataFrame(rows).to_csv(self.metadata_path, index=False)
        (self.metadata_dir / _SOURCE_FILE).write_text(json.dumps(self._current_source()))
        logger.info("Wrote %d RetinaMNIST images to %s", len(rows), self.metadata_dir)
