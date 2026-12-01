"""SHHS Dataset - PyHealth 2.0 migration.

Migrated from BaseSignalDataset (1.x) to BaseDataset (2.0) following
the TUEV reference port. The dataset indexes EDF signal files and
Profusion XML annotation files into metadata CSVs, then delegates
to BaseDataset for sample construction.
"""

import logging
import os
from pathlib import Path
from typing import Optional

import pandas as pd

from .base_dataset import BaseDataset
from .metadata_csv import metadata_cache_dir

logger = logging.getLogger(__name__)


def _parse_patient_id(file_name: str) -> str:
    """Extract patient ID from SHHS EDF filename.

    Args:
        file_name: e.g. ``shhs1-200001.edf``

    Returns:
        Patient ID, e.g. ``200001``
    """
    return file_name.split("-")[1].split(".")[0]


class SHHSDataset(BaseDataset):
    """Base EEG dataset for Sleep Heart Health Study (SHHS).

    The Sleep Heart Health Study (SHHS) is a multi-center cohort study
    implemented by the National Heart Lung & Blood Institute to determine
    the cardiovascular and other consequences of sleep-disordered breathing.
    In all, 6,441 men and women aged 40 years and older were enrolled
    between November 1, 1995 and January 31, 1998 to take part in SHHS
    Visit 1. During exam cycle 3 (January 2001 - June 2003), a second
    polysomnogram (SHHS Visit 2) was obtained in 3,295 of the participants.

    Getting the data:
        - Source: https://sleepdata.org/datasets/shhs (NSRR)
        - Access: restricted. Create an NSRR account and submit a data
          access request; approval is manual.
        - Download: once approved, use the NSRR downloader
          (``gem install nsrr``, then ``nsrr download shhs/polysomnography``).
        - ``root``: the ``polysomnography`` folder, which holds ``edfs/``
          and ``annotations-events-profusion/``.

    Args:
        root: the ``polysomnography`` folder (holds ``edfs/`` and
            ``annotations-events-profusion/``).
        dataset_name: name of the dataset. Defaults to ``"shhs"``.
        config_path: Optional configuration file path. Defaults to
            ``configs/shhs.yaml``.
        dev: whether to enable dev mode (only use a small subset of the
            data). Default is False.

    Examples:
        >>> from pyhealth.datasets import SHHSDataset
        >>> dataset = SHHSDataset(
        ...     root="/srv/local/data/SHHS/polysomnography",
        ... )
        >>> dataset.stats()
    """

    def __init__(
        self,
        root: str,
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        dev: bool = False,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "shhs.yaml")

        self.root = root
        self.dev = dev

        self.prepare_metadata()

        # Determine where the CSVs are located (shared directory or cache)
        root_path = Path(root)
        cache_dir = metadata_cache_dir(root, "shhs")

        use_cache = False
        for table in ("shhs1", "shhs2"):
            shared_csv = root_path / f"shhs-{table}-pyhealth.csv"
            cache_csv = cache_dir / f"shhs-{table}-pyhealth.csv"
            if not shared_csv.exists() and cache_csv.exists():
                use_cache = True
                break

        if use_cache:
            logger.info("Using cached metadata from %s", cache_dir)
            root = str(cache_dir)

        super().__init__(
            root=root,
            tables=["shhs1", "shhs2"],
            dataset_name=dataset_name or "shhs",
            config_path=config_path,
            **kwargs,
        )

    def prepare_metadata(self) -> None:
        """Build and save processed metadata CSVs for SHHS1 and SHHS2.

        Writes:
        - ``<root>/shhs-shhs1-pyhealth.csv``
        - ``<root>/shhs-shhs2-pyhealth.csv``

        If ``root`` is not writable, the CSVs go to
        ``~/.cache/pyhealth/shhs/<hash of root>/`` instead.

        SHHS1 filenames: ``shhs1-200001.edf``
        SHHS2 filenames: ``shhs2-200001.edf``
        """
        root = Path(self.root)
        cache_dir = metadata_cache_dir(root, "shhs")

        for visit in ("shhs1", "shhs2"):
            shared_csv = root / f"shhs-{visit}-pyhealth.csv"
            cache_csv = cache_dir / f"shhs-{visit}-pyhealth.csv"
            if shared_csv.exists() or cache_csv.exists():
                continue

            edf_dir = root / "edfs" / visit
            if not edf_dir.is_dir():
                logger.warning("EDF directory not found: %s", edf_dir)
                continue

            rows: list[dict] = []
            for edf_path in sorted(edf_dir.glob("*.edf")):
                pid = _parse_patient_id(edf_path.name)
                if self.dev and len(rows) >= 5:
                    break

                # Determine annotation file path
                if visit == "shhs1":
                    label_file = os.path.join(
                        "annotations-events-profusion", visit,
                        f"{visit}-{pid}-profusion.xml",
                    )
                else:
                    label_file = os.path.join(
                        "annotations-events-profusion", "label",
                        f"{visit}-{pid}-profusion.xml",
                    )

                rows.append({
                    "patient_id": pid,
                    "signal_file": str(edf_path),
                    "label_file": label_file,
                })

            if not rows:
                continue

            df = pd.DataFrame(rows)
            df.sort_values("patient_id", inplace=True, na_position="last")
            df.reset_index(drop=True, inplace=True)

            # Try shared location first, fall back to cache
            try:
                shared_csv.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(shared_csv, index=False)
                logger.info("Wrote %s metadata to %s", visit, shared_csv)
            except (PermissionError, OSError):
                cache_dir.mkdir(parents=True, exist_ok=True)
                df.to_csv(cache_csv, index=False)
                logger.info("Wrote %s metadata to cache: %s", visit, cache_csv)
