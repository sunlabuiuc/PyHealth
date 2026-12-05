"""SHHS Dataset - PyHealth 2.0 migration.

Migrated from ``BaseSignalDataset`` (1.x) to ``BaseDataset`` (2.0) following
the TUEV / CHB-MIT reference ports. The dataset indexes EDF signal files and
Profusion XML annotation files into per-visit metadata CSVs, then delegates to
:class:`~pyhealth.datasets.BaseDataset` for sample construction.

``prepare_metadata`` writes one CSV per visit (``shhs1``, ``shhs2``) next to
the raw files, or under ``~/.cache/pyhealth/shhs/<hash of root>`` when the
dataset directory is not writable. ``signal_file`` and ``label_file`` are
stored as **absolute** paths so downstream tasks can open them directly
regardless of the working directory (see ``chbmit.py``).

``dev`` mode is handled by ``BaseDataset`` (it caps the number of patients
loaded); the metadata CSV always contains the full patient set, so a dev run
followed by a full run both see every patient.
"""

import logging
from pathlib import Path

import pandas as pd

from .base_dataset import BaseDataset
from .metadata_csv import (
    metadata_cache_dir,
    metadata_csv_exists,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

# Profusion annotation sub-folder per visit. SHHS1 annotations live under
# ``annotations-events-profusion/shhs1/``; SHHS2 under ``.../label/``.
_LABEL_SUBDIR = {"shhs1": "shhs1", "shhs2": "label"}


def _parse_patient_id(file_name: str) -> str:
    """Extract patient ID from an SHHS EDF filename.

    Args:
        file_name: e.g. ``shhs1-200001.edf``

    Returns:
        Patient ID, e.g. ``200001``.
    """
    return file_name.split("-")[1].split(".")[0]


def _label_rel_path(visit: str, patient_id: str) -> str:
    """Return the Profusion annotation path relative to the dataset root.

    Args:
        visit: ``"shhs1"`` or ``"shhs2"``.
        patient_id: SHHS patient ID.

    Returns:
        e.g. ``annotations-events-profusion/shhs1/shhs1-200001-profusion.xml``
    """
    return (
        f"annotations-events-profusion/{_LABEL_SUBDIR[visit]}/"
        f"{visit}-{patient_id}-profusion.xml"
    )


class SHHSDataset(BaseDataset):
    """Base EEG dataset for the Sleep Heart Health Study (SHHS).

    The Sleep Heart Health Study (SHHS) is a multi-center cohort study
    implemented by the National Heart, Lung, and Blood Institute to determine
    the cardiovascular and other consequences of sleep-disordered breathing.
    6,441 men and women aged 40 years and older were enrolled between
    November 1, 1995 and January 31, 1998 for SHHS Visit 1; a second
    polysomnogram (SHHS Visit 2) was obtained in 3,295 participants during
    exam cycle 3 (January 2001 - June 2003).

    Getting the data:
        - Source: https://sleepdata.org/datasets/shhs (NSRR)
        - Access: restricted. Create an NSRR account and submit a data access
          request; approval is manual.
        - Download: once approved, ``gem install nsrr`` then
          ``nsrr download shhs/polysomnography``.
        - ``root``: the ``polysomnography`` folder, which holds ``edfs/`` and
          ``annotations-events-profusion/``.

    Args:
        root: the ``polysomnography`` folder (holds ``edfs/`` and
            ``annotations-events-profusion/``).
        dataset_name: name of the dataset. Defaults to ``"shhs"``.
        config_path: Optional configuration file path. Defaults to
            ``configs/shhs.yaml``.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`
            (``dev``, ``cache_dir``, ``num_workers``).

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
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "shhs.yaml")

        self.root = root
        self.prepare_metadata()

        # Determine where the CSVs are located (shared directory or cache).
        # The raw root wins; the home cache is used only when a CSV is present
        # there and absent from the raw root.
        root_path = Path(root)
        cache_dir = metadata_cache_dir(root, "shhs")
        use_cache = False
        for visit in ("shhs1", "shhs2"):
            csv_name = f"shhs-{visit}-pyhealth.csv"
            if not (root_path / csv_name).exists() and (cache_dir / csv_name).exists():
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
        """Build and save per-visit metadata CSVs for SHHS1 and SHHS2.

        Writes ``shhs-shhs1-pyhealth.csv`` and ``shhs-shhs2-pyhealth.csv``
        next to the raw files, or under
        ``~/.cache/pyhealth/shhs/<hash of root>`` when the dataset directory
        is not writable.

        ``signal_file`` is the absolute path to the EDF recording and
        ``label_file`` is the absolute path to the Profusion XML annotation,
        so downstream tasks can open either directly regardless of the working
        directory. A visit whose EDF directory is missing is skipped (and
        logged). An existing CSV, in ``root`` or in the cache, is left
        untouched.

        Returns:
            None. Each CSV path is either ``<root>/shhs-<visit>-pyhealth.csv``
            or ``~/.cache/pyhealth/shhs/<hash of root>/shhs-<visit>-pyhealth.csv``.
        """
        root = Path(self.root)
        for visit in ("shhs1", "shhs2"):
            csv_name = f"shhs-{visit}-pyhealth.csv"
            if metadata_csv_exists(root, "shhs", csv_name):
                continue

            edf_dir = root / "edfs" / visit
            if not edf_dir.is_dir():
                logger.warning("EDF directory not found: %s", edf_dir)
                continue

            rows: list[dict] = []
            for edf_path in sorted(edf_dir.glob("*.edf")):
                patient_id = _parse_patient_id(edf_path.name)
                label_rel = _label_rel_path(visit, patient_id)
                label_path = root / label_rel
                if not label_path.is_file():
                    logger.warning(
                        "No Profusion annotation for %s; skipped", edf_path.name
                    )
                    continue
                rows.append(
                    {
                        "patient_id": patient_id,
                        "signal_file": str(edf_path.resolve()),
                        "label_file": str(label_path.resolve()),
                    }
                )

            if not rows:
                logger.warning("No EDF recordings found under %s", edf_dir)
                continue

            df = pd.DataFrame(rows)
            df.sort_values("patient_id", inplace=True, na_position="last")
            df.reset_index(drop=True, inplace=True)
            write_metadata_csv(df, root, "shhs", csv_name)
