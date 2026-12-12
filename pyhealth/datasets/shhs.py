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

The default task is :class:`~pyhealth.tasks.SHHSMultimodalSleepStaging`, which
reads ``event.signal_file`` / ``event.label_file`` directly, so
``dataset.set_task()`` works out of the box.

``refresh_cache=True`` rebuilds the metadata CSVs from the raw files; without
it an existing CSV (in ``root`` or the home cache) is left untouched, so to
re-index after adding recordings pass ``refresh_cache=True`` (or delete the
``shhs-shhs*-pyhealth.csv`` files by hand).
"""

import logging
import os
import shutil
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
_VISITS = ("shhs1", "shhs2")


def _csv_name(visit: str) -> str:
    return f"shhs-{visit}-pyhealth.csv"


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


def _unify_metadata_root(root: str) -> str:
    """Return one directory that holds the metadata CSVs for both visits.

    ``BaseDataset`` reads every table from a single ``root`` directory, but
    ``prepare_metadata`` writes each visit's CSV independently to whichever of
    the raw root or the home cache is writable. A location that already holds a
    CSV for **every** visit is complete and is returned as-is, so a complete
    raw root is never clobbered by a stale cache copy. Only when a location is
    **incomplete** (some visits present, others missing) are the missing
    visits staged from the other location into it -- the raw root when it is
    writable, otherwise the cache -- so every table resolves from one directory
    and ``load_data()`` finds them.

    Args:
        root: The raw dataset root.

    Returns:
        The directory to pass to ``BaseDataset`` (the raw root or the cache).
    """
    raw = Path(root)
    cache = metadata_cache_dir(root, "shhs")
    raw_has = [v for v in _VISITS if (raw / _csv_name(v)).exists()]
    cache_has = [v for v in _VISITS if (cache / _csv_name(v)).exists()]

    # A location that already holds a CSV for every visit is complete, so it
    # wins untouched: nothing to stage and the original raw bytes are preserved
    # (a stale cache copy of a single visit must not replace a complete raw dir).
    if len(raw_has) == len(_VISITS):
        return str(raw)
    if len(cache_has) == len(_VISITS):
        logger.info("Using cached metadata from %s", cache)
        return str(cache)

    # Incomplete on one or both sides: stage the missing visits into a single
    # directory. Prefer the raw root when it is writable, otherwise the cache.
    if raw_has and os.access(str(raw), os.W_OK):
        for visit in _VISITS:
            src = cache / _csv_name(visit)
            if visit not in raw_has and src.exists():
                shutil.copy2(src, raw / _csv_name(visit))
        logger.info("Staged SHHS metadata into raw root %s", raw)
        return str(raw)

    if cache_has:
        cache.mkdir(parents=True, exist_ok=True)
        for visit in _VISITS:
            src = raw / _csv_name(visit)
            if visit not in cache_has and src.exists():
                shutil.copy2(src, cache / _csv_name(visit))
        logger.info("Staged SHHS metadata into cache %s", cache)
        return str(cache)

    if raw_has:
        return str(raw)
    return str(cache)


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
        refresh_cache: When True, rebuild the per-visit metadata CSVs from the
            raw files, discarding any existing CSV (in ``root`` or the home
            cache). Defaults to False, in which case an existing CSV is reused.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`
            (``dev``, ``cache_dir``, ``num_workers``).

    Examples:
        >>> from pyhealth.datasets import SHHSDataset
        >>> dataset = SHHSDataset(
        ...     root="/srv/local/data/SHHS/polysomnography",
        ... )
        >>> dataset.stats()
        >>> # Sleep staging works out of the box (default task):
        >>> samples = dataset.set_task()
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        refresh_cache: bool = False,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "shhs.yaml")

        self.root = root
        if refresh_cache:
            self._clear_metadata()
        self.prepare_metadata()

        # Both visits must resolve from a single directory for BaseDataset;
        # stage them together if they were split between the raw root and the
        # home cache.
        root = _unify_metadata_root(root)

        # Declare only the visits that actually have a metadata CSV, so a root
        # with a single visit (e.g. only SHHS1) loads instead of failing on a
        # missing table. This matches the 1.x class, which accepted a root with
        # one visit.
        tables = [v for v in _VISITS if (Path(root) / _csv_name(v)).exists()]
        if not tables:
            raise ValueError(
                f"SHHSDataset: no SHHS metadata found under {root!r} -- expected "
                f"an EDF directory with Profusion annotations for shhs1 and/or "
                f"shhs2. Pass refresh_cache=True to rebuild the index."
            )

        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name or "shhs",
            config_path=config_path,
            **kwargs,
        )

    def _clear_metadata(self) -> None:
        """Delete any existing per-visit metadata CSVs (raw root and cache).

        Used by ``refresh_cache=True`` so the next ``prepare_metadata`` call
        re-indexes the raw files.

        Returns:
            None.
        """
        root = Path(self.root)
        cache = metadata_cache_dir(self.root, "shhs")
        for visit in _VISITS:
            for location in (root, cache):
                csv_path = location / _csv_name(visit)
                if csv_path.exists():
                    csv_path.unlink()
                    logger.info("Removed metadata for refresh: %s", csv_path)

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
        untouched (use ``refresh_cache=True`` to rebuild).

        Returns:
            None. Each CSV path is either ``<root>/shhs-<visit>-pyhealth.csv``
            or ``~/.cache/pyhealth/shhs/<hash of root>/shhs-<visit>-pyhealth.csv``.
        """
        root = Path(self.root)
        for visit in _VISITS:
            csv_name = _csv_name(visit)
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

    @property
    def default_task(self):
        """Return the default sleep-staging task.

        Returns:
            A :class:`~pyhealth.tasks.SHHSMultimodalSleepStaging` that reads
            ``event.signal_file`` / ``event.label_file`` directly, so
            ``dataset.set_task()`` works without an explicit task.
        """
        from pyhealth.tasks import SHHSMultimodalSleepStaging

        return SHHSMultimodalSleepStaging()
