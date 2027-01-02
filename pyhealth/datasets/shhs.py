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

``dev`` mode is handled by ``BaseDataset``: it caps the patient set at
**1000 patients** when building the event table that ``set_task()`` / sample
generation reads (``BaseDataset.global_event_df``). ``load_data()`` still
returns the full per-visit metadata, and the metadata CSV always contains the
full patient set, so a dev run followed by a full run both see every patient.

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

from .base_dataset import BaseDataset, _csv_tsv_gz_path
from .configs import load_yaml_config
from .metadata_csv import (
    metadata_cache_dir,
    metadata_csv_exists_gz_aware,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

# Profusion annotation sub-folder per visit. SHHS1 annotations live under
# ``annotations-events-profusion/shhs1/``; SHHS2 under ``.../label/``.
# This is the layout the 1.x ``SHHSDataset`` used. The NSRR download does
# not guarantee that sub-folder (other tooling, e.g. NSRRSleepDataset and
# torch_ecg, discovers ``*-profusion.xml`` recursively), so
# ``_label_candidates`` also tries the other visit's sub-folder as a
# fallback instead of silently skipping every recording of that visit.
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


def _label_candidates(visit: str, patient_id: str) -> list[str]:
    """Return candidate Profusion annotation paths, most likely first.

    The primary candidate is the 1.x layout (``_label_rel_path``); the
    fallback is the other visit's sub-folder, so a download that places
    SHHS2 annotations under ``shhs2/`` (or SHHS1 under ``label/``) is
    still indexed instead of every recording being skipped with a warning.
    """
    primary = _LABEL_SUBDIR[visit]
    other = "label" if primary == "shhs1" else "shhs1"
    return [
        f"annotations-events-profusion/{primary}/{visit}-{patient_id}-profusion.xml",
        f"annotations-events-profusion/{other}/{visit}-{patient_id}-profusion.xml",
    ]


def _default_names() -> dict:
    """Map each visit to its default metadata CSV file name."""
    return {v: _csv_name(v) for v in _VISITS}


def _unify_metadata_root(root: str, names: dict | None = None) -> str:
    """Return one directory that holds the metadata tables for the visits.

    ``BaseDataset`` reads every table from a single ``root`` directory, but
    ``prepare_metadata`` writes each visit's CSV independently to whichever of
    the raw root or the home cache is writable. A location that already holds a
    table for **every** visit is complete and is returned as-is, so a complete
    raw root is never clobbered by a stale cache copy. Only when a location is
    **incomplete** (some visits present, others missing) are the missing
    visits staged from the other location into it -- the raw root when it is
    writable, otherwise the cache -- so every table resolves from one directory
    and ``load_data()`` finds them.

    The file names come from ``names`` (the configured table paths), so a
    custom name supplied via ``config_path`` is honored here too.

    Args:
        root: The raw dataset root.
        names: Mapping of visit -> table file name. Defaults to the standard
            ``shhs-<visit>-pyhealth.csv`` names.

    Returns:
        The directory to pass to ``BaseDataset`` (the raw root or the cache).
    """
    if names is None:
        names = _default_names()
    visits = list(names.keys())
    raw = Path(root)
    cache = metadata_cache_dir(root, "shhs")
    # Presence is checked the way the base loader reads the table
    # (``.csv`` <-> ``.csv.gz``), so a gz-only table is seen here too.
    raw_has = [v for v in visits if _visit_table_present(raw, names[v])]
    cache_has = [v for v in visits if _visit_table_present(cache, names[v])]

    # A location that already holds a table for every visit is complete, so it
    # wins untouched: nothing to stage and the original raw bytes are preserved
    # (a stale cache copy of a single visit must not replace a complete raw dir).
    if len(raw_has) == len(visits):
        return str(raw)
    if len(cache_has) == len(visits):
        logger.info("Using cached metadata from %s", cache)
        return str(cache)

    # Incomplete on one or both sides: stage the missing visits into a single
    # directory. Prefer the raw root when it is writable, otherwise the cache.
    if raw_has and os.access(str(raw), os.W_OK):
        for visit in visits:
            if visit in raw_has:
                continue
            src = _existing_table_path(cache, names[visit])
            if src is not None:
                shutil.copy2(src, raw / src.name)
        logger.info("Staged SHHS metadata into raw root %s", raw)
        return str(raw)

    if cache_has:
        cache.mkdir(parents=True, exist_ok=True)
        for visit in visits:
            if visit in cache_has:
                continue
            src = _existing_table_path(raw, names[visit])
            if src is not None:
                shutil.copy2(src, cache / src.name)
        logger.info("Staged SHHS metadata into cache %s", cache)
        return str(cache)

    if raw_has:
        return str(raw)
    return str(cache)


def _existing_table_path(location: Path, file_path: str) -> Path | None:
    """Return the table file that actually exists under ``location``.

    Tries the plain name first, then the ``.csv.gz`` twin (and vice versa),
    matching how ``BaseDataset.load_table`` resolves the table.
    """
    plain = location / file_path
    if plain.exists():
        return plain
    if file_path.endswith(".csv.gz"):
        twin = location / file_path[:-3]
    elif file_path.endswith(".csv"):
        twin = location / (file_path + ".gz")
    else:
        return None
    return twin if twin.exists() else None


def _visit_table_present(root: Path, file_path: str) -> bool:
    """Return True when a visit's metadata table is present under ``root``.

    Mirrors the base loader's ``.csv`` <-> ``.csv.gz`` fallback (see
    ``BaseDataset`` / ``_csv_tsv_gz_path``) so a table stored as ``.csv.gz``
    is discovered exactly as ``BaseDataset.load_table`` reads it, and a custom
    table name supplied via ``config_path`` is honored.

    Args:
        root: Directory to search (the raw root or the home cache).
        file_path: The configured table file name (relative to ``root``).

    Returns:
        True when the table (or its gzip twin) exists.
    """
    try:
        _csv_tsv_gz_path(str(root / file_path))
        return True
    except (FileNotFoundError, ValueError):
        return False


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
            (``dev``, ``cache_dir``, ``num_workers``). ``dev=True`` caps the
            event table used by ``set_task()`` at 1000 patients; see the class
            docstring.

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

        # Resolve the configured table names first so metadata building,
        # cache-fallback staging, and visit discovery all agree on the same
        # file names (including a custom name supplied via ``config_path``).
        config = load_yaml_config(config_path)
        names = {v: config.tables[v].file_path for v in _VISITS if v in config.tables}

        self.root = root
        if refresh_cache:
            self._clear_metadata(names)
        self.prepare_metadata(names)

        # Both visits must resolve from a single directory for BaseDataset;
        # stage them together if they were split between the raw root and the
        # home cache.
        root = _unify_metadata_root(root, names)

        # Declare only the visits that actually have a metadata table, so a
        # root with a single visit (e.g. only SHHS1) loads instead of failing
        # on a missing table. This matches the 1.x class, which accepted a root
        # with one visit. Discovery uses the *configured* table paths and the
        # base loader's gzip fallback (``.csv`` <-> ``.csv.gz``), so a table
        # stored as ``.csv.gz`` or named via ``config_path`` is found exactly
        # as ``BaseDataset.load_table`` reads it.
        tables = [
            v for v in _VISITS
            if v in names and _visit_table_present(Path(root), names[v])
        ]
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

    def _clear_metadata(self, names: dict | None = None) -> None:
        """Delete any existing per-visit metadata CSVs (raw root and cache).

        Used by ``refresh_cache=True`` so the next ``prepare_metadata`` call
        re-indexes the raw files.

        Returns:
            None.
        """
        if names is None:
            names = _default_names()
        root = Path(self.root)
        cache = metadata_cache_dir(self.root, "shhs")
        for visit in _VISITS:
            csv_name = names.get(visit, _csv_name(visit))
            variants = [csv_name]
            if csv_name.endswith(".csv.gz"):
                variants.append(csv_name[:-3])
            elif csv_name.endswith(".csv"):
                variants.append(csv_name + ".gz")
            for location in (root, cache):
                for variant in variants:
                    csv_path = location / variant
                    if csv_path.exists():
                        csv_path.unlink()
                        logger.info("Removed metadata for refresh: %s", csv_path)

    def prepare_metadata(self, names: dict | None = None) -> None:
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
        if names is None:
            names = _default_names()
        root = Path(self.root)
        for visit in _VISITS:
            csv_name = names.get(visit, _csv_name(visit))
            # Gzip-aware: a table stored only as ``.csv.gz`` already exists,
            # so do not rebuild it and shadow it with a plain ``.csv``.
            if metadata_csv_exists_gz_aware(root, "shhs", csv_name):
                continue

            edf_dir = root / "edfs" / visit
            if not edf_dir.is_dir():
                logger.warning("EDF directory not found: %s", edf_dir)
                continue

            rows: list[dict] = []
            for edf_path in sorted(edf_dir.glob("*.edf")):
                patient_id = _parse_patient_id(edf_path.name)
                label_path = next(
                    (
                        root / candidate
                        for candidate in _label_candidates(visit, patient_id)
                        if (root / candidate).is_file()
                    ),
                    None,
                )
                if label_path is None:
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
