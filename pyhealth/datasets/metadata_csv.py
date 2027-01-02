"""Shared helpers for datasets that index raw files in a metadata CSV.

Author: Jathurshan Pradeepkumar (jp65@illinois.edu), UIUC
Description: ``CHBMITDataset`` and ``EESM23Dataset`` both write a
    ``<name>-pyhealth.csv`` next to the raw files, or under
    ``~/.cache/pyhealth/<name>/<hash of root>`` when that directory is not
    writable. These helpers hold that logic in one place.
"""

import contextlib
import hashlib
import logging
import os
import shutil
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# how many times the atomic writers try os.replace before giving up
_REPLACE_ATTEMPTS = 10


def metadata_cache_dir(root: str | Path, dataset_key: str) -> Path:
    """Return the home-cache directory used when ``root`` is not writable.

    The directory is keyed by a hash of the resolved root, so two dataset
    roots never share cached metadata or each other's ``signal_file`` paths.

    Args:
        root: Dataset root directory.
        dataset_key: Short dataset name, for example ``"chbmit"``.

    Returns:
        ``~/.cache/pyhealth/<dataset_key>/<hash of root>``.

    Examples:
        >>> from pyhealth.datasets.metadata_csv import metadata_cache_dir
        >>> metadata_cache_dir("/data/eesm23", "eesm23").parent.name
        'eesm23'
    """
    resolved = str(Path(root).expanduser().resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".cache" / "pyhealth" / dataset_key / digest


def metadata_csv_exists(root: str | Path, dataset_key: str, csv_name: str) -> bool:
    """Check whether the metadata CSV is already in ``root`` or in the cache.

    Args:
        root: Dataset root directory.
        dataset_key: Short dataset name, used for the cache directory.
        csv_name: CSV file name, for example ``"chbmit-pyhealth.csv"``.

    Returns:
        True when either location holds the CSV.

    Examples:
        >>> from pyhealth.datasets.metadata_csv import metadata_csv_exists
        >>> metadata_csv_exists("/nonexistent/root", "demo", "demo.csv")
        False
    """
    root = Path(root)
    return (root / csv_name).exists() or (
        metadata_cache_dir(root, dataset_key) / csv_name
    ).exists()


def metadata_csv_exists_gz_aware(
    root: str | Path, dataset_key: str, csv_name: str
) -> bool:
    """Check whether the metadata CSV is already in ``root`` or in the cache.

    Like :func:`metadata_csv_exists`, but also matches the ``.csv.gz`` twin
    (and vice versa), mirroring the base loader's ``.csv`` <-> ``.csv.gz``
    fallback (see ``BaseDataset`` / ``_csv_tsv_gz_path``). A table stored
    only as ``.csv.gz`` therefore counts as existing, so callers do not
    rebuild and shadow it with a plain ``.csv``.

    Args:
        root: Dataset root directory.
        dataset_key: Short dataset name, used for the cache directory.
        csv_name: CSV file name, for example ``"shhs-shhs1-pyhealth.csv"``.

    Returns:
        True when either location holds the CSV or its gzip twin.

    Examples:
        >>> from pyhealth.datasets.metadata_csv import metadata_csv_exists_gz_aware
        >>> metadata_csv_exists_gz_aware("/nonexistent/root", "demo", "demo.csv")
        False
    """
    root = Path(root)
    candidates = [csv_name]
    if csv_name.endswith(".csv.gz"):
        candidates.append(csv_name[:-3])
    elif csv_name.endswith(".csv"):
        candidates.append(csv_name + ".gz")
    locations = (root, metadata_cache_dir(root, dataset_key))
    return any(
        (location / name).exists() for location in locations for name in candidates
    )


def resolve_metadata_root(root: str | Path, dataset_key: str, csv_name: str) -> str:
    """Pick the directory ``BaseDataset`` should read the CSV from.

    The raw root wins. The home cache is used only when the CSV exists
    there and not in the raw root.

    Args:
        root: Dataset root directory.
        dataset_key: Short dataset name, used for the cache directory.
        csv_name: CSV file name.

    Returns:
        ``str(root)`` or the cache directory path.

    Examples:
        >>> from pyhealth.datasets.metadata_csv import resolve_metadata_root
        >>> resolve_metadata_root("/nonexistent/root", "demo", "demo.csv")
        '/nonexistent/root'
    """
    root_path = Path(root)
    cache_dir = metadata_cache_dir(root_path, dataset_key)
    if not (root_path / csv_name).exists() and (cache_dir / csv_name).exists():
        logger.info("Using cached metadata from %s", cache_dir)
        return str(cache_dir)
    return str(root)


def _move_into_place(
    tmp_path: Path, path: Path, already_there: Callable[[], bool] = lambda: False
) -> None:
    """Move ``tmp_path`` over ``path``, retrying while the move is refused.

    Args:
        tmp_path: Finished file in the same directory as ``path``.
        path: File to create or replace.
        already_there: Asked after a refused move; True ends the retries.

    Raises:
        PermissionError: If ``path`` still cannot be replaced.
    """
    with contextlib.suppress(FileNotFoundError):
        shutil.copymode(path, tmp_path)  # keep a shared file's permissions
    for attempt in range(1, _REPLACE_ATTEMPTS + 1):
        try:
            os.replace(tmp_path, path)
            return
        except PermissionError:
            if already_there():
                return
            if attempt == _REPLACE_ATTEMPTS:
                raise
            time.sleep(0.1 * attempt)


def _replace_csv(df: pd.DataFrame, path: Path) -> None:
    """Rewrite ``path`` with ``df`` without exposing a half-written file.

    Unlike ``write_csv_if_changed`` this replaces the file even when the rows
    are the same, so its modification time, part of the dataset cache key,
    moves on with every write.
    """
    # the file name goes last: pandas picks the compression from the suffix
    tmp_path = path.with_name(f".{uuid.uuid4().hex}.tmp.{path.name}")
    try:
        df.to_csv(tmp_path, index=False)
        _move_into_place(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)


def write_metadata_csv(
    df: pd.DataFrame, root: str | Path, dataset_key: str, csv_name: str
) -> Path:
    """Write the metadata CSV to ``root``, or to the home cache on failure.

    The rows go to a temporary file that is then moved over the CSV, so a
    process reading the same root never sees a half-written table. A symlinked
    CSV is replaced by a regular file and its target is left as it was. A
    writable CSV in a directory that is not writable cannot be replaced either:
    it stays as it was and the rows go to the cache, so read the returned path.

    Args:
        df: Metadata rows.
        root: Dataset root directory.
        dataset_key: Short dataset name, used for the cache directory.
        csv_name: CSV file name.

    Returns:
        Path of the CSV that was written.

    Examples:
        >>> import pandas as pd
        >>> from pyhealth.datasets.metadata_csv import write_metadata_csv
        >>> path = write_metadata_csv(  # doctest: +SKIP
        ...     pd.DataFrame({"patient_id": ["a"]}), "/tmp/root", "demo", "demo.csv"
        ... )
    """
    root = Path(root)
    shared_csv = root / csv_name
    try:
        shared_csv.parent.mkdir(parents=True, exist_ok=True)
        _replace_csv(df, shared_csv)
        logger.info("Wrote metadata to %s", shared_csv)
        return shared_csv
    except (PermissionError, OSError):
        cache_dir = metadata_cache_dir(root, dataset_key)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_csv = cache_dir / csv_name
        _replace_csv(df, cache_csv)
        logger.info("Wrote metadata to cache: %s", cache_csv)
        return cache_csv


def write_csv_if_changed(df: pd.DataFrame, path: str | Path) -> None:
    """Write ``df`` to ``path`` without ever exposing a half-written file.

    Several processes may share one dataset root, and a CSV rewritten in place
    is truncated while another of them reads it. The rows therefore go to a
    temporary file next to ``path``, which ``os.replace`` then moves over it.
    A file that already holds them is not touched, so its modification time,
    which is part of the dataset cache key, stays the same.

    If ``path`` is a symlink and the content differs, the link itself is
    replaced by a regular file and its target is left as it was.

    On Windows, a file cannot be replaced while another process has it open.
    The move is then retried for a few seconds, unless another writer has put
    the same rows there in the meantime.

    Args:
        df: Rows to write, without the index.
        path: CSV file to create or replace.

    Raises:
        PermissionError: If the file still cannot be replaced after the
            retries. The old file is left in place.

    Examples:
        >>> import tempfile
        >>> import pandas as pd
        >>> from pyhealth.datasets.metadata_csv import write_csv_if_changed
        >>> with tempfile.TemporaryDirectory() as root:
        ...     write_csv_if_changed(pd.DataFrame({"a": [1]}), f"{root}/demo.csv")
        ...     len(pd.read_csv(f"{root}/demo.csv"))
        1
    """
    path = Path(path)
    data = df.to_csv(index=False).encode("utf-8")

    def up_to_date() -> bool:
        return path.is_file() and path.read_bytes() == data

    if up_to_date():
        return
    # unique per writer, so that two of them never fill the same temporary file
    tmp_path = path.with_name(f"{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp_path.write_bytes(data)
        # up_to_date: another writer may have got these rows there first
        _move_into_place(tmp_path, path, already_there=up_to_date)
    finally:
        tmp_path.unlink(missing_ok=True)
