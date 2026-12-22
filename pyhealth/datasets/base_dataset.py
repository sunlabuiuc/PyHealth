import logging
import os
import pickle
import posixpath
from abc import ABC
from pathlib import Path
from typing import Dict, Iterator, Iterable, List, Optional, Any, Callable
from urllib.parse import urlparse, urlunparse
import json
import glob
import hashlib
import uuid
import platformdirs
import multiprocessing
import multiprocessing.queues
from queue import Empty
import shutil
import time

from filelock import FileLock
import litdata
from litdata.streaming.item_loader import ParquetLoader
from litdata.processing.data_processor import in_notebook
from litdata.streaming.writer import BinaryWriter
import polars as pl
import requests
from tqdm import tqdm
import narwhals as nw
import itertools
import numpy as np
import more_itertools

from ..data import Patient
from ..tasks import BaseTask
from ..processors.base_processor import FeatureProcessor
from .configs import load_yaml_config
from .sample_dataset import (
    STORAGE_FORMAT,
    SampleBuilder,
    SampleDataset,
    _litdata_add,
    _litdata_merge,
)
from .splitter import Split
from ..utils import download_file, preserve_rng_state, set_env

logger = logging.getLogger(__name__)

# Set to 1/true/yes to make datasets refuse to fall back to the default cache.
REQUIRE_CACHE_DIR_ENV = "PYHEALTH_REQUIRE_CACHE_DIR"
_warned_default_cache_dirs: set[str] = set()


def _default_cache_dir(cache_id: str) -> Path:
    """Returns the default cache directory for a dataset, after warning about it.

    Datasets write processed copies of their source data (the event table and
    task samples) to their cache. Without an explicit ``cache_dir`` that is the
    user cache folder, which for identified clinical data is usually outside the
    project's controlled storage. So this logs a warning naming the path (once
    per path), and raises if ``PYHEALTH_REQUIRE_CACHE_DIR`` is set.

    Args:
        cache_id: The dataset's cache identifier (a UUID string).

    Returns:
        Path: ``<user cache dir>/pyhealth/<cache_id>``.

    Raises:
        ValueError: If ``PYHEALTH_REQUIRE_CACHE_DIR`` is set to 1, true or yes.
    """
    if os.environ.get(REQUIRE_CACHE_DIR_ENV, "").strip().lower() in {"1", "true", "yes"}:
        raise ValueError(
            f"No cache_dir was given and {REQUIRE_CACHE_DIR_ENV} is set. Pass "
            "cache_dir=... pointing to storage approved for this data; PyHealth "
            "writes processed copies of the source data there."
        )
    path = Path(platformdirs.user_cache_dir(appname="pyhealth")) / cache_id
    if str(path) not in _warned_default_cache_dirs:
        _warned_default_cache_dirs.add(str(path))
        logger.warning(
            "No cache_dir given: PyHealth will write processed copies of this "
            "dataset (event table, task samples) to %s. For identified or "
            "sensitive data, pass cache_dir=... inside your project's controlled "
            "storage, or set %s=1 to make a missing cache_dir an error.",
            path,
            REQUIRE_CACHE_DIR_ENV,
        )
    return path
# Remove LitData version check to avoid unnecessary warnings
os.environ["LITDATA_DISABLE_VERSION_CHECK"] = "1"


def is_url(path: str) -> bool:
    """URL detection."""
    result = urlparse(path)
    # Both scheme and netloc must be present for a valid URL
    return all([result.scheme, result.netloc])


def clean_path(path: str) -> str:
    """Clean a path string.

    URL paths are normalised as POSIX paths on every OS; local paths are
    expanded and resolved.

    Examples:
        >>> from pyhealth.datasets.base_dataset import clean_path
        >>> clean_path("https://example.org/a/b/../c.csv")
        'https://example.org/a/c.csv'
    """
    if is_url(path):
        parsed = urlparse(path)
        # A URL path is POSIX whatever the host OS: os.path.normpath would
        # rewrite the separators as backslashes on Windows.
        cleaned_path = posixpath.normpath(parsed.path)
        # Rebuild the full URL
        return urlunparse(parsed._replace(path=cleaned_path))
    else:
        # It's a local path — resolve and normalize
        return str(Path(path).expanduser().resolve())


def path_exists(path: str) -> bool:
    """
    Check if a path exists.
    If the path is a URL, it will send a HEAD request.
    If the path is a local file, it will use the Path.exists().
    """
    if is_url(path):
        try:
            response = requests.head(path, timeout=5)
            return response.status_code == 200
        except requests.RequestException:
            return False
    else:
        return Path(path).exists()


# Column holding each event's row number in its source table (see load_table),
# stored as int32 to keep the cache small.
SOURCE_ROW = "_source_row"
# Layout of the cached event table; part of the dataset cache key, so caches
# written with an older layout are rebuilt. 2: adds SOURCE_ROW.
EVENT_FORMAT = 2
_EVENT_CACHE_SHARD_BYTES = 64 * 1024 * 1024

_JOIN_HOW_MAP = {
    "left": "left",
    "right": "right",
    "inner": "inner",
    "outer": "full",
    "full": "full",
}


def _with_row_number(df: pl.LazyFrame, column: str) -> pl.LazyFrame:
    """Adds ``column``: 0, 1, 2, ... in the frame's current row order."""
    if column in df.collect_schema().names():
        df = df.drop(column)
    return df.with_row_index(name=column)


def _with_source_row(df: pl.LazyFrame) -> pl.LazyFrame:
    """Adds ``SOURCE_ROW``: each row's position in the frame's current order."""
    return _with_row_number(df, SOURCE_ROW)


def _source_row_as_int32(df: pl.LazyFrame) -> pl.LazyFrame:
    """Stores ``SOURCE_ROW`` as int32.

    Rows that a right or outer join adds without a match have no source row
    and get -1.

    Raises:
        pl.exceptions.InvalidOperationError: When the frame is collected
            (for example when the cache is written), if a table has more than
            2**31 - 1 rows, rather than letting the numbers wrap around.
    """
    dtype = df.collect_schema()[SOURCE_ROW]
    expr = pl.col(SOURCE_ROW)
    if dtype.is_float():
        expr = expr.fill_nan(None)
    return df.with_columns(
        expr.fill_null(-1).cast(pl.Int32, strict=True).alias(SOURCE_ROW)
    )


def _source_fingerprint(path: str) -> list:
    """Identifies the current version of a table source for the cache key.

    Returns ``[file, size, mtime_ns]`` for every local file behind ``path``:
    the file itself and its ``.csv``/``.csv.gz`` (or ``.tsv``) twin, the files
    matching a glob, or every file under a directory. A rewrite of any of them
    therefore changes the dataset's cache key, like ``make``. Contents are not
    hashed, so large sources stay cheap to check. URLs are identified by the
    URL alone.

    Args:
        path (str): The table source path, as resolved from the config.

    Returns:
        list: ``[[file, size, mtime_ns], ...]``, or ``[path]`` for a URL.
    """
    if is_url(path):
        return [path]
    candidates = [path, path[:-3] if path.endswith(".gz") else f"{path}.gz"]
    files: list[str] = []
    for candidate in candidates:
        source = Path(candidate)
        if glob.has_magic(candidate):
            files += sorted(glob.glob(candidate, recursive=True))
        elif source.is_dir():
            files += sorted(str(f) for f in source.rglob("*") if f.is_file())
        elif source.is_file():
            files.append(candidate)
    fingerprint = []
    for file in files:
        stat = os.stat(file)
        fingerprint.append([file, stat.st_size, stat.st_mtime_ns])
    return fingerprint


def _csv_tsv_gz_path(path: str) -> str:
    """
    Get the path to the file, trying the original path first, then the alternative path
    by switching between .csv.gz, .csv, .tsv.gz, and .tsv extensions.

    Args:
        path (str): Original file path.

    Returns:
        str: The file path that exists.

    Raises:
        FileNotFoundError: If neither the original nor the alternative path exists.
        ValueError: If the path does not have an expected extension.
    """
    if path_exists(path):
        return path

    if path.endswith(".csv.gz"):
        alt_path = path[:-3]  # Remove .gz -> try .csv
    elif path.endswith(".csv"):
        alt_path = f"{path}.gz"  # Add .gz -> try .csv.gz
    elif path.endswith(".tsv.gz"):
        alt_path = path[:-3]  # Remove .gz -> try .tsv
    elif path.endswith(".tsv"):
        alt_path = f"{path}.gz"  # Add .gz -> try .tsv.gz
    else:
        raise ValueError(f"Path does not have expected extension: {path}")

    if path_exists(alt_path):
        return alt_path

    raise FileNotFoundError(f"Neither path exists: {path} or {alt_path}")


class _ProgressContext:
    def __init__(
        self, queue: multiprocessing.queues.Queue | None, total: int, **kwargs
    ):
        """
        :param queue: An existing queue (e.g., from multiprocessing). If provided,
                      this class acts as a passthrough.
        :param total: Total items for the progress bar (only used if queue is None).
        :param kwargs: Extra arguments for tqdm (e.g., desc="Processing").
        """
        self.queue = queue
        self.total = total
        self.kwargs = kwargs
        self.progress = None

    def put(self, n):
        if self.progress:
            self.progress.update(n)

    def __enter__(self):
        if self.queue:
            return self.queue

        self.progress = tqdm(total=self.total, **self.kwargs)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.progress:
            self.progress.close()


_task_transform_progress: multiprocessing.queues.Queue | None = None


def _task_transform_init(queue: multiprocessing.queues.Queue) -> None:
    """
    Initializer for worker processes to set up a global queue.

    Args:
        queue (multiprocessing.queues.Queue): The queue for progress tracking.
    """
    global _task_transform_progress
    _task_transform_progress = queue


def _task_transform_fn(
    args: tuple[int, BaseTask, Iterable[str], pl.LazyFrame, Path],
) -> None:
    """
    Worker function to apply task transformation on a chunk of patients.

    Args:
        args (tuple): A tuple containing:
            worker_id (int): The ID of the worker.
            task (BaseTask | bytes): The task to apply, or the task pickled.
            patient_ids (Iterable[str]): The patient IDs to process.
            global_event_df (pl.LazyFrame): The global event dataframe.
            output_dir (Path): The output directory to save results.
    """
    BATCH_SIZE = 128  # Use a batch size 128 can reduce runtime by 30%.
    worker_id, task, patient_ids, global_event_df, output_dir = args
    if isinstance(task, bytes):
        try:
            task = pickle.loads(task)
        except Exception as e:
            raise RuntimeError(
                f"A set_task worker process could not load the task ({e}). Worker "
                "processes import your script without running its "
                "`if __name__ == '__main__':` block, so define the task class at "
                "module level in an importable file, or use num_workers=1."
            ) from e
    total_patients = len(list(patient_ids))
    logger.info(
        f"Worker {worker_id} started processing {total_patients} patients. (Polars threads: {pl.thread_pool_size()})"
    )

    with (
        set_env(DATA_OPTIMIZER_GLOBAL_RANK=str(worker_id)),
        _ProgressContext(_task_transform_progress, total=total_patients) as progress,
    ):
        writer = BinaryWriter(cache_dir=str(output_dir), chunk_bytes="64MB")

        write_index = 0
        batches = itertools.batched(patient_ids, BATCH_SIZE)
        for batch in batches:
            complete = 0
            patients = (
                global_event_df.filter(pl.col("patient_id").is_in(batch))
                .collect(engine="streaming")
                .partition_by("patient_id", as_dict=True)
            )
            for patient_id, patient_df in patients.items():
                patient_id = patient_id[0]  # Extract string from single-element list
                patient = Patient(patient_id=patient_id, data_source=patient_df)
                for sample in task(patient):
                    writer.add_item(write_index, {"sample": pickle.dumps(sample)})
                    write_index += 1
                complete += 1
            progress.put(complete)
        writer.done()

    logger.info(f"Worker {worker_id} finished processing patients.")


_proc_transform_progress: multiprocessing.queues.Queue | None = None


def _proc_transform_init(queue: multiprocessing.queues.Queue) -> None:
    """
    Initializer for worker processes to set up a global queue.

    Args:
        queue (multiprocessing.queues.Queue): The queue for progress tracking.
    """
    global _proc_transform_progress
    _proc_transform_progress = queue


def _proc_transform_fn(args: tuple[int, Path, int, int, Path]) -> None:
    """
    Worker function to apply processors on a chunk of samples.

    Args:
        args (tuple): A tuple containing:
            worker_id (int): The ID of the worker.
            task_df (Path): The path to the task dataframe.
            start_idx (int): The start index of samples to process.
            end_idx (int): The end index of samples to process.
            output_dir (Path): The output directory to save results.
    """
    BATCH_SIZE = 128
    worker_id, task_df, start_idx, end_idx, output_dir = args
    total_samples = end_idx - start_idx
    logger.info(
        f"Worker {worker_id} started processing {total_samples} samples. ({start_idx} to {end_idx})"
    )

    with (
        set_env(DATA_OPTIMIZER_GLOBAL_RANK=str(worker_id)),
        _ProgressContext(_proc_transform_progress, total=total_samples) as progress,
    ):
        writer = BinaryWriter(cache_dir=str(output_dir), chunk_bytes="64MB")

        dataset = litdata.StreamingDataset(str(task_df))
        builder = SampleBuilder.load(f"{output_dir}/schema.pkl")

        complete = 0
        write_index = 0
        for i in range(start_idx, end_idx):
            transformed: dict[str, Any] = builder.transform_for_storage(dataset[i])
            _litdata_add(writer, write_index, transformed)
            write_index += 1
            complete += 1

            if complete >= BATCH_SIZE:
                progress.put(complete)
                complete = 0

        if complete > 0:
            progress.put(complete)
        writer.done()

    logger.info(f"Worker {worker_id} finished processing samples.")


class BaseDataset(ABC):
    """Abstract base class for all PyHealth datasets.

    Attributes:
        root (Path): The root directory where dataset files are stored.
        tables (List[str]): List of table names to load.
        dataset_name (str): Name of the dataset.
        config (dict): Configuration loaded from a YAML file.
        global_event_df (pl.LazyFrame): The global event data frame.
        dev (bool): Whether to enable dev mode (limit to 1000 patients).
        event_cache_lock_timeout (float): Seconds a process waits for another
            process building the same event table before raising
            ``filelock.Timeout`` (default 7200). Set it on the class or the
            instance for longer builds; a negative value waits forever.

    Examples:
        >>> from pyhealth.datasets import BaseDataset
        >>> dataset = BaseDataset(
        ...     root="/path/to/source",
        ...     tables=["patients", "diagnoses"],
        ...     config_path="/path/to/config.yaml",
        ... )
        >>> dataset.stats()
    """

    event_cache_lock_timeout: float = 7200

    def __init__(
        self,
        root: str,
        tables: List[str],
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        cache_dir: str | Path | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ):
        """Initializes the BaseDataset.

        Args:
            root (str): The root directory where dataset files are stored.
            tables (List[str]): List of table names to load.
            dataset_name (Optional[str]): Name of the dataset. Defaults to class name.
            config_path (Optional[str]): Path to the configuration YAML file.
            cache_dir (Optional[str | Path]): Directory for caching processed data.
                Behavior depends on the type passed:

                - **None** (default): Auto-generates a cache path under the default
                  pyhealth cache directory.
                - **str** or **Path**: Used as the root cache directory path. A UUID
                  is appended to the provided path to capture dataset configuration.
            num_workers (int): Number of worker processes for task transformation
                (:meth:`set_task`). Event-table building uses Polars's thread pool
                instead; set ``POLARS_MAX_THREADS`` before importing ``pyhealth``
                or ``polars`` to cap build threads and memory usage on large
                datasets.
            dev (bool): Whether to run in dev mode (limits to 1000 patients).
        """
        if len(set(tables)) != len(tables):
            logger.warning("Duplicate table names in tables list. Removing duplicates.")
            tables = list(set(tables))
        self.root = root
        self.tables = tables
        self.dataset_name = dataset_name or self.__class__.__name__
        self.num_workers = num_workers
        self.dev = dev
        self.config = load_yaml_config(config_path) if config_path else None

        logger.info(
            f"Initializing {self.dataset_name} dataset from {self.root} (dev mode: {self.dev})"
        )

        # Cached attributes
        self.cache_dir = self._init_cache_dir(cache_dir)
        self._tmp_dirs: list[Path] = []  # created by create_tmpdir()
        self._global_event_df = None
        self._unique_patient_ids = None

    def _init_cache_dir(self, cache_dir: str | Path | None) -> Path:
        """Returns the cache directory path.

        The cache key covers the dataset's root, tables, name and dev flag and,
        for config-based datasets, a hash of the YAML config plus the size and
        modification time of every source file the requested tables read. Editing
        the config or rewriting a source file therefore builds a fresh cache.

        The cache directory is determined by the type of ``cache_dir`` passed
        to ``__init__``:

        - **None**: Auto-generated under the default pyhealth cache directory,
          with a warning naming it; an error if ``PYHEALTH_REQUIRE_CACHE_DIR``
          is set.
        - **str** or **Path: Used as the root cache directory path. A UUID
          is appended to the provided path to capture dataset configuration.

        The cache structure within the directory is::

            {dataset_uuid}/                         # Cache files for this dataset configuration
                tmp/                                # Temporary files during processing
                global_event_df.parquet/            # Cached global event dataframe
                global_event_df.lock                # Held while the event table is built
                global_event_df.*.building/         # An event table being built; left
                                                    # behind only by a killed job
                tasks/                              # Cached task-specific data
                    {task_name}_{task_uuid}/        # Cached data for specific task based on task name, schema, and args
                        task_df.ld/                 # Intermediate task dataframe, shared by the task's views
                        samples_{proc_uuid}.ld/     # Final processed samples after applying processors

        Returns:
            Path: The resolved cache directory path.
        """
        key = {
            "root": str(self.root),
            "tables": sorted(self.tables),
            "dataset_name": self.dataset_name,
            "dev": self.dev,
            "event_format": EVENT_FORMAT,
        }
        if self.config is not None:
            # Editing the YAML or rewriting a source file must not reuse a stale
            # cache, so the key also covers the config and the source files.
            config_json = json.dumps(self.config.model_dump(mode="json"), sort_keys=True)
            key["config"] = hashlib.sha256(config_json.encode()).hexdigest()
            key["sources"] = {
                table: [
                    _source_fingerprint(clean_path(f"{self.root}/{file_path}"))
                    for file_path in [cfg.file_path, *(j.file_path for j in cfg.join)]
                ]
                for table in sorted(self.tables)
                if (cfg := self.config.tables.get(table)) is not None
            }
        id_str = json.dumps(key, sort_keys=True)

        id = str(uuid.uuid5(uuid.NAMESPACE_DNS, id_str))

        if cache_dir is None:
            cache_dir = _default_cache_dir(id)
            cache_dir.mkdir(parents=True, exist_ok=True)
        else:
            # Ensure separate cache directories for different table configurations by appending a UUID suffix
            cache_dir = Path(cache_dir) / id
            cache_dir.mkdir(parents=True, exist_ok=True)
            logger.info(f"Using provided cache_dir: {cache_dir}")
        return Path(cache_dir)

    def _task_cache_dir(self, task: BaseTask) -> Path:
        """The directory that caches ``task``'s samples for this dataset.

        The name holds the task name and a hash of the task's attributes and
        schemas, so tasks that differ in any argument get their own cache.
        This key is completely independent of any view, so all views share
        ``task_df.ld``; the view keys the processed samples instead (see
        :meth:`set_task`).
        """
        field_metadata = getattr(task, "field_metadata", {}) or {}
        serialized_metadata = {}
        try:
            items = field_metadata.items()
        except AttributeError:
            items = []
        for key, value in items:
            to_dict = getattr(value, "to_dict", None)
            if callable(to_dict):
                try:
                    serialized_metadata[key] = to_dict()
                except Exception:
                    serialized_metadata[key] = value
            else:
                serialized_metadata[key] = value
        params = {
            **vars(task),
            "input_schema": getattr(task, "input_schema", {}),
            "output_schema": getattr(task, "output_schema", {}),
            "field_metadata": serialized_metadata,
        }
        # Views must not fragment the shared task cache.
        params.pop("view", None)
        params.pop("views", None)
        params.pop("default_view", None)
        input_fields = getattr(task, "input_fields", ())
        if input_fields:
            params["input_fields"] = tuple(input_fields)
        task_params = json.dumps(params, sort_keys=True, default=str)
        return (
            self.cache_dir
            / "tasks"
            / f"{task.task_name}_{uuid.uuid5(uuid.NAMESPACE_DNS, task_params)}"
        )

    def clear_task_cache(self, task: BaseTask | None = None) -> bool:
        """Deletes the cached samples of one task for this dataset.

        The next :meth:`set_task` with the same task rebuilds them. The
        dataset's event table and other tasks' caches are kept. A
        :class:`~pyhealth.datasets.SampleDataset` already returned for this
        task reads from the deleted directory, so close it first.

        Args:
            task: The task whose cache to delete. Defaults to the dataset's
                ``default_task``.

        Returns:
            Whether a cache was found and deleted.

        Raises:
            ValueError: If no task is given and the dataset has no default task.

        Examples:
            >>> dataset.clear_task_cache(MortalityPredictionMIMIC4())  # doctest: +SKIP
            True
        """
        if task is None:
            task = self.default_task
        if task is None:
            raise ValueError("No task given and the dataset has no default task.")
        path = self._task_cache_dir(task)
        if not path.exists():
            return False
        shutil.rmtree(path)
        logger.info(f"Deleted the cache of task {task.task_name}: {path}")
        return True

    def clear_cache(self) -> None:
        """Deletes this dataset's whole cache: the event table and every task.

        The directory is the one for this dataset configuration
        (:attr:`cache_dir`); other configurations of the dataset, and other
        datasets, keep theirs. The next access rebuilds the event table from
        the source files. Close any :class:`~pyhealth.datasets.SampleDataset`
        built from this dataset first, since its files are deleted.

        Examples:
            >>> dataset.clear_cache()  # doctest: +SKIP
        """
        path = self.cache_dir
        if path.exists():
            shutil.rmtree(path)
            logger.info(f"Deleted the cache of {self.dataset_name}: {path}")
        self._global_event_df = None
        self._unique_patient_ids = None
        self._tmp_dirs = []
        path.mkdir(parents=True, exist_ok=True)

    def create_tmpdir(self) -> Path:
        """Creates and returns a new temporary directory within the cache.

        Returns:
            Path: The path to the new temporary directory.
        """
        tmp_dir = self.cache_dir / "tmp" / str(uuid.uuid4())
        tmp_dir.mkdir(parents=True, exist_ok=True)
        self._tmp_dirs.append(tmp_dir)
        return tmp_dir

    def clean_tmpdir(self) -> None:
        """Removes the temporary directories this dataset created.

        Other jobs may share the same cache directory and still be using their
        own directories under ``tmp/``, so those are left alone. ``tmp/`` itself
        is removed once it is empty.
        """
        for tmp_dir in self._tmp_dirs:
            # Called from ``finally`` blocks: a failed cleanup must not hide the
            # error that ended the build.
            shutil.rmtree(tmp_dir, ignore_errors=True)
        self._tmp_dirs.clear()
        try:
            (self.cache_dir / "tmp").rmdir()
        except OSError:
            pass  # missing, or still holds another job's directories

    def _scan_table(self, source_path: str) -> pl.LazyFrame:
        """Routes a table source to the appropriate scanner based on its format.

        Parquet sources (``.parquet``/``.pq`` files, glob patterns targeting
        such files, or directories of Parquet shards) are handled by
        :meth:`_scan_parquet`. Any other source falls back to the existing
        CSV/TSV(.gz) scanner, preserving prior behavior for all datasets.

        Args:
            source_path (str): Path to the table source.

        Returns:
            pl.LazyFrame: The Polars LazyFrame for the table source.
        """
        stripped = source_path.rstrip("/")
        if stripped.endswith((".parquet", ".pq")) or (
            not is_url(source_path) and Path(source_path).is_dir()
        ):
            return self._scan_parquet(source_path)
        return self._scan_csv_tsv_gz(source_path)

    def _scan_parquet(self, source_path: str) -> pl.LazyFrame:
        """Scans a Parquet source and returns a Polars LazyFrame.

        The source may be a single ``.parquet``/``.pq`` file, a glob pattern,
        or a directory that is scanned recursively — which supports sharded
        datasets such as MEDS, laid out as ``data/<split>/<shard>.parquet``.

        Unlike :meth:`_scan_csv_tsv_gz`, no all-string schema coercion is
        applied: Parquet files embed their schema, so source dtypes (native
        timestamps, numeric columns, nullable strings) are preserved and
        handled downstream by :meth:`load_table`.

        Args:
            source_path (str): Path to a Parquet file, directory, or glob.

        Returns:
            pl.LazyFrame: The Polars LazyFrame backed by the Parquet source.

        Raises:
            FileNotFoundError: If the source path does not exist, or if a
                directory source contains no Parquet files.
        """
        path = Path(source_path)
        is_glob = any(ch in source_path for ch in "*?[")
        if not is_glob:
            if not path.exists():
                raise FileNotFoundError(
                    f"Parquet source does not exist: {source_path}"
                )
            if path.is_dir():
                files = sorted(
                    str(f)
                    for f in itertools.chain(
                        path.rglob("*.parquet"), path.rglob("*.pq")
                    )
                )
                if not files:
                    raise FileNotFoundError(
                        f"Directory contains no Parquet files: {source_path}"
                    )
                return pl.scan_parquet(files, hive_partitioning=False)
        return pl.scan_parquet(source_path, hive_partitioning=False)

    def _scan_csv_tsv_gz(self, source_path: str) -> pl.LazyFrame:
        """Scans a CSV/TSV file (possibly gzipped) and returns a Polars LazyFrame.

        Remote URLs are downloaded into a temporary directory before scanning.
        All columns are read as strings with empty strings treated as null.
        Input is decoded with ``encoding="utf8-lossy"`` so invalid UTF-8 bytes
        in clinical text are replaced with U+FFFD rather than failing the scan.

        Args:
            source_path (str): The source CSV/TSV file path.

        Returns:
            pl.LazyFrame: The Polars LazyFrame backed by the CSV/TSV file.

        Raises:
            FileNotFoundError: If neither the original nor the alternative path
                of source_path exists.
            ValueError: If the path does not have an expected extension.
        """
        source_path = _csv_tsv_gz_path(source_path)

        if is_url(source_path):
            local_filename = os.path.basename(source_path)
            local_path = self.create_tmpdir() / local_filename
            if not local_path.exists():
                logger.info(f"Downloading {source_path} to {local_path}")
                download_file(source_path, local_path)
            source_path = str(local_path)

        # Determine delimiter based on file extension
        delimiter = "\t" if source_path.endswith((".tsv", ".tsv.gz")) else ","

        # Always read columns as string to avoid incorrect type inference
        return pl.scan_csv(
            source_path,
            separator=delimiter,
            infer_schema=False,
            null_values=[""],
            empty_string_is_null=True,
            encoding="utf8-lossy",
        )

    def _event_transform(self, output_dir: Path) -> None:
        try:
            df = self.load_data()
            if self.dev:
                logger.info("Dev mode enabled: limiting to 1000 patients")
                patients = (
                    df.select("patient_id")
                    .unique(maintain_order=True)
                    .head(1000)
                    .collect(engine="streaming")
                    .to_series()
                    .to_list()
                )
                df = df.filter(pl.col("patient_id").is_in(patients))

            logger.info(
                f"Caching event dataframe to {output_dir} "
                f"with Polars ({pl.thread_pool_size()} threads)..."
            )
            t0 = time.perf_counter()
            df.sort("patient_id").sink_parquet(
                pl.PartitionBy(
                    output_dir,
                    approximate_bytes_per_file=_EVENT_CACHE_SHARD_BYTES,
                ),
                mkdir=True,
                engine="streaming",
            )
            if not self._event_cache_valid(output_dir):
                output_dir.mkdir(parents=True, exist_ok=True)
                df.head(0).collect().write_parquet(output_dir / "00000000.parquet")
            logger.info(
                f"Finished caching event dataframe to {output_dir} "
                f"in {time.perf_counter() - t0:.1f}s"
            )
        except Exception as e:
            if output_dir.exists():
                logger.error(
                    f"Error during caching, removing incomplete file {output_dir}"
                )
                shutil.rmtree(output_dir)
            raise e
        finally:
            self.clean_tmpdir()

    @staticmethod
    def _event_cache_valid(path: Path) -> bool:
        return path.is_dir() and any(path.glob("*.parquet"))

    def _build_event_cache(self, ret_path: Path) -> None:
        """Builds the event table and publishes it at ``ret_path`` when complete.

        The table is written to a private folder next to ``ret_path`` and moved
        into place with one ``os.replace``, so a folder at ``ret_path`` is always
        a complete table: an interrupted build (Ctrl-C, an error) leaves nothing
        there, and the next run builds again. A job killed outright (SIGKILL,
        out of memory) can leave its ``global_event_df.*.building`` folder
        behind; it is never read and can be deleted.
        """
        if ret_path.exists():
            # e.g. a partial table left by a version without atomic publishing
            logger.warning(
                f"Incomplete parquet cache at {ret_path} (directory exists but "
                "contains no parquet files). Removing and rebuilding."
            )
            shutil.rmtree(ret_path)
        logger.info(f"No cached event dataframe found. Creating: {ret_path}")
        build_path = ret_path.with_name(
            f"global_event_df.{uuid.uuid4().hex}.building"
        )
        try:
            self._event_transform(build_path)
            os.replace(build_path, ret_path)
        finally:
            if build_path.exists():
                shutil.rmtree(build_path, ignore_errors=True)

    @property
    def global_event_df(self) -> pl.LazyFrame:
        """Returns the path to the cached event dataframe.

        Returns:
            Path: The path to the cached event dataframe.
        """
        self._main_guard(type(self).global_event_df.fget.__name__)  # type: ignore

        if self._global_event_df is None:
            ret_path = self.cache_dir / "global_event_df.parquet"
            if self._event_cache_valid(ret_path):
                logger.info(f"Found cached event dataframe: {ret_path}")
            else:
                # One process builds; others wait, then find the published table.
                with FileLock(
                    str(self.cache_dir / "global_event_df.lock"),
                    timeout=self.event_cache_lock_timeout,
                ):
                    if self._event_cache_valid(ret_path):
                        logger.info(
                            f"Found cached event dataframe: {ret_path} "
                            "(built by another process)"
                        )
                    else:
                        self._build_event_cache(ret_path)
            self._global_event_df = ret_path

        return pl.scan_parquet(
            self._global_event_df,
            low_memory=True,
        )

    def load_data(self) -> pl.LazyFrame:
        """Loads data from the specified tables.

        Returns:
            pl.LazyFrame: A concatenated lazy frame of all tables.
        """
        frames = [self.load_table(table.lower()) for table in self.tables]
        if len(frames) == 1:
            return frames[0]
        return pl.concat(frames, how="diagonal_relaxed")

    def load_table(self, table_name: str) -> pl.LazyFrame:
        """Loads a table and processes joins if specified.

        Args:
            table_name (str): The name of the table to load.

        Returns:
            pl.LazyFrame: The processed Polars LazyFrame for the table.

        Raises:
            ValueError: If the table is not found in the config.
            FileNotFoundError: If the source file (CSV/TSV or Parquet) for the
                table or join is not found.
        """
        assert self.config is not None, "Config must be provided to load tables"

        if table_name not in self.config.tables:
            raise ValueError(f"Table {table_name} not found in config")

        table_cfg = self.config.tables[table_name]
        csv_path = f"{self.root}/{table_cfg.file_path}"
        csv_path = clean_path(csv_path)

        logger.info(f"Scanning table: {table_name} from {csv_path}")
        df = self._scan_table(csv_path)

        # Convert column names to lowercase before calling preprocess_func
        df = df.rename(str.lower)
        # Number rows in source-file order. Patient uses this to order events
        # that share a timestamp, so the order is the same on every cache build.
        df = _with_source_row(df)

        # Check if there is a preprocessing function for this table
        preprocess_func: Optional[Callable[[nw.LazyFrame], nw.LazyFrame]]
        preprocess_func = getattr(self, f"preprocess_{table_name}", None)
        if preprocess_func is not None:
            logger.info(
                f"Preprocessing table: {table_name} with {preprocess_func.__name__}"
            )
            df = preprocess_func(nw.from_native(df)).to_native()  # type: ignore
            # A hook should keep SOURCE_ROW. If it drops the column, rows are
            # numbered again in the hook's output order, which is the same on
            # every build only if the hook keeps (or deterministically sets)
            # the row order; a hook that reorders or aggregates rows should
            # carry SOURCE_ROW through.
            if SOURCE_ROW not in df.collect_schema().names():
                df = _with_source_row(df)

        # Handle joins
        for join_cfg in table_cfg.join:
            other_csv_path = f"{self.root}/{join_cfg.file_path}"
            other_csv_path = clean_path(other_csv_path)
            logger.info(f"Joining with table: {other_csv_path}")
            join_df = self._scan_table(other_csv_path)
            join_df = join_df.rename(str.lower)
            join_key = join_cfg.on.lower()
            columns = [c.lower() for c in join_cfg.columns]
            select_cols = [join_key] + [c for c in columns if c != join_key]
            how = _JOIN_HOW_MAP.get(join_cfg.how, join_cfg.how)

            # A one-to-many join copies a row's SOURCE_ROW to every match;
            # Patient orders the copies by their other columns. Rows a right
            # or outer join adds without a match get -1 when the column is
            # cast.
            df = df.join(
                join_df.select(select_cols),
                on=join_key,
                how=how,
                coalesce=True,
            )

        patient_id_col = table_cfg.patient_id
        timestamp_col = table_cfg.timestamp
        timestamp_format = table_cfg.timestamp_format
        attribute_cols = table_cfg.attributes

        # Timestamp expression
        schema = df.collect_schema()
        if timestamp_col:
            if isinstance(timestamp_col, list):
                # Concatenate all timestamp parts in order with no separator
                ts_expr = pl.concat_str(
                    [pl.col(col.lower()).cast(pl.String) for col in timestamp_col],
                    ignore_nulls=False,
                ).str.to_datetime(
                    format=timestamp_format,
                    time_unit="ms",
                    strict=True,
                )
            else:
                ts_col_lower = timestamp_col.lower()
                ts_dtype = schema[ts_col_lower]
                if isinstance(ts_dtype, pl.Datetime):
                    # Typed sources (e.g. Parquet) already carry native timestamps:
                    # skip the string round-trip and only normalize the unit.
                    ts_expr = pl.col(ts_col_lower)
                    if ts_dtype.time_zone is not None:
                        ts_expr = ts_expr.dt.convert_time_zone(
                            "UTC"
                        ).dt.replace_time_zone(None)
                    ts_expr = ts_expr.cast(pl.Datetime("ms"))
                elif ts_dtype == pl.Date:
                    ts_expr = pl.col(ts_col_lower).cast(pl.Datetime("ms"))
                else:
                    ts_expr = (
                        pl.col(ts_col_lower)
                        .cast(pl.String)
                        .str.to_datetime(
                            format=timestamp_format,
                            time_unit="ms",
                            strict=True,
                        )
                    )
        else:
            ts_expr = pl.lit(None, dtype=pl.Datetime("ms"))

        # If patient_id_col is None, use row index as patient_id
        if patient_id_col:
            patient_id_expr = pl.col(patient_id_col.lower()).cast(pl.String)
        else:
            df = _with_row_number(df, "_pyhealth_row_patient_id")
            patient_id_expr = pl.col("_pyhealth_row_patient_id").cast(pl.String)

        attr_exprs = [
            pl.col(attr.lower()).alias(f"{table_name}/{attr}")
            for attr in attribute_cols
        ]

        event_frame = df.select(
            [
                patient_id_expr.alias("patient_id"),
                pl.lit(table_name).alias("event_type"),
                ts_expr.alias("timestamp"),
                pl.col(SOURCE_ROW),
                *attr_exprs,
            ]
        )
        return _source_row_as_int32(event_frame)

    @property
    def unique_patient_ids(self) -> List[str]:
        """Returns a list of unique patient IDs.

        Returns:
            List[str]: List of unique patient IDs.
        """
        if self._unique_patient_ids is None:
            self._unique_patient_ids = (
                self.global_event_df.select("patient_id")
                .unique()
                .collect(engine="streaming")
                .to_series()
                .to_list()
            )
            logger.info(f"Found {len(self._unique_patient_ids)} unique patient IDs")
        return self._unique_patient_ids

    def get_patient(self, patient_id: str) -> Patient:
        """Retrieves a Patient object for the given patient ID.

        Args:
            patient_id (str): The ID of the patient to retrieve.

        Returns:
            Patient: The Patient object for the given ID.

        Raises:
            AssertionError: If the patient ID is not found in the dataset.
        """
        assert (
            patient_id in self.unique_patient_ids
        ), f"Patient {patient_id} not found in dataset"

        data_source = self.global_event_df.filter(
            pl.col("patient_id") == patient_id
        ).collect(engine="streaming")
        return Patient(patient_id=patient_id, data_source=data_source)

    def iter_patients(self, df: Optional[pl.LazyFrame] = None) -> Iterator[Patient]:
        """Yields Patient objects for each unique patient in the dataset.

        Yields:
            Iterator[Patient]: An iterator over Patient objects.
        """
        if df is None:
            df = self.global_event_df
        patient_ids = (
            df.select("patient_id")
            .unique(maintain_order=True)
            .collect(engine="streaming")
            .to_series()
        )

        for patient_id in patient_ids:
            patient_df = df.filter(pl.col("patient_id") == patient_id).collect(
                engine="streaming"
            )
            yield Patient(patient_id=patient_id, data_source=patient_df)

    def stats(self) -> None:
        """Prints statistics about the dataset."""
        stats = self.global_event_df.select(
            pl.len().alias("n_events"),
            pl.col("patient_id").n_unique().alias("n_patients"),
        ).collect(engine="streaming")
        print(f"Dataset: {self.dataset_name}")
        print(f"Dev mode: {self.dev}")
        print(f"Number of patients: {stats['n_patients'][0]}")
        print(f"Number of events: {stats['n_events'][0]}")

    @property
    def default_task(self) -> Optional[BaseTask]:
        """Returns the default task for the dataset.

        Returns:
            Optional[BaseTask]: The default task, if any.
        """
        return None

    def _task_transform(
        self, task: BaseTask, output_dir: Path, num_workers: int
    ) -> None:
        self._main_guard(self._task_transform.__name__)

        logger.info(
            f"Applying task transformations on data with {num_workers} workers..."
        )
        global_event_df = task.pre_filter(self.global_event_df)
        patient_ids = (
            global_event_df.select("patient_id")
            .unique()
            .collect(engine="streaming")
            .to_series()
            # .sort can reduce runtime by 5%.
            .sort()
        )

        if in_notebook():
            logger.info(
                "Detected Jupyter notebook environment, setting num_workers to 1"
            )
            num_workers = 1
        num_workers = min(num_workers, len(patient_ids))  # Avoid spawning empty workers

        # This ensures worker's polars threads are limited to avoid oversubscription,
        # which can lead to additional 75% speedup when num_workers is large.
        threads_per_worker = max(1, (os.cpu_count() or 1) // num_workers)

        try:
            with set_env(
                POLARS_MAX_THREADS=str(threads_per_worker),
                DATA_OPTIMIZER_NUM_WORKERS=str(num_workers),
            ):
                if num_workers == 1:
                    logger.info("Single worker mode, processing sequentially")
                    _task_transform_fn(
                        (0, task, patient_ids, global_event_df, output_dir)
                    )
                    _litdata_merge(output_dir)
                    return

                # spwan is required for polars in multiprocessing, see https://docs.pola.rs/user-guide/misc/multiprocessing/#summary
                ctx = multiprocessing.get_context("spawn")
                queue = ctx.Queue()
                # Send the task pickled: if a worker cannot unpickle it (e.g. the
                # class is defined under `if __name__ == "__main__":`), the error
                # is raised in _task_transform_fn and reaches the caller, instead
                # of failing inside the pool's own argument handling, which hangs.
                task_bytes = pickle.dumps(task)
                args_list = [
                    (
                        worker_id,
                        task_bytes,
                        pids,
                        global_event_df,
                        output_dir,
                    )
                    for worker_id, pids in enumerate(
                        itertools.batched(
                            patient_ids, len(patient_ids) // num_workers + 1
                        )
                    )
                ]
                with ctx.Pool(
                    processes=num_workers,
                    initializer=_task_transform_init,
                    initargs=(queue,),
                ) as pool:
                    result = pool.map_async(_task_transform_fn, args_list)  # type: ignore
                    with tqdm(total=len(patient_ids)) as progress:
                        while not result.ready():
                            try:
                                progress.update(queue.get(timeout=1))
                            except Empty:
                                pass

                        # remaining items
                        while not queue.empty():
                            progress.update(queue.get())
                    result.get()  # ensure exceptions are raised
                _litdata_merge(output_dir)

                logger.info(f"Task transformation completed and saved to {output_dir}")
        except Exception as e:
            logger.error(
                f"Error during task transformation, cleaning up output directory: {output_dir}"
            )
            shutil.rmtree(output_dir)
            raise e

    def _proc_transform(
        self, task_df: Path, output_dir: Path, num_workers: int
    ) -> None:
        self._main_guard(self._proc_transform.__name__)

        logger.info(f"Applying processors on data with {num_workers} workers...")
        num_samples = len(litdata.StreamingDataset(str(task_df)))

        if in_notebook():
            logger.info(
                "Detected Jupyter notebook environment, setting num_workers to 1"
            )
            num_workers = 1

        num_workers = min(num_workers, num_samples)  # Avoid spawning empty workers
        try:
            with set_env(DATA_OPTIMIZER_NUM_WORKERS=str(num_workers)):
                if num_workers == 1:
                    logger.info("Single worker mode, processing sequentially")
                    _proc_transform_fn((0, task_df, 0, num_samples, output_dir))
                    _litdata_merge(output_dir)
                    return

                ctx = multiprocessing.get_context("spawn")
                queue = ctx.Queue()
                linspace = more_itertools.sliding_window(
                    np.linspace(0, num_samples, num_workers + 1, dtype=int), 2
                )
                args_list = [
                    (
                        worker_id,
                        task_df,
                        start,
                        end,
                        output_dir,
                    )
                    for worker_id, (start, end) in enumerate(linspace)
                ]
                with ctx.Pool(
                    processes=num_workers,
                    initializer=_proc_transform_init,
                    initargs=(queue,),
                ) as pool:
                    result = pool.map_async(_proc_transform_fn, args_list)  # type: ignore
                    with tqdm(total=num_samples) as progress:
                        while not result.ready():
                            try:
                                progress.update(queue.get(timeout=1))
                            except Empty:
                                pass

                        # remaining items
                        while not queue.empty():
                            progress.update(queue.get())
                    result.get()  # ensure exceptions are raised
                _litdata_merge(output_dir)

                logger.info(
                    f"Processor transformation completed and saved to {output_dir}"
                )
        except Exception as e:
            logger.error(f"Error during processor transformation.")
            shutil.rmtree(output_dir)
            raise e
        finally:
            self.clean_tmpdir()

    @preserve_rng_state()
    def set_task(
        self,
        task: Optional[BaseTask] = None,
        num_workers: Optional[int] = None,
        input_processors: Optional[Dict[str, FeatureProcessor]] = None,
        output_processors: Optional[Dict[str, FeatureProcessor]] = None,
        split: Split | None = None,
        view: "TaskView | str | None" = None,
    ) -> SampleDataset | tuple[SampleDataset, ...]:
        """Processes the base dataset to generate the task-specific sample dataset.
        The cache structure is as follows::

            {task_name}_{task_uuid}/        # Cached data for specific task based on task name, schema, and args
                task_df.ld/                 # Intermediate task dataframe, shared by the task's views
                samples_{proc_uuid}.ld/     # Final processed samples after applying processors
                    schema.pkl              # Saved SampleBuilder schema
                    split.npz               # Sample indices per split part (with split= only)
                    *.bin                   # Processed sample files

        Args:
            task (Optional[BaseTask]): The task to set. Uses default task if None.
            num_workers (int): Number of workers for multi-threading. Default is `self.num_workers`.
            input_processors (Optional[Dict[str, FeatureProcessor]]):
                Pre-fitted input processors. If provided, these will be used
                instead of creating new ones from task's input_schema. Defaults to None.
            output_processors (Optional[Dict[str, FeatureProcessor]]):
                Pre-fitted output processors. If provided, these will be used
                instead of creating new ones from task's output_schema. Defaults to None.
            split (Optional[Split]): Split the samples, e.g. by patient with
                ``PatientSplit``, and fit every processor on the first
                (training) part only, so the other parts never shape
                preprocessing. The parts are used as the split returns them.
                Samples are streamed;
                nothing is loaded into memory beyond the per-sample index that
                processing already keeps. Defaults to None: fit on all samples
                and return one dataset, as before.

        Returns:
            SampleDataset: The generated sample dataset, or, with ``split``, a
            tuple with one dataset per part, training part first, whose
            processors were fitted on the training part.

        Examples:
            >>> from pyhealth.datasets import PatientSplit
            >>> train, val, test = dataset.set_task(  # doctest: +SKIP
            ...     task, split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=42)
            ... )

        Raises:
            AssertionError: If no default task is found and task is None.
        """
        self._main_guard(self.set_task.__name__)

        if task is None:
            assert self.default_task is not None, "No default tasks found"
            task = self.default_task

        # Resolve / validate the optional view.
        if isinstance(view, str):
            try:
                from pyhealth.views import get_view
            except Exception:
                from pyhealth.views.base import get_view  # type: ignore

            view = get_view(view)
        if view is not None:
            try:
                from pyhealth.views.base import TaskView
            except Exception:
                TaskView = None  # type: ignore[assignment]
            if TaskView is not None:
                if not isinstance(view, TaskView):
                    raise TypeError(
                        f"view must be a TaskView or a view name (str), got "
                        f"{type(view).__name__}: {view!r}"
                    )
            else:
                # Views layer unavailable: fall back to a duck-type check.
                if not all(
                    hasattr(view, attr)
                    for attr in ("name", "fit", "transform", "output_processors")
                ):
                    raise TypeError(
                        f"view must be a TaskView or a view name (str), got "
                        f"{type(view).__name__}: {view!r}"
                    )
        if view is None and not getattr(task, "input_schema", None):
            if getattr(task, "field_metadata", None) or getattr(
                task, "input_fields", None
            ):
                raise ValueError(
                    f"Task {getattr(task, 'task_name', type(task).__name__)!r} is a "
                    "Record-based (lossless) task: it has field_metadata/input_fields "
                    "but no input_schema, so a view is required to project its "
                    "records into model inputs. Pass a view, e.g. "
                    "dataset.set_task(task, view=DenseView()) or "
                    "dataset.set_task(task, view=TaskView.for_model(Model)) "
                    "or view='dense'."
                )

        if num_workers is None:
            num_workers = self.num_workers

        logger.info(
            f"Setting task {task.task_name} for {self.dataset_name} base dataset..."
        )

        cache_dir = self._task_cache_dir(task)
        cache_dir.mkdir(parents=True, exist_ok=True)

        proc_params = json.dumps(
            {
                "input_processors": (
                    {
                        f"{k}_{v.__class__.__name__}": vars(v)
                        for k, v in input_processors.items()
                    }
                    if input_processors
                    else None
                ),
                "output_processors": (
                    {
                        f"{k}_{v.__class__.__name__}": vars(v)
                        for k, v in output_processors.items()
                    }
                    if output_processors
                    else None
                ),
                # Layout of processed samples on disk; a new layout gets a new cache.
                "storage_format": STORAGE_FORMAT,
                # Each view keys its own processed samples; the task samples
                # themselves are shared (see _task_cache_dir).
                **(
                    {
                        "view": view.name,
                        "view_config": view.cache_config()
                        if callable(getattr(view, "cache_config", None))
                        else {},
                    }
                    if view is not None
                    else {}
                ),
                # Only present with a split, so existing unsplit caches keep their key.
                **({"split": split.to_dict()} if split is not None else {}),
            },
            sort_keys=True,
            default=str,
        )

        task_df_path = Path(cache_dir) / "task_df.ld"
        samples_path = (
            Path(cache_dir)
            / f"samples_{uuid.uuid5(uuid.NAMESPACE_DNS, proc_params)}.ld"
        )

        logger.info(f"Task cache paths: task_df={task_df_path}, samples={samples_path}")

        task_df_path.mkdir(parents=True, exist_ok=True)
        samples_path.mkdir(parents=True, exist_ok=True)

        def _is_valid_litdata_cache(path: Path) -> bool:
            """Return True if index.json exists. litdata only writes index.json after
            all .bin chunks are flushed, so its presence guarantees a complete cache."""
            return (path / "index.json").exists()

        # Fast path: cache already valid, no lock needed (reads are always safe).
        # Slow path: acquire a per-cache-dir file lock so that concurrent processes
        # (e.g. parallel hparam jobs) don't race to build the same litdata cache.
        # The double-checked pattern inside the lock means the winner builds it
        # once; all others wait, re-check, and skip.
        if not _is_valid_litdata_cache(samples_path):
            lock_path = Path(cache_dir) / "build.lock"
            with FileLock(str(lock_path), timeout=7200):
                # Re-check inside the lock — another process may have built it
                # while we were waiting.
                if _is_valid_litdata_cache(samples_path):
                    logger.info(
                        f"Found cached processed samples at {samples_path} (built by another process)."
                    )
                else:
                    # Check if task_df cache is valid; rebuild if not
                    if not _is_valid_litdata_cache(task_df_path):
                        self._task_transform(
                            task,
                            task_df_path,
                            num_workers,
                        )
                    else:
                        logger.info(
                            f"Found cached task dataframe at {task_df_path}, skipping task transformation."
                        )

                    # Build processors and fit on the dataset
                    logger.info(f"Fitting processors on the dataset...")
                    dataset = litdata.StreamingDataset(
                        str(task_df_path),
                        transform=lambda x: pickle.loads(x["sample"]),
                    )
                    builder = SampleBuilder(
                        input_schema=task.input_schema,  # type: ignore
                        output_schema=task.output_schema,  # type: ignore
                        input_processors=input_processors,
                        output_processors=output_processors,
                        view=view,
                        field_metadata=getattr(task, "field_metadata", {}),
                        input_fields=getattr(task, "input_fields", ()),
                    )
                    builder.fit(
                        dataset,
                        split=split,
                        require_split=bool(view.requires_fit)
                        if view is not None and hasattr(view, "requires_fit")
                        else False,
                    )
                    builder.save(str(samples_path / "schema.pkl"))
                    if split is not None:
                        # Written before the samples, whose index.json marks the
                        # cache complete, so a valid cache always has its split.
                        np.savez(samples_path / "split.npz", *builder.split_indices)

                    # Apply processors and save final samples to cache_dir
                    logger.info(f"Processing samples and saving to {samples_path}...")
                    self._proc_transform(
                        task_df_path,
                        samples_path,
                        num_workers,
                    )
                    logger.info(f"Cached processed samples to {samples_path}")
        else:
            logger.info(
                f"Found cached processed samples at {samples_path}, skipping processing."
            )

        samples = SampleDataset(
            path=str(samples_path),
            dataset_name=self.dataset_name,
            task_name=task.task_name,
        )
        if split is None:
            return samples
        with np.load(samples_path / "split.npz") as parts:
            return tuple(
                samples.subset(parts[f"arr_{k}"]) for k in range(len(parts.files))
            )

    def _main_guard(self, func_name: str):
        """Warn if method is accessed from a non-main process."""

        if not multiprocessing.current_process().name == "MainProcess":
            logger.warning(
                f"{func_name} method accessed from a non-main process. This may lead to unexpected behavior.\n"
                + "Consider use __name__ == '__main__' guard when using multiprocessing."
            )
            exit(1)
