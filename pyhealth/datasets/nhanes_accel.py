"""NHANES 2003-2006 hip accelerometer data with linked mortality, as events.

Contributors:
    Srihas Rao (NetID: srao57)
    Deepak Salian (NetID: dsali5)
    Arjit Bose (NetID: arjit2)

Paper (reproduced):
    Song, Yin, et al. "MotionAge: A Deep Learning Framework for Biological
    Age Prediction from Wearable Activity." Machine Learning for Healthcare
    (MLHC), 2026. https://openreview.net/pdf?id=xGw1o9acWa

Dataset:
    National Health and Nutrition Examination Survey (NHANES), 2003-2004 and
    2005-2006 cycles: https://wwwn.cdc.gov/nchs/nhanes/
    NCHS public-use linked mortality files (2019 linkage):
    https://www.cdc.gov/nchs/data-linkage/mortality-public.htm

Description:
    Converts the raw NHANES files (minute-level physical activity monitor
    data, demographics, body measures and linked mortality) into three tidy
    tables that :class:`~pyhealth.datasets.BaseDataset` loads as events:
    one ``demographics`` event and one ``mortality`` event per participant,
    and one ``activity`` event per 5-minute epoch of accelerometer wear.
    Non-wear time is found with the Choi et al. (2011) algorithm, so time
    when the monitor was off is not mistaken for sitting still.
"""

import json
import logging
import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

NHANES_ACCEL_TABLES = ("demographics", "mortality", "activity")

# NHANES file suffix -> survey cycle.
_CYCLES = {"c": "2003-2004", "d": "2005-2006"}
_RAW_EXTENSIONS = (".xpt", ".zip", ".csv")  # Searched in this order.
_PREPARED_FOLDER = "nhanes_accel"
_SETTINGS_FILE = "nhanes_accel-settings.json"
_FORMAT_VERSION = 1

_EPOCH_MINUTES = 5
_MAX_COUNT = 32767  # PAXINTEN hard edit in the NHANES codebook.
_SAS_TINY = 1e-10  # pandas reads SAS transport zeros as about 5.4e-79.
# Sunday 2 January 2000. NHANES gives a day of the week but no date, so every
# participant's week is placed on this synthetic week.
_ANCHOR_SUNDAY = pd.Timestamp("2000-01-02")

_DEMO_COLUMNS = ["SEQN", "RIDAGEYR", "RIAGENDR"]
_BMX_COLUMNS = ["SEQN", "BMXBMI"]
_PAXRAW_COLUMNS = [
    "SEQN",
    "PAXSTAT",
    "PAXCAL",
    "PAXDAY",
    "PAXN",
    "PAXHOUR",
    "PAXMINUT",
    "PAXINTEN",
]
# NCHS public-use linked mortality file layout for NHANES (0-based, end
# exclusive): SEQN 1-14, ELIGSTAT 15, MORTSTAT 16, PERMTH_INT 43-45,
# PERMTH_EXM 46-48.
_MORTALITY_COLSPECS = [(0, 14), (14, 15), (15, 16), (42, 45), (45, 48)]
_MORTALITY_NAMES = ["SEQN", "ELIGSTAT", "MORTSTAT", "PERMTH_INT", "PERMTH_EXM"]

_DEMOGRAPHICS_OUT = ["seqn", "cycle", "age", "sex", "bmi"]
_MORTALITY_OUT = ["seqn", "eligstat", "mortstat", "permth_int", "permth_exm"]
_ACTIVITY_OUT = [
    "seqn",
    "epoch",
    "timestamp",
    "day_of_week",
    "hour",
    "activity",
    "wear_minutes",
    "wear_fraction",
]

_DOWNLOAD_HINT = (
    "Download the NHANES files from https://wwwn.cdc.gov/nchs/nhanes/ and the "
    "linked mortality files from "
    "https://www.cdc.gov/nchs/data-linkage/mortality-public.htm"
)


class NHANESAccelDataset(BaseDataset):
    """NHANES 2003-2006 hip accelerometer epochs with linked mortality.

    In the NHANES 2003-2004 and 2005-2006 cycles, participants aged 6 and
    older wore a hip ActiGraph accelerometer for 7 days, which recorded an
    activity count every minute (``PAXRAW_C`` / ``PAXRAW_D``). The NCHS
    public-use linked mortality files follow adult participants for death
    through 2019. Both are public:
    https://wwwn.cdc.gov/nchs/nhanes/ and
    https://www.cdc.gov/nchs/data-linkage/mortality-public.htm

    Expected raw files, anywhere under ``root`` (names are case-insensitive;
    ``<s>`` is ``C`` for 2003-2004 and ``D`` for 2005-2006; each NHANES table
    can be ``.xpt``, a ``.zip`` containing only that ``.xpt``, or ``.csv``)::

        DEMO_<s>   BMX_<s>   PAXRAW_<s>
        NHANES_2003_2004_MORT_2019_PUBLIC.dat
        NHANES_2005_2006_MORT_2019_PUBLIC.dat

    A cycle is used when its ``DEMO`` file is found. On first use the raw
    files are converted into ``root/nhanes_accel/<settings>/``, and later
    runs reuse that folder. Each combination of settings gets its own
    folder, so a small development build never overwrites the full one.

    Participants are kept when they are at least ``min_age`` years old, are
    eligible for mortality linkage (``ELIGSTAT == 1``) and have at least one
    valid accelerometer minute. All three tables hold the same participants.

    Tables (``patient_id`` is ``SEQN``):

    * ``demographics`` (one event, no timestamp): ``cycle``
      (``"2003-2004"`` or ``"2005-2006"``), ``age`` (``RIDAGEYR``, years,
      top-coded at 85), ``sex`` (1 = male, 2 = female), ``bmi``
      (``BMXBMI``, may be missing).
    * ``mortality`` (one event, no timestamp): ``eligstat`` (always 1),
      ``mortstat`` (0 = assumed alive, 1 = assumed deceased),
      ``permth_int`` and ``permth_exm`` (months of follow-up from the
      interview and from the exam).
    * ``activity`` (one event per 5-minute epoch): ``epoch`` (0, 1, ...),
      ``day_of_week`` (0 = Sunday ... 6 = Saturday), ``hour`` (0-23),
      ``activity`` (mean counts per worn minute, 0.0 if no minute was worn),
      ``wear_minutes`` (0-5) and ``wear_fraction`` (``wear_minutes / 5``).
      Timestamps are synthetic: the week is placed on the week starting
      Sunday 2000-01-02, so only their order, time of day and day of week
      mean anything.

    A minute counts as worn when it is valid (``PAXSTAT == 1``,
    ``PAXCAL == 1`` and ``0 <= PAXINTEN <= 32767``) and the Choi et al.
    (2011, Med Sci Sports Exerc 43(2):357-364) algorithm does not flag it as
    non-wear: at least ``nonwear_min_minutes`` (90) consecutive zero counts,
    allowing interruptions of up to 2 minutes of nonzero counts that have 30
    zero minutes before and after. Invalid and missing minutes are not worn.

    Args:
        root: Folder holding the raw NHANES files. Must be writable, since
            the prepared tables are written under it.
        tables: Tables to load. Defaults to all of
            :data:`NHANES_ACCEL_TABLES`.
        dataset_name: Name of the dataset. Defaults to ``"nhanes_accel"``.
        config_path: Path to the YAML config. Defaults to the bundled
            ``configs/nhanes_accel.yaml``.
        min_age: Youngest age (years) to keep. Defaults to 18.
        max_participants: If set, prepare only about this many participants,
            split evenly across the cycles found, for quick development
            runs. ``None`` (the default) prepares everyone.
        nonwear_min_minutes: Shortest run of zero counts (minutes) that
            counts as non-wear. Defaults to 90, as in Choi et al. (2011).
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`
            (``cache_dir``, ``num_workers``, ``dev``).

    Raises:
        FileNotFoundError: If ``root`` does not exist, no cycle is found, or
            a found cycle is missing one of its files.
        ValueError: If an argument is out of range, a table name is unknown,
            a raw file lacks a required column, or ``PAXRAW`` is not sorted
            by ``SEQN``.

    Examples:
        >>> from pyhealth.datasets import NHANESAccelDataset
        >>> dataset = NHANESAccelDataset(root="/path/to/nhanes")  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
        >>> patient = dataset.get_patient(  # doctest: +SKIP
        ...     dataset.unique_patient_ids[0]
        ... )
        >>> epochs = patient.get_events(  # doctest: +SKIP
        ...     "activity", return_df=True
        ... )
        >>> epochs["activity/wear_fraction"].mean()  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        min_age: int = 18,
        max_participants: int | None = None,
        nonwear_min_minutes: int = 90,
        **kwargs: Any,
    ) -> None:
        if not Path(root).is_dir():
            raise FileNotFoundError(f"NHANES root folder not found: {root}")
        _check_settings(min_age, max_participants, nonwear_min_minutes)
        if tables is None:
            tables = list(NHANES_ACCEL_TABLES)
        unknown = sorted(set(tables) - set(NHANES_ACCEL_TABLES))
        if unknown:
            raise ValueError(
                f"Unknown NHANES tables {unknown}; choose from {NHANES_ACCEL_TABLES}"
            )
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "nhanes_accel.yaml")

        self.min_age = min_age
        self.max_participants = max_participants
        self.nonwear_min_minutes = nonwear_min_minutes
        self.prepared_dir = _prepared_dir(
            root, min_age, max_participants, nonwear_min_minutes
        )
        settings = _settings(min_age, max_participants, nonwear_min_minutes)
        if not _is_prepared(self.prepared_dir, settings):
            logger.info(f"Preparing NHANES tables in {self.prepared_dir}")
            self.prepare_metadata(root, min_age, max_participants, nonwear_min_minutes)

        super().__init__(
            root=str(self.prepared_dir),
            tables=tables,
            dataset_name=dataset_name or "nhanes_accel",
            config_path=config_path,
            **kwargs,
        )

    @staticmethod
    def prepare_metadata(
        root: str,
        min_age: int = 18,
        max_participants: int | None = None,
        nonwear_min_minutes: int = 90,
    ) -> Path:
        """Converts the raw NHANES files into the three prepared tables.

        Steps: find each cycle's files; join demographics, body measures and
        mortality on ``SEQN`` and keep eligible adults; then stream the
        minute-level ``PAXRAW`` file in chunks, find each participant's worn
        minutes and write their 5-minute epochs. Called by ``__init__`` when
        the prepared folder for these settings is missing or incomplete.

        Args:
            root: Folder holding the raw NHANES files.
            min_age: Youngest age (years) to keep.
            max_participants: If set, prepare only about this many
                participants, split evenly across the cycles found.
            nonwear_min_minutes: Shortest run of zero counts (minutes) that
                counts as non-wear.

        Returns:
            The folder the tables were written to.

        Raises:
            FileNotFoundError: If no cycle is found or a cycle is incomplete.
            ValueError: If a file lacks a required column, ``PAXRAW`` is not
                sorted by ``SEQN``, or no participant is left.

        Examples:
            >>> from pyhealth.datasets import NHANESAccelDataset
            >>> folder = NHANESAccelDataset.prepare_metadata(  # doctest: +SKIP
            ...     "/path/to/nhanes", max_participants=200
            ... )
        """
        import pyarrow as pa
        import pyarrow.parquet as pq

        _check_settings(min_age, max_participants, nonwear_min_minutes)
        cycles = _find_raw_files(Path(root).resolve())
        out_dir = _prepared_dir(root, min_age, max_participants, nonwear_min_minutes)
        out_dir.mkdir(parents=True, exist_ok=True)
        settings_path = out_dir / _SETTINGS_FILE
        settings_path.unlink(missing_ok=True)  # Marks the folder unfinished.
        per_cycle = (
            None
            if max_participants is None
            else math.ceil(max_participants / len(cycles))
        )

        activity_path = out_dir / "nhanes_accel-activity.parquet"
        partial_path = out_dir / "nhanes_accel-activity.parquet.partial"
        schema = pa.schema(
            [
                ("seqn", pa.int64()),
                ("epoch", pa.int32()),
                ("timestamp", pa.timestamp("ms")),
                ("day_of_week", pa.int8()),
                ("hour", pa.int8()),
                ("activity", pa.float32()),
                ("wear_minutes", pa.int8()),
                ("wear_fraction", pa.float32()),
            ]
        )
        participants = []
        with pq.ParquetWriter(partial_path, schema) as writer:
            for suffix, files in cycles.items():
                people = _build_participants(files, suffix, min_age)
                kept: list[int] = []
                for seqn, minutes in _iter_participant_minutes(
                    files["paxraw"], set(people["SEQN"])
                ):
                    epochs = _minutes_to_epochs(minutes, nonwear_min_minutes)
                    if epochs is None:
                        continue  # No valid minute (unreliable or uncalibrated).
                    epochs.insert(0, "seqn", seqn)
                    writer.write_table(
                        pa.Table.from_pandas(
                            epochs, schema=schema, preserve_index=False
                        )
                    )
                    kept.append(seqn)
                    if per_cycle is not None and len(kept) >= per_cycle:
                        break
                logger.info(
                    f"NHANES {_CYCLES[suffix]}: {len(people)} eligible participants, "
                    f"{len(kept)} with valid accelerometer data"
                )
                participants.append(people[people["SEQN"].isin(kept)])

        table = pd.concat(participants, ignore_index=True).sort_values("SEQN")
        if table.empty:
            partial_path.unlink(missing_ok=True)
            raise ValueError(
                "No participant is eligible and has valid accelerometer data."
            )
        table = table.rename(columns=str.lower).rename(
            columns={"ridageyr": "age", "riagendr": "sex", "bmxbmi": "bmi"}
        )
        table[_DEMOGRAPHICS_OUT].to_csv(
            out_dir / "nhanes_accel-demographics.csv", index=False
        )
        table[_MORTALITY_OUT].to_csv(
            out_dir / "nhanes_accel-mortality.csv", index=False
        )
        os.replace(partial_path, activity_path)
        settings = _settings(min_age, max_participants, nonwear_min_minutes)
        with open(settings_path, "w") as handle:
            json.dump({**settings, "participants": len(table)}, handle, indent=2)
        logger.info(f"Wrote {len(table)} NHANES participants to {out_dir}")
        return out_dir


def _check_settings(
    min_age: int, max_participants: int | None, nonwear_min_minutes: int
) -> None:
    """Raises ValueError if a preparation setting is out of range.

    Args:
        min_age: Youngest age (years) to keep; must be 0 or more.
        max_participants: ``None``, or at least 1.
        nonwear_min_minutes: At least 1.

    Raises:
        ValueError: If a setting is out of range.
    """
    if min_age < 0:
        raise ValueError(f"min_age must be 0 or more, got {min_age}")
    if max_participants is not None and max_participants < 1:
        raise ValueError(f"max_participants must be at least 1, got {max_participants}")
    if nonwear_min_minutes < 1:
        raise ValueError(
            f"nonwear_min_minutes must be at least 1, got {nonwear_min_minutes}"
        )


def _settings(
    min_age: int, max_participants: int | None, nonwear_min_minutes: int
) -> dict[str, Any]:
    """Returns the settings that determine the prepared tables.

    Args:
        min_age: Youngest age (years) kept.
        max_participants: Participant limit, or ``None``.
        nonwear_min_minutes: Shortest zero run counted as non-wear.

    Returns:
        A JSON-serializable dict, saved next to the tables.
    """
    return {
        "format_version": _FORMAT_VERSION,
        "min_age": min_age,
        "max_participants": max_participants,
        "nonwear_min_minutes": nonwear_min_minutes,
        "epoch_minutes": _EPOCH_MINUTES,
    }


def _prepared_dir(
    root: str, min_age: int, max_participants: int | None, nonwear_min_minutes: int
) -> Path:
    """Returns the folder the tables for these settings are written to.

    Args:
        root: Folder holding the raw NHANES files.
        min_age: Youngest age (years) kept.
        max_participants: Participant limit, or ``None``.
        nonwear_min_minutes: Shortest zero run counted as non-wear.

    Returns:
        ``root/nhanes_accel/age<min_age>-nonwear<minutes>[-n<limit>]``.
    """
    name = f"age{min_age}-nonwear{nonwear_min_minutes}"
    if max_participants is not None:
        name += f"-n{max_participants}"
    return Path(root).resolve() / _PREPARED_FOLDER / name


def _is_prepared(folder: Path, settings: dict[str, Any]) -> bool:
    """Checks whether a finished preparation with these settings exists.

    Args:
        folder: The prepared folder.
        settings: The expected settings, from :func:`_settings`.

    Returns:
        True if the settings file matches and all three tables exist.
    """
    settings_path = folder / _SETTINGS_FILE
    if not settings_path.is_file():
        return False
    with open(settings_path) as handle:
        saved = json.load(handle)
    saved.pop("participants", None)
    tables = [
        "nhanes_accel-demographics.csv",
        "nhanes_accel-mortality.csv",
        "nhanes_accel-activity.parquet",
    ]
    return saved == settings and all((folder / name).is_file() for name in tables)


def _find_raw_files(root: Path) -> dict[str, dict[str, Path]]:
    """Finds each NHANES cycle's raw files under ``root``.

    File names are matched case-insensitively. The prepared folder is
    skipped, so it is never mistaken for raw data.

    Args:
        root: Folder to search, including subfolders.

    Returns:
        Maps cycle suffix (``"c"``, ``"d"``) to a dict with the paths of
        ``"demo"``, ``"bmx"``, ``"paxraw"`` and ``"mortality"``, for every
        cycle whose DEMO file is present.

    Raises:
        FileNotFoundError: If no DEMO file is found, or a found cycle is
            missing one of its other files.
        ValueError: If the same file name is found in more than one folder.
    """
    found: dict[str, list[Path]] = {}
    for folder, subfolders, names in os.walk(root):
        subfolders[:] = [name for name in subfolders if name != _PREPARED_FOLDER]
        for name in names:
            found.setdefault(name.lower(), []).append(Path(folder) / name)

    def pick(candidates: list[str]) -> Path | None:
        for name in candidates:
            paths = found.get(name, [])
            if len(paths) > 1:
                raise ValueError(
                    f"Found {name} in more than one folder under {root}: {paths}. "
                    "Keep one copy so the right one is used."
                )
            if paths:
                return paths[0]
        return None

    cycles: dict[str, dict[str, Path]] = {}
    for suffix, years in _CYCLES.items():
        demo = pick([f"demo_{suffix}{ext}" for ext in _RAW_EXTENSIONS])
        if demo is None:
            continue
        files: dict[str, Path | None] = {"demo": demo}
        for key in ("bmx", "paxraw"):
            files[key] = pick([f"{key}_{suffix}{ext}" for ext in _RAW_EXTENSIONS])
        prefix = f"nhanes_{years.replace('-', '_')}_mort_"
        # The newest linkage sorts last (e.g. MORT_2019 after MORT_2015).
        mortality = sorted(
            name for name in found if name.startswith(prefix) and name.endswith(".dat")
        )
        files["mortality"] = pick(mortality[-1:])
        missing = sorted(key for key, path in files.items() if path is None)
        if missing:
            raise FileNotFoundError(
                f"NHANES {years} (DEMO_{suffix.upper()}) is missing its {missing} "
                f"file(s) under {root}. {_DOWNLOAD_HINT}"
            )
        cycles[suffix] = files  # type: ignore[assignment]
    if not cycles:
        raise FileNotFoundError(
            f"No DEMO_C or DEMO_D file (.xpt, .zip or .csv) found under {root}. "
            f"{_DOWNLOAD_HINT}"
        )
    return cycles


def _require_columns(frame: pd.DataFrame, columns: list[str], path: Path) -> None:
    """Raises ValueError naming any required column missing from a file.

    Args:
        frame: The table read from ``path``.
        columns: Column names that must be present.
        path: The file, for the error message.

    Raises:
        ValueError: If a column is missing.
    """
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing required columns {missing}")


def _clean_sas_zeros(frame: pd.DataFrame) -> pd.DataFrame:
    """Sets the tiny values pandas reads for SAS transport zeros to 0.

    Args:
        frame: A table read from an ``.xpt`` file.

    Returns:
        The same table, with numeric values below 1e-10 in size set to 0.
    """
    numeric = frame.select_dtypes("number").columns
    frame[numeric] = frame[numeric].mask(frame[numeric].abs() < _SAS_TINY, 0.0)
    return frame


def _read_table(path: Path, columns: list[str]) -> pd.DataFrame:
    """Reads the given columns of an NHANES ``.xpt``, ``.zip`` or ``.csv`` file.

    Args:
        path: The file. ``.csv`` is read with :func:`pandas.read_csv`;
            anything else as SAS transport with :func:`pandas.read_sas`.
        columns: Columns to keep; all must be present.

    Returns:
        The selected columns, with SAS zeros cleaned.

    Raises:
        ValueError: If a column is missing.
    """
    if path.suffix.lower() == ".csv":
        frame = pd.read_csv(path)
    else:
        frame = pd.read_sas(path, format="xport")
    _require_columns(frame, columns, path)
    return _clean_sas_zeros(frame[columns].copy())


def _read_mortality(path: Path) -> pd.DataFrame:
    """Parses an NCHS fixed-width public-use linked mortality file.

    Args:
        path: An ``NHANES_<years>_MORT_<year>_PUBLIC.dat`` file.

    Returns:
        Columns ``SEQN``, ``ELIGSTAT``, ``MORTSTAT``, ``PERMTH_INT`` and
        ``PERMTH_EXM``; ``.`` is read as missing.
    """
    frame = pd.read_fwf(
        path,
        colspecs=_MORTALITY_COLSPECS,
        names=_MORTALITY_NAMES,
        na_values=["."],
        header=None,
    )
    return frame.dropna(subset=["SEQN"])


def _build_participants(
    files: dict[str, Path], suffix: str, min_age: int
) -> pd.DataFrame:
    """Joins one cycle's demographics, BMI and mortality, one row per person.

    Args:
        files: The cycle's files, from :func:`_find_raw_files`.
        suffix: The cycle suffix, ``"c"`` or ``"d"``.
        min_age: Youngest age (years) to keep.

    Returns:
        Participants at least ``min_age`` years old with ``ELIGSTAT == 1``:
        ``SEQN``, ``cycle``, ``RIDAGEYR``, ``RIAGENDR``, ``BMXBMI``,
        ``ELIGSTAT``, ``MORTSTAT``, ``PERMTH_INT`` and ``PERMTH_EXM``.
    """
    frame = _read_table(files["demo"], _DEMO_COLUMNS)
    others = [
        _read_table(files["bmx"], _BMX_COLUMNS),
        _read_mortality(files["mortality"]),
    ]
    frame = frame.dropna(subset=["SEQN"]).astype({"SEQN": "int64"})
    for other in others:
        other = other.dropna(subset=["SEQN"]).astype({"SEQN": "int64"})
        frame = frame.merge(other, on="SEQN", how="left", validate="one_to_one")
    keep = (frame["RIDAGEYR"] >= min_age) & (frame["ELIGSTAT"] == 1)
    frame = frame[keep].copy()
    frame.insert(1, "cycle", _CYCLES[suffix])
    return frame.reset_index(drop=True)


def _iter_participant_minutes(
    path: Path, keep: set[int], chunksize: int = 1_000_000
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Streams a ``PAXRAW`` file one participant at a time.

    The full file (over 70 million rows) does not fit in memory, so it is
    read in chunks. The last participant of each chunk is carried into the
    next chunk, so nobody's minutes are split.

    Args:
        path: The ``PAXRAW`` file (``.xpt``, ``.zip`` or ``.csv``).
        keep: ``SEQN`` values to yield; everyone else is skipped.
        chunksize: Rows read per chunk.

    Yields:
        ``(SEQN, minutes)`` for each kept participant, in file order.

    Raises:
        ValueError: If a column is missing or the file is not sorted by
            ``SEQN``.
    """
    if path.suffix.lower() == ".csv":
        reader = pd.read_csv(path, chunksize=chunksize)
    else:
        reader = pd.read_sas(path, format="xport", chunksize=chunksize)
    carry: pd.DataFrame | None = None
    last_seqn: int | None = None
    with reader:
        for chunk in reader:
            _require_columns(chunk, _PAXRAW_COLUMNS, path)
            chunk = _clean_sas_zeros(chunk[_PAXRAW_COLUMNS].copy())
            chunk = chunk.dropna(subset=["SEQN"]).astype({"SEQN": "int64"})
            if chunk.empty:
                continue
            seqn = chunk["SEQN"].to_numpy()
            if np.any(np.diff(seqn) < 0) or (
                last_seqn is not None and seqn[0] < last_seqn
            ):
                raise ValueError(f"{path} must be sorted by SEQN")
            last_seqn = int(seqn[-1])
            if carry is not None:
                chunk = pd.concat([carry, chunk], ignore_index=True)
            in_tail = chunk["SEQN"].to_numpy() == last_seqn
            carry = chunk[in_tail]
            yield from _split_participants(chunk[~in_tail], keep)
    if carry is not None:
        yield from _split_participants(carry, keep)


def _split_participants(
    rows: pd.DataFrame, keep: set[int]
) -> Iterator[tuple[int, pd.DataFrame]]:
    """Splits rows sorted by ``SEQN`` into one frame per kept participant.

    Args:
        rows: ``PAXRAW`` rows, sorted by ``SEQN``.
        keep: ``SEQN`` values to yield.

    Yields:
        ``(SEQN, minutes)`` pairs.
    """
    rows = rows[rows["SEQN"].isin(keep)]
    if rows.empty:
        return
    seqn = rows["SEQN"].to_numpy()
    bounds = np.flatnonzero(np.diff(seqn)) + 1
    for start, end in zip([0, *bounds.tolist()], [*bounds.tolist(), len(seqn)]):
        yield int(seqn[start]), rows.iloc[start:end]


def _true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Returns ``(start, end)`` index pairs of each run of True values.

    Args:
        mask: Boolean array.

    Returns:
        Half-open ``(start, end)`` pairs, in order.
    """
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
    return list(zip(edges[0::2].tolist(), edges[1::2].tolist()))


def _choi_nonwear(
    counts: np.ndarray,
    min_minutes: int = 90,
    spike_minutes: int = 2,
    window_minutes: int = 30,
) -> np.ndarray:
    """Flags non-wear minutes with the Choi et al. (2011) algorithm.

    A non-wear period is at least ``min_minutes`` consecutive minutes of zero
    counts. It may contain interruptions of at most ``spike_minutes``
    nonzero minutes in a row, as long as the ``window_minutes`` before and
    after each interruption are all zero. The interruption minutes are part
    of the non-wear period.

    Args:
        counts: Activity counts for consecutive valid minutes.
        min_minutes: Shortest non-wear period, in minutes.
        spike_minutes: Longest allowed interruption, in minutes.
        window_minutes: Zero minutes needed on each side of an interruption.

    Returns:
        Boolean array the same length as ``counts``; True where the monitor
        was not worn.
    """
    counts = np.asarray(counts)
    n = counts.size
    nonwear = np.zeros(n, dtype=bool)
    if n == 0:
        return nonwear
    is_zero = counts == 0
    change = np.flatnonzero(is_zero[1:] != is_zero[:-1]) + 1
    starts = np.concatenate(([0], change))
    ends = np.concatenate((change, [n]))
    lengths = ends - starts
    zero_run = is_zero[starts]

    period_start: int | None = None  # Start of the period being grown.
    period_end = 0
    for i in range(len(starts)):
        if zero_run[i]:
            if period_start is None:
                period_start = int(starts[i])
            period_end = int(ends[i])
            continue
        # A nonzero run either is an allowed interruption or ends the period.
        # Runs alternate, so its neighbours (if any) are zero runs.
        allowed = (
            period_start is not None
            and lengths[i] <= spike_minutes
            and lengths[i - 1] >= window_minutes
            and i + 1 < len(starts)
            and lengths[i + 1] >= window_minutes
        )
        if allowed:
            continue
        if period_start is not None and period_end - period_start >= min_minutes:
            nonwear[period_start:period_end] = True
        period_start = None
    if period_start is not None and period_end - period_start >= min_minutes:
        nonwear[period_start:period_end] = True
    return nonwear


def _minutes_to_epochs(
    minutes: pd.DataFrame, nonwear_min_minutes: int = 90
) -> pd.DataFrame | None:
    """Turns one participant's minute rows into 5-minute epochs.

    Minutes are placed on a regular grid by ``PAXN`` (1 = the first minute of
    the recording), so missing minutes stay missing. Non-wear is detected
    separately on each run of consecutive valid minutes, so an invalid
    stretch can neither start nor extend a non-wear period.

    Args:
        minutes: One participant's ``PAXRAW`` rows.
        nonwear_min_minutes: Shortest zero run counted as non-wear.

    Returns:
        One row per epoch with ``epoch``, ``timestamp``, ``day_of_week``,
        ``hour``, ``activity``, ``wear_minutes`` and ``wear_fraction``, or
        ``None`` if the participant has no valid minute.

    Raises:
        ValueError: If ``PAXN`` is below 1 or repeated.
    """
    minutes = minutes.sort_values("PAXN")
    paxn = minutes["PAXN"].to_numpy().astype(np.int64)
    if paxn[0] < 1 or np.any(np.diff(paxn) == 0):
        raise ValueError(
            f"PAXN must be 1 or more and not repeated (SEQN {minutes['SEQN'].iat[0]})"
        )
    counts_in = minutes["PAXINTEN"].to_numpy(dtype=float)
    valid_in = (
        (minutes["PAXSTAT"].to_numpy() == 1)
        & (minutes["PAXCAL"].to_numpy() == 1)
        & (counts_in >= 0)
        & (counts_in <= _MAX_COUNT)
    )
    if not valid_in.any():
        return None

    n_epochs = math.ceil(int(paxn[-1]) / _EPOCH_MINUTES)
    grid = n_epochs * _EPOCH_MINUTES
    counts = np.zeros(grid)
    valid = np.zeros(grid, dtype=bool)
    counts[paxn - 1] = np.where(valid_in, counts_in, 0.0)
    valid[paxn - 1] = valid_in

    worn = np.zeros(grid, dtype=bool)
    for start, end in _true_runs(valid):
        worn[start:end] = ~_choi_nonwear(counts[start:end], nonwear_min_minutes)

    wear_minutes = worn.reshape(n_epochs, _EPOCH_MINUTES).sum(axis=1)
    worn_counts = (counts * worn).reshape(n_epochs, _EPOCH_MINUTES).sum(axis=1)
    activity = np.divide(
        worn_counts,
        wear_minutes,
        out=np.zeros(n_epochs),
        where=wear_minutes > 0,
    )

    # Minutes from Sunday 00:00 of the anchor week to the minute PAXN == 1.
    first = minutes.iloc[0]
    offset = (
        (int(first["PAXDAY"]) - 1) * 1440
        + int(first["PAXHOUR"]) * 60
        + int(first["PAXMINUT"])
        - (int(paxn[0]) - 1)
    )
    epoch_start = offset + np.arange(n_epochs, dtype=np.int64) * _EPOCH_MINUTES
    return pd.DataFrame(
        {
            "epoch": np.arange(n_epochs, dtype=np.int32),
            "timestamp": _ANCHOR_SUNDAY + pd.to_timedelta(epoch_start, unit="min"),
            "day_of_week": ((epoch_start // 1440) % 7).astype(np.int8),
            "hour": ((epoch_start % 1440) // 60).astype(np.int8),
            "activity": activity.astype(np.float32),
            "wear_minutes": wear_minutes.astype(np.int8),
            "wear_fraction": (wear_minutes / _EPOCH_MINUTES).astype(np.float32),
        }
    )
