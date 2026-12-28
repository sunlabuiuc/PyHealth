"""PyHealth dataset for the PhysioNet/Computing in Cardiology Challenge 2019.

Dataset link:
    https://physionet.org/content/challenge-2019/1.0.0/

Dataset paper: (please cite if you use this dataset)
    Matthew A. Reyna, Christopher S. Josef, Russell Jeter, Supreeth P.
    Shashikumar, M. Brandon Westover, Shamim Nemati, Gari D. Clifford, and
    Ashish Sharma. "Early Prediction of Sepsis from Clinical Data: The
    PhysioNet/Computing in Cardiology Challenge 2019." Critical Care Medicine
    48(2) (2020): 210-217.

Description:
    40,336 ICU stays from two hospitals (Hospital A: 20,336; Hospital B:
    20,000), totaling 1,552,210 hourly rows (7.3% septic patients, 1.8%
    positive hours). Each record is a pipe-separated wide table with 8 vital
    signs, 26 laboratory measurements, 5 admission/static descriptors, elapsed
    ICU hour (``ICULOS``), and hourly ``SepsisLabel`` (set to 1 starting 6
    hours before clinical onset).
"""

from __future__ import annotations

import concurrent.futures
import csv
import logging
import math
import os
import re
import time
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime, timedelta
from pathlib import Path

from pyhealth.utils import download_file

from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

PHYSIONET2019_URL = "https://physionet.org/files/challenge-2019/1.0.0/"
PHYSIONET2019_SETS: tuple[str, ...] = ("A", "B")

EVENTS_CSV = "physionet2019-pyhealth-events.csv"
LABELS_CSV = "physionet2019-pyhealth-labels.csv"
PATIENTS_CSV = "physionet2019-pyhealth-patients.csv"

# Records have elapsed ICU hours, not dates; place them after this naive origin.
TIME_ORIGIN = datetime.fromisoformat("2019-01-01")
_TIME_FORMAT = "%Y-%m-%d %H:%M:%S"

VITAL_VARIABLES: tuple[str, ...] = (
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
)
"""Eight hourly vital-sign columns."""

LAB_VARIABLES: tuple[str, ...] = (
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
)
"""Twenty-six intermittently measured laboratory columns."""

DYNAMIC_VARIABLES: tuple[str, ...] = VITAL_VARIABLES + LAB_VARIABLES
"""All 34 hourly dynamic clinical variables (vitals + labs)."""

STATIC_VARIABLES: tuple[str, ...] = (
    "Age",
    "Gender",
    "Unit1",
    "Unit2",
    "HospAdmTime",
)
"""Five patient-level static descriptors repeated across hourly rows."""


def _fetch_atomic(
    url: str, dest: Path, retries: int = 3, timeout: float = 60.0
) -> None:
    if dest.exists():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            download_file(url, str(tmp), timeout=timeout)
            os.replace(tmp, dest)
            return
        except OSError:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def download_physionet2019(
    root: str | Path,
    sets: Sequence[str] = PHYSIONET2019_SETS,
    retries: int = 3,
    timeout: float = 60.0,
    max_workers: int = 8,
    base_url: str = PHYSIONET2019_URL,
    fetcher: Callable[[str, Path], None] | None = None,
) -> None:
    """Downloads PhysioNet 2019 ``.psv`` stay files into ``root``.

    Reads the HTML file listing of ``training/training_setA/`` and
    ``training/training_setB/`` to enumerate every ``p*.psv`` file for the
    requested hospital ``sets``, skips files already present, and writes
    each new file atomically. Each listing is kept in ``root`` as
    ``training_setA_index.html`` or ``training_setB_index.html``, so later
    calls do not request it again.

    Args:
        root: Directory to download into; ``training_setA/`` and/or
            ``training_setB/`` are created directly under ``root``.
        sets: Hospital sets to download (default ``("A", "B")``).
        retries: Retry attempts per file when using the default fetcher.
        timeout: Per-request socket timeout in seconds (default ``60.0``).
        max_workers: Concurrent download threads (default ``8``).
        base_url: Base URL whose ``training/`` set directories serve HTML
            file listings, as physionet.org does.
        fetcher: Optional ``(url, dest) -> None`` callable used in place of
            the built-in HTTP downloader (handy for offline tests).

    Examples:
        >>> download_physionet2019("data/physionet2019")  # doctest: +SKIP
    """
    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)
    selected_sets = _normalize_sets(sets)
    base = base_url.rstrip("/") + "/"

    def _run_fetch(url: str, dest: Path) -> None:
        if dest.exists():
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        if fetcher is not None:
            tmp = dest.with_name(dest.name + ".part")
            try:
                fetcher(url, tmp)
                os.replace(tmp, dest)
            finally:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
        else:
            _fetch_atomic(url, dest, retries=retries, timeout=timeout)

    # The top-level SHA256SUMS.txt no longer names the training records, and
    # no checksum file exists under training/, so the HTML directory listing
    # is the only complete index of record names. Record numbers have gaps,
    # so the names cannot be generated from a range instead.
    link_re = re.compile(r'href="(p\d+\.psv)"')
    tasks: list[tuple[str, Path]] = []
    for s in selected_sets:
        set_dir = f"training_set{s}"
        set_url = f"{base}training/{set_dir}/"
        listing_path = root_path / f"{set_dir}_index.html"
        _run_fetch(set_url, listing_path)
        names = link_re.findall(listing_path.read_text(encoding="utf-8"))
        if not names:
            # Fail loudly, because a file list that named no records once let
            # this function return having downloaded nothing. The cached copy
            # is removed so that the next call requests the listing again.
            listing_path.unlink()
            raise RuntimeError(f"The listing at {set_url} names no .psv records.")
        for name in names:
            dest = root_path / set_dir / name
            if not dest.exists():
                tasks.append((set_url + name, dest))

    if not tasks:
        return

    logger.info("Downloading %d PhysioNet 2019 files into %s", len(tasks), root_path)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run_fetch, url, dest) for url, dest in tasks]
        for fut in concurrent.futures.as_completed(futures):
            fut.result()


def _to_snake_case(name: str) -> str:
    s1 = re.sub(r"(.)([A-Z][a-z]+)", r"\1_\2", name)
    return re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", s1).lower()


def _parse_float(raw: str) -> float:
    text = raw.strip()
    if not text:
        return float("nan")
    return float(text)


def parse_wide_hourly_record(
    path: str | Path,
    *,
    patient_id: str | None = None,
    time_col: str = "ICULOS",
    static_cols: Sequence[str] = STATIC_VARIABLES,
    dynamic_cols: Sequence[str] = DYNAMIC_VARIABLES,
    label_col: str | None = "SepsisLabel",
    sep: str = "|",
) -> tuple[dict[str, object], list[tuple[int, str, float]], list[tuple[int, int]]]:
    """Parses one wide-format hourly clinical record into long observations.

    Preserves informative missingness (MNAR) by emitting only observed
    non-NaN dynamic measurements while keeping every hourly row in
    ``hourly_labels``—including hours where all dynamic measurements are NaN.

    Args:
        path: Path to a delimited wide-format record (e.g. ``p000001.psv``).
        patient_id: Optional patient identifier. Defaults to ``Path(path).stem``.
        time_col: Column holding integer elapsed hours (default ``"ICULOS"``).
        static_cols: Columns holding patient-level static descriptors.
        dynamic_cols: Columns holding hourly vital/laboratory measurements.
        label_col: Optional column holding per-hour integer labels. Pass
            ``None`` for unlabeled records.
        sep: Field delimiter (default ``"|"``).

    Returns:
        ``(patient_info, observations, hourly_labels)`` where ``observations``
        is a list of ``(hour, parameter, value)`` tuples for non-NaN dynamic
        values and ``hourly_labels`` is a list of ``(hour, label)`` tuples.

    Examples:
        >>> info, obs, labels = parse_wide_hourly_record(
        ...     "training_setA/p000001.psv"
        ... )  # doctest: +SKIP
        >>> info["patient_id"]  # doctest: +SKIP
        'p000001'
    """
    record_path = Path(path)
    pid = patient_id if patient_id is not None else record_path.stem

    static_keys = [(col, _to_snake_case(col)) for col in static_cols]
    static_vals: dict[str, float] = {key: float("nan") for _, key in static_keys}
    observations: list[tuple[int, str, float]] = []
    hourly_labels: list[tuple[int, int]] = []
    num_hours = 0
    first_sepsis_hour: int | None = None

    with record_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle, delimiter=sep)
        header = next(reader, None)
        if not header:
            raise ValueError(f"{record_path} is empty")
        col_idx = {name: i for i, name in enumerate(header)}

        required = [time_col, *static_cols, *dynamic_cols]
        if label_col is not None:
            required.append(label_col)
        missing_cols = [c for c in required if c not in col_idx]
        if missing_cols:
            raise ValueError(f"{record_path} missing columns: {missing_cols}")

        time_i = col_idx[time_col]
        label_i = col_idx[label_col] if label_col is not None else None
        static_indices = [(col_idx[col], key) for col, key in static_keys]
        dynamic_indices = [(col_idx[col], col) for col in dynamic_cols]

        for row in reader:
            if not row:
                continue
            num_hours += 1
            hour = int(float(row[time_i]))

            for idx, key in static_indices:
                if math.isnan(static_vals[key]):
                    val = _parse_float(row[idx])
                    if not math.isnan(val):
                        static_vals[key] = val

            for idx, col_name in dynamic_indices:
                val = _parse_float(row[idx])
                if not math.isnan(val):
                    observations.append((hour, col_name, val))

            if label_i is not None:
                lbl = int(float(row[label_i]))
                hourly_labels.append((hour, lbl))
                if lbl == 1 and first_sepsis_hour is None:
                    first_sepsis_hour = hour

    if num_hours == 0:
        raise ValueError(f"{record_path} has no data rows")

    patient_info: dict[str, object] = {
        "patient_id": pid,
        **static_vals,
        "num_hours": num_hours,
    }
    if label_col is not None:
        patient_info["sepsis"] = 1 if first_sepsis_hour is not None else 0
        patient_info["first_sepsis_hour"] = (
            float(first_sepsis_hour) if first_sepsis_hour is not None else float("nan")
        )

    return patient_info, observations, hourly_labels


def _csv_val(val: object) -> object:
    if isinstance(val, float) and math.isnan(val):
        return ""
    return val


def _find_set_folder(root: Path, hospital: str) -> Path | None:
    for candidate in (
        root / f"training_set{hospital}",
        root / "training" / f"training_set{hospital}",
    ):
        if candidate.is_dir():
            return candidate
    return None


def _normalize_sets(sets: Iterable[str]) -> tuple[str, ...]:
    normalized = tuple(s.upper() for s in sets)
    invalid = [s for s in normalized if s not in PHYSIONET2019_SETS]
    if invalid:
        raise ValueError(
            f"Unknown PhysioNet 2019 set(s): {invalid}; expected subset of "
            f"{PHYSIONET2019_SETS}"
        )
    return normalized


def prepare_physionet2019(
    root: str | Path,
    sets: Iterable[str] = PHYSIONET2019_SETS,
) -> None:
    """Streams raw ``.psv`` stays into the three PyHealth CSV tables.

    Reads every ``training_setA/*.psv`` and ``training_setB/*.psv`` file under
    ``root`` and atomically writes three tables into ``root``:

    - :data:`EVENTS_CSV`: non-NaN hourly vital and laboratory observations only.
    - :data:`LABELS_CSV`: one row per patient-hour with ``sepsis_label``,
      preserving hours where all dynamic measurements are NaN.
    - :data:`PATIENTS_CSV`: one row per ICU stay with static descriptors,
      ``hospital`` (``"A"`` or ``"B"``), ``num_hours``, ``sepsis``, and
      ``first_sepsis_hour``.

    Args:
        root: Directory containing ``training_setA/`` and/or ``training_setB/``
            (or a ``training/`` subfolder holding them).
        sets: Hospital sets to include (default ``("A", "B")``). Missing sets
            are skipped with a warning.

    Examples:
        >>> prepare_physionet2019("data/physionet2019")  # doctest: +SKIP
    """
    root_path = Path(root)
    selected_sets = _normalize_sets(sets)

    events_dest = root_path / EVENTS_CSV
    labels_dest = root_path / LABELS_CSV
    patients_dest = root_path / PATIENTS_CSV
    events_tmp = events_dest.with_name(events_dest.name + ".tmp")
    labels_tmp = labels_dest.with_name(labels_dest.name + ".tmp")
    patients_tmp = patients_dest.with_name(patients_dest.name + ".tmp")

    patient_fields = [
        "patient_id",
        "hospital",
        *[_to_snake_case(c) for c in STATIC_VARIABLES],
        "num_hours",
        "sepsis",
        "first_sepsis_hour",
    ]
    time_cache: dict[int, str] = {}

    def _hour_stamp(hour: int) -> str:
        stamp = time_cache.get(hour)
        if stamp is None:
            stamp = (TIME_ORIGIN + timedelta(hours=hour)).strftime(_TIME_FORMAT)
            time_cache[hour] = stamp
        return stamp

    patient_count = 0
    try:
        with (
            events_tmp.open("w", encoding="utf-8", newline="") as ef,
            labels_tmp.open("w", encoding="utf-8", newline="") as lf,
            patients_tmp.open("w", encoding="utf-8", newline="") as pf,
        ):
            ew = csv.writer(ef)
            lw = csv.writer(lf)
            pw = csv.writer(pf)

            ew.writerow(["patient_id", "time", "hour", "parameter", "value"])
            lw.writerow(["patient_id", "time", "hour", "sepsis_label"])
            pw.writerow(patient_fields)

            for hospital in selected_sets:
                folder = _find_set_folder(root_path, hospital)
                if folder is None:
                    logger.warning(
                        "training_set%s not found in %s; skipping",
                        hospital,
                        root_path,
                    )
                    continue
                for psv_path in sorted(folder.glob("*.psv")):
                    info, obs, labels = parse_wide_hourly_record(psv_path)
                    pid = info["patient_id"]
                    info["hospital"] = hospital
                    pw.writerow([_csv_val(info[f]) for f in patient_fields])
                    for hour, param, val in obs:
                        ew.writerow([pid, _hour_stamp(hour), hour, param, val])
                    for hour, lbl in labels:
                        lw.writerow([pid, _hour_stamp(hour), hour, lbl])
                    patient_count += 1

        if patient_count == 0:
            raise FileNotFoundError(
                f"No training_setA/ or training_setB/ .psv files found in "
                f"{root_path}; download them with download_physionet2019 or "
                "PhysioNet2019Dataset(download=True)."
            )

        os.replace(events_tmp, events_dest)
        os.replace(labels_tmp, labels_dest)
        os.replace(patients_tmp, patients_dest)
    finally:
        for tmp in (events_tmp, labels_tmp, patients_tmp):
            if tmp.exists():
                tmp.unlink(missing_ok=True)


class PhysioNet2019Dataset(BaseDataset):
    """The PhysioNet/CinC Challenge 2019 ICU sepsis dataset.

    Three tables are built once from the raw ``.psv`` stay files and written
    into ``root``:

    - ``events`` (:data:`EVENTS_CSV`): non-NaN hourly vital-sign and
      laboratory observations (``hour``, ``parameter``, ``value``). Raw
      missing values are intentionally not imputed at the dataset layer so
      downstream tasks can exploit informative missingness (MNAR).
    - ``labels`` (:data:`LABELS_CSV`): one row per patient-hour
      (``hour``, ``sepsis_label``), preserving hours where all 34 dynamic
      variables are NaN.
    - ``patients`` (:data:`PATIENTS_CSV`): one row per ICU stay holding
      ``hospital`` (``"A"`` or ``"B"``), static descriptors (``age``,
      ``gender``, ``unit1``, ``unit2``, ``hosp_adm_time``), ``num_hours``,
      ``sepsis``, and ``first_sepsis_hour``.

    Data caveats documented for downstream tasks:
        - Strong hospital shift between A (8.8% sepsis) and B (5.7% sepsis):
          ``EtCO2`` is 100% missing in Hospital A, while ``HCO3`` and
          ``BaseExcess`` are >97% missing in Hospital B.
        - Raw clinical values are preserved faithfully; some stays contain
          ``FiO2`` unit mixes (0-1 vs percent/outliers) or Fahrenheit/Celsius
          ``Temp`` mixes, and 21.8% of stays start at ``ICULOS > 1``.

    Getting the data:
        - Source: https://physionet.org/content/challenge-2019/1.0.0/
        - Access: open access (CC BY 4.0), no credentials required.
        - Download: pass ``download=True``, or fetch with
          ``wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/training/``.
        - ``root``: directory containing ``training_setA/`` and/or
          ``training_setB/`` (or a ``training/`` subfolder holding them).

    Args:
        root: Directory containing raw ``training_setA/`` and
            ``training_setB/`` folders, or where to download them.
        tables: Tables to load. Defaults to ``["events", "labels", "patients"]``.
        download: Download the open-access ``.psv`` files into ``root`` if
            missing.
        sets: Hospital sets to include (default ``("A", "B")``). Changing
            ``sets`` after the CSV tables are built requires deleting the
            generated CSV files so they are rebuilt.
        dataset_name: Name of the dataset. Defaults to ``"physionet2019"``.
        config_path: Path to a YAML config. Defaults to the bundled one.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`
            (e.g. ``cache_dir``, ``dev``).

    Examples:
        >>> from pyhealth.datasets import PhysioNet2019Dataset
        >>> dataset = PhysioNet2019Dataset(
        ...     root="data/physionet2019"
        ... )  # doctest: +SKIP
        >>> dataset.stats()  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        download: bool = False,
        sets: Sequence[str] = PHYSIONET2019_SETS,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        root_path = Path(root)
        selected_sets = _normalize_sets(sets)
        if download:
            download_physionet2019(root_path, sets=selected_sets)
        if not all(
            (root_path / csv_name).exists()
            for csv_name in (EVENTS_CSV, LABELS_CSV, PATIENTS_CSV)
        ):
            logger.info("Building the PhysioNet 2019 tables in %s", root_path)
            prepare_physionet2019(root_path, sets=selected_sets)
        if config_path is None:
            config_path = str(
                Path(__file__).parent / "configs" / "physionet2019.yaml"
            )
        super().__init__(
            root=str(root_path),
            tables=tables or ["events", "labels", "patients"],
            dataset_name=dataset_name or "physionet2019",
            config_path=config_path,
            **kwargs,
        )
