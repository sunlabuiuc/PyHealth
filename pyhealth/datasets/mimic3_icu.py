"""MIMIC-III ICU time-series dataset with ITEMID filtering at load time.

Contributors: Taz Vongpatarakul (NetID: nv21), Gus Suksathien (NetID: ys60)

Paper: Oh, J., Wang, J., Tang, S., Sjoding, M. W. and Wiens, J. (2019).
    "Relaxed Parameter Sharing: Effectively Modeling Time-Varying Relationships
    in Clinical Time-Series." Proceedings of the 4th Machine Learning for
    Healthcare Conference, PMLR 106:27-52.
Paper link: https://proceedings.mlr.press/v106/oh19a.html

Description:
    A MIMIC-III loader for hourly ICU time-series tasks, such as the ARF, shock
    and mortality tasks of Oh et al. (2019). It reads the ICU stays (with the
    ward and care unit fields the MIMIC-III benchmark cohort needs) and the
    charted, laboratory, infusion and procedure events, keeping only the
    ITEMIDs a task reads as each table is loaded. CHARTEVENTS has 330 million
    rows in MIMIC-III v1.4, of which the benchmark's 17 variables and the ARF
    and shock items are a small part, so filtering while loading keeps the
    cached event table small. Also provides :class:`MIMIC3BenchmarkSplit`, the
    patient-level split of the MIMIC-III benchmark (Harutyunyan et al., 2019).
"""

import csv
import hashlib
import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Any, ClassVar

import narwhals as nw
import numpy as np

from pyhealth.datasets.base_dataset import BaseDataset, is_url
from pyhealth.datasets.configs import DatasetConfig, load_yaml_config
from pyhealth.datasets.splitter import Split

from ..tasks.icu_outcome_prediction_mimic3 import (
    BENCHMARK_ITEMIDS,
    ICUOutcomePredictionMIMIC3,
)

logger = logging.getLogger(__name__)

ItemIds = Mapping[str, Iterable[int | str]]


def _normalize_itemids(itemids: ItemIds | None) -> dict[str, tuple[str, ...]] | None:
    """Sorted ITEMID strings per table, or ``None`` for no filtering."""
    if itemids is None:
        return None
    if not isinstance(itemids, Mapping):
        raise TypeError(
            "itemids must map table names to ITEMIDs, e.g. "
            "{'chartevents': [211, 220045]}, or be None."
        )
    unknown = sorted(set(itemids) - set(MIMIC3ICUDataset.FILTERABLE_TABLES))
    if unknown:
        raise ValueError(
            f"itemids has unknown tables {unknown}; filterable tables are "
            f"{list(MIMIC3ICUDataset.FILTERABLE_TABLES)}."
        )
    normalized = {}
    for table, ids in itemids.items():
        try:
            values = sorted({int(str(i).strip()) for i in ids})
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"itemids[{table!r}] must hold integers: {error}"
            ) from None
        if not values:
            raise ValueError(
                f"itemids[{table!r}] is empty, which would drop every row of the "
                "table; remove the table from `tables` instead."
            )
        normalized[table] = tuple(str(i) for i in values)
    return dict(sorted(normalized.items()))


def _validate_source(root: str, tables: Sequence[str], config: DatasetConfig) -> None:
    """Checks the tables and, for a local ``root``, that their files exist.

    Raises:
        ValueError: If a table is not defined in the config.
        FileNotFoundError: If ``root`` or a table's file does not exist.
    """
    unknown = [t for t in tables if t not in config.tables]
    if unknown:
        raise ValueError(
            f"Unknown tables {unknown} for MIMIC3ICUDataset; available: "
            f"{sorted(config.tables)}."
        )
    if is_url(str(root)):
        return
    folder = Path(root).expanduser()
    if not folder.is_dir():
        raise FileNotFoundError(
            f"MIMIC-III root folder not found: {folder}. Point `root` to the "
            "folder with PATIENTS.csv(.gz), ICUSTAYS.csv(.gz), ... (the open "
            "demo is at https://physionet.org/content/mimiciii-demo/1.4/)."
        )
    missing = []
    for table in tables:
        file_path = config.tables[table].file_path
        twin = file_path.removesuffix(".gz")
        candidates = {file_path, twin, f"{twin}.gz"}
        if not any((folder / name).is_file() for name in candidates):
            missing.append(f"{table} ({twin}[.gz])")
    if missing:
        raise FileNotFoundError(f"Missing MIMIC-III files in {folder}: {missing}.")


class MIMIC3ICUDataset(BaseDataset):
    """MIMIC-III ICU stays with charted, lab, infusion and procedure events.

    A MIMIC-III v1.4 loader for hourly ICU time-series tasks. Compared with
    :class:`~pyhealth.datasets.MIMIC3Dataset`, it

    - always loads ``patients``, ``admissions`` and ``icustays``, with the ICU
      stay fields of the MIMIC-III benchmark cohort (``first_wardid``,
      ``last_wardid``, ``los``),
    - loads ``chartevents``, ``labevents``, ``inputevents_mv`` and
      ``procedureevents_mv`` by default, with ``chartevents/error``,
    - keeps only the ITEMIDs in ``itemids`` while loading each event table
      (by default those of
      :class:`~pyhealth.tasks.ICUOutcomePredictionMIMIC3`: the 17 variables of
      the MIMIC-III benchmark and the ARF and shock items), so CHARTEVENTS
      (330M rows in MIMIC-III v1.4) is cached with only the rows the task
      reads (17% of them on the MIMIC-III demo), and
    - can drop the charted values that MetaVision marks as errors.

    The ITEMID filter and ``drop_error_rows`` are part of the dataset name
    (unless both are the defaults), so datasets with different filters never
    share a cache.

    Getting the data:
        - Source: https://physionet.org/content/mimiciii/1.4/ (Johnson et al.,
          "MIMIC-III, a freely accessible critical care database", Scientific
          Data 3, 160035, 2016).
        - Access: credentialed. Create a PhysioNet account, complete
          credentialing and the CITI "Data or Specimens Only Research" course,
          then sign the data use agreement on the dataset page.
        - ``root``: the folder holding ``PATIENTS.csv.gz``,
          ``ADMISSIONS.csv.gz``, ``ICUSTAYS.csv.gz``, ``CHARTEVENTS.csv.gz``,
          and so on (``.csv`` files also work).
        - No access yet? The open 100-patient demo works with this class:
          https://physionet.org/content/mimiciii-demo/1.4/

    Args:
        root: Folder with the MIMIC-III CSV files.
        tables: Event tables to load in addition to ``patients``,
            ``admissions`` and ``icustays``. Defaults to ``chartevents``,
            ``labevents``, ``inputevents_mv`` and ``procedureevents_mv``.
        itemids: ITEMIDs to keep per event table (any of
            :attr:`FILTERABLE_TABLES`); tables not listed are loaded whole.
            Defaults to :data:`~pyhealth.tasks.BENCHMARK_ITEMIDS`. ``None``
            loads every row.
        drop_error_rows: Drop ``chartevents`` rows with ``ERROR = 1``. Default
            False, as in the MIMIC-III benchmark.
        dataset_name: Name of the dataset. Defaults to ``"mimic3_icu"``.
        config_path: YAML config. Defaults to ``configs/mimic3_icu.yaml``.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`
            (``cache_dir``, ``num_workers``, ``dev``).

    Raises:
        FileNotFoundError: If ``root`` or a table's file does not exist.
        ValueError: If a table is unknown or ``itemids`` is invalid.

    Examples:
        >>> from pyhealth.datasets import MIMIC3ICUDataset
        >>> from pyhealth.tasks import ICUOutcomePredictionMIMIC3
        >>> dataset = MIMIC3ICUDataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iii-clinical-database-demo-1.4",
        ...     cache_dir="/path/to/cache",
        ... )
        >>> dataset.stats()  # doctest: +SKIP
        >>> samples = dataset.set_task(  # doctest: +SKIP
        ...     ICUOutcomePredictionMIMIC3(outcome="mortality")
        ... )
        >>> MIMIC3ICUDataset.DEFAULT_TABLES
        ('chartevents', 'labevents', 'inputevents_mv', 'procedureevents_mv')
    """

    BASE_TABLES: ClassVar[tuple[str, ...]] = ("patients", "admissions", "icustays")
    DEFAULT_TABLES: ClassVar[tuple[str, ...]] = (
        "chartevents",
        "labevents",
        "inputevents_mv",
        "procedureevents_mv",
    )
    FILTERABLE_TABLES: ClassVar[tuple[str, ...]] = DEFAULT_TABLES
    DEFAULT_NAME: ClassVar[str] = "mimic3_icu"

    def __init__(
        self,
        root: str,
        tables: Sequence[str] | None = None,
        itemids: ItemIds | None = BENCHMARK_ITEMIDS,
        drop_error_rows: bool = False,
        dataset_name: str | None = None,
        config_path: str | Path | None = None,
        **kwargs: Any,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "mimic3_icu.yaml"
        if isinstance(tables, str):
            raise TypeError(f"tables must be a list of table names, got {tables!r}.")
        extra = list(self.DEFAULT_TABLES if tables is None else tables)
        tables = list(dict.fromkeys([*self.BASE_TABLES, *(t.lower() for t in extra)]))

        self.itemids = _normalize_itemids(itemids)
        self.drop_error_rows = bool(drop_error_rows)
        name = dataset_name or self.DEFAULT_NAME
        fingerprint = self._filter_fingerprint()
        if fingerprint:
            name = f"{name}-{fingerprint}"

        # Validate before BaseDataset creates a cache folder for the dataset.
        _validate_source(root, tables, load_yaml_config(str(config_path)))
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=name,
            config_path=str(config_path),
            **kwargs,
        )

    def _filter_fingerprint(self) -> str:
        """Short tag for a non-default ITEMID filter (empty for the default)."""
        default = _normalize_itemids(BENCHMARK_ITEMIDS)
        parts = []
        if self.itemids is None:
            parts.append("all-items")
        elif self.itemids != default:
            text = json.dumps(self.itemids, sort_keys=True)
            parts.append("items-" + hashlib.sha256(text.encode()).hexdigest()[:8])
        if self.drop_error_rows:
            parts.append("no-errors")
        return "-".join(parts)

    # ------------------------------------------------------------------
    # Table hooks, called by BaseDataset.load_table()
    # ------------------------------------------------------------------
    def _keep_itemids(self, table: str, df: nw.LazyFrame) -> nw.LazyFrame:
        """Keeps the rows of ``table`` whose ITEMID is in the filter."""
        if self.itemids is None or table not in self.itemids:
            return df
        if "itemid" not in df.columns:
            raise ValueError(f"Table {table} has no ITEMID column to filter on.")
        keep = list(self.itemids[table])
        return df.filter(nw.col("itemid").cast(nw.String).str.strip_chars().is_in(keep))

    def preprocess_chartevents(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Filters CHARTEVENTS by ITEMID and, optionally, drops error rows.

        Called by :meth:`~pyhealth.datasets.BaseDataset.load_table` before the
        table is cached.

        Args:
            df: The CHARTEVENTS table (lower-case column names).

        Returns:
            nw.LazyFrame: The filtered table.
        """
        df = self._keep_itemids("chartevents", df)
        if self.drop_error_rows and "error" in df.columns:
            error = nw.col("error").cast(nw.String).fill_null("0").str.strip_chars()
            df = df.filter(~error.is_in(["1", "1.0"]))
        return df

    def preprocess_labevents(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Filters LABEVENTS by ITEMID.

        Args:
            df: The LABEVENTS table (lower-case column names).

        Returns:
            nw.LazyFrame: The filtered table.
        """
        return self._keep_itemids("labevents", df)

    def preprocess_inputevents_mv(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Filters INPUTEVENTS_MV by ITEMID.

        Args:
            df: The INPUTEVENTS_MV table (lower-case column names).

        Returns:
            nw.LazyFrame: The filtered table.
        """
        return self._keep_itemids("inputevents_mv", df)

    def preprocess_procedureevents_mv(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Filters PROCEDUREEVENTS_MV by ITEMID.

        Args:
            df: The PROCEDUREEVENTS_MV table (lower-case column names).

        Returns:
            nw.LazyFrame: The filtered table.
        """
        return self._keep_itemids("procedureevents_mv", df)

    @property
    def default_task(self) -> ICUOutcomePredictionMIMIC3:
        """In-hospital mortality from the first 48 ICU hours (Oh et al., 2019).

        Returns:
            ICUOutcomePredictionMIMIC3: The task with ``outcome="mortality"``.
        """
        return ICUOutcomePredictionMIMIC3(outcome="mortality")


@dataclass(frozen=True)
class MIMIC3BenchmarkSplit(Split):
    """The patient split of the MIMIC-III benchmark: train, validation, test.

    Oh et al. (2019) follow the split of the MIMIC-III benchmark (Harutyunyan
    et al., "Multitask learning and benchmarking with clinical time series
    data", Scientific Data 6, 96, 2019,
    https://github.com/YerevaNN/mimic3-benchmarks), which assigns every
    patient to the test set or not (``testset.csv``) and every other patient
    to validation or training (``valset.csv``). Pass it to
    ``dataset.set_task(task, split=...)`` to fit the processors on the
    training patients only.

    Args:
        test_patients: Subject IDs of the test part.
        val_patients: Subject IDs of the validation part.
        unlisted: Where patients in neither list go: ``"train"`` (default) or
            ``"drop"``.

    Raises:
        ValueError: If a patient is in both lists or ``unlisted`` is invalid.

    Examples:
        >>> from pyhealth.datasets import MIMIC3BenchmarkSplit
        >>> split = MIMIC3BenchmarkSplit(test_patients=["3"], val_patients=["2"])
        >>> train, val, test = split.split_indices(
        ...     {"1": [0, 1], "2": [2], "3": [3], "4": [4]}
        ... )
        >>> train.tolist(), val.tolist(), test.tolist()
        ([0, 1, 4], [2], [3])
    """

    test_patients: Sequence[str]
    val_patients: Sequence[str] = ()
    unlisted: str = "train"

    def __post_init__(self) -> None:
        """Stores the subject IDs sorted, as strings, for a stable cache key."""
        test = tuple(sorted({str(p).strip() for p in self.test_patients}))
        val = tuple(sorted({str(p).strip() for p in self.val_patients}))
        overlap = sorted(set(test) & set(val))
        if overlap:
            raise ValueError(
                f"Patients in both the test and validation lists: {overlap[:10]}."
            )
        if self.unlisted not in ("train", "drop"):
            raise ValueError(
                f"unlisted must be 'train' or 'drop', got {self.unlisted!r}."
            )
        object.__setattr__(self, "test_patients", test)
        object.__setattr__(self, "val_patients", val)

    @classmethod
    def from_csv(
        cls,
        testset_csv: str | Path,
        valset_csv: str | Path | None = None,
        unlisted: str = "train",
    ) -> "MIMIC3BenchmarkSplit":
        """Reads the benchmark's ``testset.csv`` and ``valset.csv``.

        Both files have one ``SUBJECT_ID,FLAG`` row per patient (no header),
        with ``FLAG`` 1 for the test (``testset.csv``) or validation
        (``valset.csv``) part. They are in the benchmark repository at
        ``mimic3benchmark/resources/testset.csv`` and
        ``mimic3models/resources/valset.csv``.

        Args:
            testset_csv: Path to ``testset.csv``.
            valset_csv: Path to ``valset.csv``; without it there is no
                validation part (it is empty).
            unlisted: See the class arguments.

        Returns:
            MIMIC3BenchmarkSplit: The split.

        Raises:
            FileNotFoundError: If a file does not exist.
            ValueError: If a row is malformed.

        Examples:
            >>> split = MIMIC3BenchmarkSplit.from_csv(  # doctest: +SKIP
            ...     "mimic3benchmark/resources/testset.csv",
            ...     "mimic3models/resources/valset.csv",
            ... )
        """
        test = _flagged_subjects(Path(testset_csv))
        val = _flagged_subjects(Path(valset_csv)) if valset_csv else []
        return cls(test_patients=test, val_patients=val, unlisted=unlisted)

    def to_dict(self) -> dict:
        """JSON description used in the processed-sample cache key.

        Returns:
            dict: ``{"kind": "mimic3_benchmark", "test_patients": [...],
            "val_patients": [...], "unlisted": ...}``.
        """
        return {
            "kind": "mimic3_benchmark",
            "test_patients": list(self.test_patients),
            "val_patients": list(self.val_patients),
            "unlisted": self.unlisted,
        }

    def split_indices(
        self, patient_to_index: Mapping[str, Sequence[int]]
    ) -> list[np.ndarray]:
        """Returns the sample indices of the train, validation and test parts.

        Args:
            patient_to_index: Subject ID to the indices of its samples.

        Returns:
            list[np.ndarray]: Three sorted ``int64`` arrays (train,
            validation, test). Each patient's samples land in one part, or in
            none if unlisted and ``unlisted="drop"``.
        """
        test, val = set(self.test_patients), set(self.val_patients)
        parts: tuple[list, list, list] = ([], [], [])
        dropped = 0
        for patient in sorted(patient_to_index, key=str):
            key = str(patient).strip()
            if key in test:
                parts[2].append(patient)
            elif key in val:
                parts[1].append(patient)
            elif self.unlisted == "train" or not (test or val):
                parts[0].append(patient)
            else:
                dropped += 1
        if dropped:
            logger.info(f"MIMIC3BenchmarkSplit: dropped {dropped} unlisted patients.")
        result = []
        for part in parts:
            indices = np.fromiter(
                chain.from_iterable(patient_to_index[p] for p in part), dtype=np.int64
            )
            indices.sort()
            result.append(indices)
        return result


def _flagged_subjects(path: Path) -> list[str]:
    """Subject IDs with FLAG 1 in a benchmark ``SUBJECT_ID,FLAG`` file."""
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    subjects = []
    with path.open(newline="") as handle:
        for line_number, row in enumerate(csv.reader(handle), start=1):
            if not row or not "".join(row).strip():
                continue
            if len(row) < 2:
                raise ValueError(f"{path}:{line_number}: expected SUBJECT_ID,FLAG.")
            subject, flag = row[0].strip(), row[1].strip()
            if not subject.isdigit():
                if line_number == 1:  # header
                    continue
                raise ValueError(f"{path}:{line_number}: bad subject ID {subject!r}.")
            if flag in ("1", "1.0", "True", "true"):
                subjects.append(subject)
    return subjects
