"""MGUS2 cohort: monoclonal gammopathy patients followed to progression or death.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import csv
from pathlib import Path
from typing import Any

from ..tasks.competing_risks_mgus2 import MGUS2_FEATURE_SETS
from .base_dataset import BaseDataset
from .configs.config import TableConfig, load_yaml_config

_SOURCE_URL = "https://vincentarelbundock.github.io/Rdatasets/csv/survival/mgus2.csv"
_TABLE = "mgus2"
_ID_COLUMN = "id"
_OUTCOME_COLUMNS = ("ptime", "pstat", "futime", "death")
_EMPTY_IDS = frozenset({"", "na", "nan"})


def _read_table_config(config_path: str) -> TableConfig:
    """Load a YAML config and check that it describes the MGUS2 table.

    Args:
        config_path: Path to the YAML config.

    Returns:
        The config entry of the mgus2 table.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the mgus2 table is absent, is not keyed by ``id``, has
            a timestamp or a join, lacks a column the task reads, or points
            outside ``root``.
    """
    table = load_yaml_config(config_path).tables.get(_TABLE)
    if table is None:
        raise ValueError(f"{config_path} has no {_TABLE} table")
    if table.patient_id != _ID_COLUMN or table.timestamp is not None or table.join:
        raise ValueError(
            f"The {_TABLE} table must use {_ID_COLUMN} as patient_id, "
            "with no timestamp and no join"
        )
    required = {*MGUS2_FEATURE_SETS["all"], *_OUTCOME_COLUMNS}
    absent = sorted(required.difference(table.attributes))
    if absent:
        raise ValueError(f"The {_TABLE} table config lacks attributes: {absent}")
    relative = Path(table.file_path)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"file_path must stay inside root, got {table.file_path}")
    return table


def _check_source_file(path: Path, table: TableConfig) -> None:
    """Check the header and the patient identifiers of the source CSV.

    Column names are compared in lower case because BaseDataset lowercases
    them when it loads a table. A blank line counts as a row without an
    identifier.

    Args:
        path: Location of the CSV.
        table: The config entry of the mgus2 table.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If a configured column is absent, a column name occurs
            twice, a row has no identifier, or an identifier occurs twice.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download mgus2.csv from {_SOURCE_URL} "
            "and place it in root."
        )
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        header = [name.lower() for name in next(reader, [])]
        repeated = sorted({name for name in header if header.count(name) > 1})
        if repeated:
            raise ValueError(f"{path.name} repeats columns: {repeated}")
        expected = {_ID_COLUMN, *(name.lower() for name in table.attributes)}
        absent = sorted(expected.difference(header))
        if absent:
            raise ValueError(f"{path.name} lacks columns: {absent}")
        position = header.index(_ID_COLUMN)
        seen: set[str] = set()
        for fields in reader:
            identifier = fields[position].strip() if position < len(fields) else ""
            if identifier.lower() in _EMPTY_IDS:
                raise ValueError(
                    f"{path.name} line {reader.line_num} has no patient id"
                )
            if identifier in seen:
                raise ValueError(
                    f"{path.name} line {reader.line_num} repeats patient id "
                    f"{identifier}; the cohort has one row per patient"
                )
            seen.add(identifier)


class MGUS2Dataset(BaseDataset):
    """Mayo Clinic MGUS cohort with progression and death as competing events.

    The table follows 1,384 patients diagnosed with monoclonal gammopathy of
    undetermined significance (MGUS) at Mayo Clinic, as described by Kyle et
    al., "A long-term study of prognosis in monoclonal gammopathy of
    undetermined significance", N Engl J Med 2002
    (https://doi.org/10.1056/NEJMoa01133202). It has one row per patient
    with these columns: ``id``, ``age`` at diagnosis in years, ``sex`` (F or
    M), ``dxyr`` (year of diagnosis), ``hgb`` (hemoglobin), ``creat``
    (creatinine), ``mspike`` (size of the monoclonal serum spike), ``ptime``
    and ``pstat`` (months to progression to a plasma cell malignancy or last
    contact, and its 0/1 indicator), ``futime`` and ``death`` (months to
    death or last contact, and its 0/1 indicator).

    Counted by first event, 115 patients progress, 860 die without
    progression and 409 are censored. ``hgb``, ``creat`` and ``mspike`` are
    missing for 13, 30 and 11 patients. The CSV export leaves these fields
    empty and a file written from R holds NA. The task reads both as
    missing.

    Getting the data:
        The table is the ``mgus2`` data frame of the R ``survival`` package
        (https://cran.r-project.org/package=survival, LGPL 2 or later). It
        is open and needs no account. Download the CSV export from
        https://vincentarelbundock.github.io/Rdatasets/csv/survival/mgus2.csv
        or write it from R with
        ``write.csv(survival::mgus2, "mgus2.csv", row.names = FALSE)``. Put
        ``mgus2.csv`` in a folder and pass that folder as ``root``. An extra
        column such as ``rownames`` is ignored.

    The class reads a local file. It downloads nothing, imputes nothing and
    leaves every value as recorded. Feature encoding and labels belong to
    :class:`~pyhealth.tasks.competing_risks_mgus2.CompetingRisksMGUS2`.

    Args:
        root: Folder that holds ``mgus2.csv``.
        tables: None or ``["mgus2"]``, the only table.
        config_path: Optional YAML config with the same table layout.
            Defaults to the packaged ``configs/mgus2.yaml``.
        **kwargs: Options of BaseDataset such as ``dataset_name``,
            ``cache_dir``, ``num_workers`` and ``dev``. ``dataset_name``
            defaults to ``"mgus2"``.

    Raises:
        FileNotFoundError: If the CSV or the config file does not exist.
        ValueError: If ``tables`` names another table, the config does not
            describe the MGUS2 table, the CSV lacks or repeats a column, a
            row has no patient id, or a patient id occurs twice.

    Examples:
        >>> from pyhealth.datasets import MGUS2Dataset
        >>> from pyhealth.tasks import CompetingRisksMGUS2
        >>> dataset = MGUS2Dataset(root="/path/to/mgus2")  # doctest: +SKIP
        >>> samples = dataset.set_task(CompetingRisksMGUS2())  # doctest: +SKIP
        >>> len(samples)  # doctest: +SKIP
        1384
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        """Validate the config and the CSV, then set up the dataset."""
        tables = [_TABLE] if tables is None else list(tables)
        if tables != [_TABLE]:
            raise ValueError(f"MGUS2Dataset only has the {_TABLE} table, got {tables}")
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "mgus2.yaml")
        table = _read_table_config(config_path)
        _check_source_file(Path(root) / table.file_path, table)
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=kwargs.pop("dataset_name", None) or "mgus2",
            config_path=config_path,
            **kwargs,
        )
