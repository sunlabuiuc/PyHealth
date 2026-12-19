"""Framingham teaching cohort: repeated exams, cardiovascular disease and death.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import csv
from pathlib import Path
from typing import Any

from ..tasks.competing_risks_framingham import FRAMINGHAM_FEATURES
from .base_dataset import BaseDataset
from .configs.config import TableConfig, load_yaml_config

_SOURCE_URL = (
    "https://raw.githubusercontent.com/Jeanselme/DeepSurvivalMachines/"
    "e4b07b3f497f2266eaa71d0e182195e95663d367/dsm/datasets/framingham.csv"
)
_TABLE = "framingham"
_ID_COLUMN = "randid"
_PERIOD_COLUMN = "period"
_FOLLOWUP_COLUMNS = ("time", "period", "death", "cvd", "timecvd", "timedth")
_EMPTY_FIELDS = frozenset({"", "na", "nan"})


def _read_table_config(config_path: str) -> TableConfig:
    """Load a YAML config and check that it describes the Framingham table.

    Args:
        config_path: Path to the YAML config.

    Returns:
        The config entry of the framingham table.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the framingham table is absent, is not keyed by
            ``randid``, has a timestamp or a join, lacks a column the task
            reads, or points outside ``root``.
    """
    table = load_yaml_config(config_path).tables.get(_TABLE)
    if table is None:
        raise ValueError(f"{config_path} has no {_TABLE} table")
    if table.patient_id != _ID_COLUMN or table.timestamp is not None or table.join:
        raise ValueError(
            f"The {_TABLE} table must use {_ID_COLUMN} as patient_id, "
            "with no timestamp and no join"
        )
    required = {*FRAMINGHAM_FEATURES, *_FOLLOWUP_COLUMNS}
    absent = sorted(required.difference(table.attributes))
    if absent:
        raise ValueError(f"The {_TABLE} table config lacks attributes: {absent}")
    relative = Path(table.file_path)
    if relative.anchor or ".." in relative.parts:
        raise ValueError(f"file_path must stay inside root, got {table.file_path}")
    return table


def _cell(fields: list[str], position: int) -> str:
    """Read one field of a CSV row without the blanks around it.

    Args:
        fields: Fields of one CSV row.
        position: Index of the column in the header.

    Returns:
        The stripped text, or an empty string when the row ends before the
        column.
    """
    return fields[position].strip() if position < len(fields) else ""


def _check_source_file(path: Path, table: TableConfig) -> None:
    """Check the header and the exam rows of the source CSV.

    Column names are compared in lower case because BaseDataset lowercases
    them when it loads a table. A blank line counts as a row without a
    participant id.

    Args:
        path: Location of the CSV.
        table: The config entry of the framingham table.

    Raises:
        FileNotFoundError: If the CSV does not exist.
        ValueError: If a configured column is absent, a column name occurs
            twice, a row has no participant id or no exam period, or a
            participant has two rows for the same period.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Download framingham.csv from {_SOURCE_URL} "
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
        id_position = header.index(_ID_COLUMN)
        period_position = header.index(_PERIOD_COLUMN)
        seen: set[tuple[str, str]] = set()
        for fields in reader:
            where = f"{path.name} line {reader.line_num}"
            identifier = _cell(fields, id_position)
            period = _cell(fields, period_position)
            if identifier.lower() in _EMPTY_FIELDS:
                raise ValueError(f"{where} has no participant id")
            if period.lower() in _EMPTY_FIELDS:
                raise ValueError(f"{where} has no exam period")
            if (identifier, period) in seen:
                raise ValueError(
                    f"{where} repeats period {period} of participant "
                    f"{identifier}; a participant has one row per exam"
                )
            seen.add((identifier, period))


class FraminghamDataset(BaseDataset):
    """Framingham Heart Study teaching cohort with up to three exams.

    The table holds 11,627 exam rows of 4,434 participants of the Framingham
    Heart Study. A participant was examined up to three times, about six
    years apart, and followed for 24 years: 3,206 participants have three
    rows, 781 have two and 447 have one. ``RANDID`` identifies the
    participant, ``PERIOD`` numbers the exam (1, 2 or 3) and ``TIME`` is the
    day of the exam counted from the first one. A row also carries the
    covariates measured at that exam and the outcomes of the participant,
    which are the same on every row: ``CVD`` and ``TIMECVD`` (cardiovascular
    disease, 0/1, and the day of the event or of last contact), ``DEATH``
    and ``TIMEDTH`` (death from any cause, 0/1, and the day of death or of
    last contact).

    The config keeps 18 covariates: ``SEX`` (1 men, 2 women), ``CURSMOKE``
    (current smoker), ``DIABETES``, ``BPMEDS`` (blood pressure medication),
    ``educ``, ``PREVCHD``, ``PREVAP``, ``PREVMI``, ``PREVSTRK`` and
    ``PREVHYP`` (coronary heart disease, angina, myocardial infarction,
    stroke and hypertension present at the exam), ``TOTCHOL``, ``AGE``,
    ``SYSBP``, ``DIABP``, ``CIGPDAY``, ``BMI``, ``HEARTRTE`` and
    ``GLUCOSE``.

    Counted by first event, 1,157 participants have cardiovascular disease,
    787 die without it and 2,490 are censored. At the first exam ``GLUCOSE``
    is missing for 397 participants, ``educ`` for 113, ``BPMEDS`` for 61,
    ``TOTCHOL`` for 52, ``CIGPDAY`` for 32, ``BMI`` for 19 and ``HEARTRTE``
    for 1. The CSV leaves these fields empty and a file written from R holds
    NA. The task reads both as missing.

    Getting the data:
        The table is the Framingham teaching dataset of NHLBI BioLINCC
        (https://biolincc.nhlbi.nih.gov/teaching/). It is anonymized and is
        meant for teaching, not for publication. The Neural Fine-Gray paper
        reads the copy ``dsm/datasets/framingham.csv`` at commit ``e4b07b3``
        of https://github.com/Jeanselme/DeepSurvivalMachines. The R package
        riskCommunicator (https://cran.r-project.org/package=riskCommunicator,
        GPL 3) holds the same table, and
        ``write.csv(riskCommunicator::framingham, "framingham.csv", row.names = FALSE)``
        writes it. Put ``framingham.csv`` in a folder and pass that folder
        as ``root``. Column names are matched in lower case and a column
        outside the config, such as ``HDLC``, is ignored.

    The class reads a local file. It downloads nothing, imputes nothing and
    leaves every value as recorded. Each exam row is loaded as one event of
    its participant. The choice of the baseline exam, the features and the
    labels belong to
    :class:`~pyhealth.tasks.competing_risks_framingham.CompetingRisksFramingham`.

    Args:
        root: Folder that holds ``framingham.csv``.
        tables: None or ``["framingham"]``, the only table.
        config_path: Optional YAML config with the same table layout.
            Defaults to the packaged ``configs/framingham.yaml``.
        **kwargs: Options of BaseDataset such as ``dataset_name``,
            ``cache_dir``, ``num_workers`` and ``dev``. ``dataset_name``
            defaults to ``"framingham"``.

    Raises:
        FileNotFoundError: If the CSV or the config file does not exist.
        ValueError: If ``tables`` names another table, the config does not
            describe the Framingham table, the CSV lacks or repeats a
            column, a row has no participant id or no exam period, or a
            participant has two rows for the same period.

    Examples:
        >>> from pyhealth.datasets import FraminghamDataset
        >>> from pyhealth.tasks import CompetingRisksFramingham
        >>> dataset = FraminghamDataset(root="/path/to/framingham")  # doctest: +SKIP
        >>> samples = dataset.set_task(CompetingRisksFramingham())  # doctest: +SKIP
        >>> len(samples)  # doctest: +SKIP
        4434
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
            raise ValueError(
                f"FraminghamDataset only has the {_TABLE} table, got {tables}"
            )
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "framingham.yaml")
        table = _read_table_config(config_path)
        _check_source_file(Path(root) / table.file_path, table)
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=kwargs.pop("dataset_name", None) or "framingham",
            config_path=config_path,
            **kwargs,
        )
