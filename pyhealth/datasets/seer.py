"""SEER cancer registry cases exported from SEER*Stat.

Author: Howard Liu (NetID: yl140)
Paper: Hegselmann S, Greulich L, Varghese J, Dugas M. Reproducible Survival
    Prediction with SEER Cancer Data. MLHC 2018, PMLR 85:49-66.
Paper link: https://proceedings.mlr.press/v85/hegselmann18a.html
Description: Loads a SEER*Stat case-listing export as one event per tumor
    record, for :class:`~pyhealth.tasks.SEERSurvivalPrediction`.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .base_dataset import BaseDataset
from .configs.config import load_yaml_config
from .splitter import SubjectSplit

logger = logging.getLogger(__name__)

#: The dataset's single table and event type.
SEER_TABLE = "seer"
#: Required columns, after :func:`normalize_seer_column`.
SEER_REQUIRED_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "year_of_diagnosis",
    "survival_months",
    "seer_cause_specific_death_classification",
)
_PREPARED_CSV = "seer_cases.csv"
_RESOLVED_CONFIG = "seer_cases.yaml"
_EXPORT_SUFFIXES = (".csv", ".txt")
_YEAR = re.compile(r"^(19|20)\d{2}$")
_NUMBER = re.compile(r"^-?\d+(\.\d+)?$")


def normalize_seer_column(name: str) -> str:
    """Turns a SEER*Stat variable name into a column name.

    Lower-cases the name and replaces each run of non-alphanumeric
    characters with one underscore.

    Args:
        name: Variable name from the export header.

    Returns:
        The normalized column name.

    Raises:
        ValueError: If the name has no letter or digit.

    Examples:
        >>> from pyhealth.datasets.seer import normalize_seer_column
        >>> normalize_seer_column("Race recode (W, B, AI, API)")
        'race_recode_w_b_ai_api'
    """
    normalized = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if not normalized:
        raise ValueError(f"Column name {name!r} has no letter or digit")
    return normalized


def _find_export(root: Path, export_file: str | None) -> Path | None:
    """Returns the export in ``root``, or None if there is none to read."""
    if export_file is not None:
        path = root / export_file
        if not path.exists():
            raise FileNotFoundError(f"SEER*Stat export {path} not found")
        return path
    if not root.is_dir():
        raise FileNotFoundError(f"SEER root {root} is not a directory")
    candidates = sorted(
        path
        for path in root.iterdir()
        if path.is_file()
        and path.suffix.lower() in _EXPORT_SUFFIXES
        and path.name != _PREPARED_CSV
    )
    if len(candidates) > 1:
        names = ", ".join(path.name for path in candidates)
        raise ValueError(
            f"{root} holds several possible exports ({names}); pass export_file"
        )
    return candidates[0] if candidates else None


def prepare_seer(root: str, export_file: str | None = None) -> Path:
    """Builds ``seer_cases.csv`` from a SEER*Stat case-listing export.

    Reads the export (any delimiter), checks it, normalizes column names
    with :func:`normalize_seer_column`, strips whitespace and drops exact
    duplicate rows. Values stay text, so codes such as ``999`` are kept.
    Also writes ``seer_cases.yaml``, a config listing this export's columns.
    Nothing is written if a check fails. Both files stay in ``root``.

    Args:
        root: Directory holding the export. The outputs are written here.
        export_file: Name of the export in ``root``. Defaults to the only
            ``.csv`` or ``.txt`` file there.

    Returns:
        Path to the written ``seer_cases.csv``.

    Raises:
        FileNotFoundError: If no export is found.
        ValueError: If the export is ambiguous, lacks a required column, has
            two columns with the same normalized name, or has a row without
            a patient ID or a valid year of diagnosis.

    Examples:
        >>> from pyhealth.datasets.seer import prepare_seer
        >>> prepare_seer("/data/seer/lung")  # doctest: +SKIP
        PosixPath('/data/seer/lung/seer_cases.csv')
    """
    root_path = Path(root).expanduser()
    export = _find_export(root_path, export_file)
    if export is None:
        raise FileNotFoundError(
            f"No SEER*Stat export (.csv or .txt) found in {root_path}"
        )
    if export.name == _PREPARED_CSV:
        raise ValueError(f"Rename the export: {export.name} is written by PyHealth")

    table = pd.read_csv(
        export, sep=None, engine="python", dtype=str, keep_default_na=False
    )
    columns = [normalize_seer_column(name) for name in table.columns]
    repeated = sorted({name for name in columns if columns.count(name) > 1})
    if repeated:
        raise ValueError(f"Columns share a normalized name: {repeated}")
    table.columns = columns
    missing = [name for name in SEER_REQUIRED_COLUMNS if name not in columns]
    if missing:
        raise ValueError(
            f"{export.name} lacks required columns {missing}; add the variables "
            "to the SEER*Stat case listing"
        )

    table = table.apply(lambda column: column.str.strip())
    if (table["patient_id"] == "").any():
        raise ValueError(f"{export.name} has rows without a patient ID")
    bad_years = ~table["year_of_diagnosis"].str.match(_YEAR)
    if bad_years.any():
        examples = sorted(set(table.loc[bad_years, "year_of_diagnosis"]))[:5]
        raise ValueError(
            f"{export.name} has {int(bad_years.sum())} rows whose year of "
            f"diagnosis is not a four-digit year, such as {examples}"
        )
    duplicates = int(table.duplicated().sum())
    if duplicates:
        logger.warning("Dropping %d repeated rows of %s", duplicates, export.name)
        table = table.drop_duplicates()

    package_config = Path(__file__).parent / "configs" / "seer.yaml"
    config = load_yaml_config(str(package_config))
    config.tables[SEER_TABLE].attributes = [
        name for name in columns if name != "patient_id"
    ]
    out = root_path / _PREPARED_CSV
    table.to_csv(out, index=False)
    (root_path / _RESOLVED_CONFIG).write_text(
        yaml.safe_dump(config.model_dump(), sort_keys=False), encoding="utf-8"
    )
    logger.info("Wrote %d SEER records to %s", len(table), out)
    return out


class SEERDataset(BaseDataset):
    """SEER cancer registry cases from a SEER*Stat case-listing export.

    SEER is the U.S. National Cancer Institute's population-based cancer
    registry program. Each row of a case listing is one tumor record, loaded
    as one ``seer`` event of its patient with the year of diagnosis as the
    timestamp. Attributes are the export's columns under normalized names
    (see :func:`normalize_seer_column`).

    Paper:
        Hegselmann S, Greulich L, Varghese J, Dugas M. Reproducible Survival
        Prediction with SEER Cancer Data. MLHC 2018, PMLR 85:49-66.
        https://proceedings.mlr.press/v85/hegselmann18a.html

    Getting the data:
        - Source: https://seer.cancer.gov/data/access.html
        - Access: free, after signing the SEER Research Data Use Agreement.
        - Export: run a SEER*Stat case listing with *Patient ID*, *Year of
          diagnosis*, *Survival months*, *SEER cause-specific death
          classification* and the predictors, then *Matrix > Export >
          Results as Text File* with variable names in the first line. Add
          *Vital status recode (study cutoff used)* for the all-cause label.
        - ``root``: the folder holding that export.

    ``root`` and ``cache_dir`` hold patient-level data, which the agreement
    does not allow sharing. Keep them in approved storage.

    Args:
        root: Directory holding the export or a prepared ``seer_cases.csv``.
        tables: Tables to load. Defaults to ``["seer"]``, the only one.
        dataset_name: Name of the dataset. Defaults to ``"seer"``.
        config_path: Path to a YAML config. Defaults to the config that
            :func:`prepare_seer` writes for the columns of this export.
        export_file: Name of the export in ``root``. Defaults to the only
            ``.csv`` or ``.txt`` file there.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`, for
            example ``cache_dir``.

    Raises:
        FileNotFoundError: If ``root`` holds neither an export nor a
            prepared table.
        ValueError: If the export fails the checks of :func:`prepare_seer`.

    Examples:
        >>> from pyhealth.datasets import SEERDataset
        >>> from pyhealth.tasks import SEERSurvivalPrediction
        >>> dataset = SEERDataset(  # doctest: +SKIP
        ...     root="/data/seer/lung", cache_dir="/data/seer/cache"
        ... )
        >>> split = dataset.temporal_split(  # doctest: +SKIP
        ...     train_years=(2004, 2007), test_years=(2008, 2009)
        ... )
        >>> train, valid, test = dataset.set_task(  # doctest: +SKIP
        ...     SEERSurvivalPrediction(horizon_months=12), split=split
        ... )
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        export_file: str | None = None,
        **kwargs,
    ) -> None:
        root_path = Path(root).expanduser()
        prepared = root_path / _PREPARED_CSV
        resolved = root_path / _RESOLVED_CONFIG
        export = _find_export(root_path, export_file)
        stale = export is not None and (
            not prepared.exists()
            or not resolved.exists()
            or export.stat().st_mtime > prepared.stat().st_mtime
        )
        if stale:
            logger.info("Preparing %s from %s", prepared, export)
            prepare_seer(str(root_path), export.name)
        elif not prepared.exists() or not resolved.exists():
            raise FileNotFoundError(
                f"No SEER*Stat export (.csv or .txt) found in {root_path}"
            )
        super().__init__(
            root=str(root_path),
            tables=tables or [SEER_TABLE],
            dataset_name=dataset_name or "seer",
            config_path=config_path or str(resolved),
            **kwargs,
        )

    @property
    def columns(self) -> list[str]:
        """Attribute columns of the loaded export, in export order.

        Returns:
            The normalized column names, without ``patient_id``.

        Examples:
            >>> dataset.columns[:2]  # doctest: +SKIP
            ['year_of_diagnosis', 'sex']
        """
        return list(self.config.tables[SEER_TABLE].attributes)

    def _read_prepared(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        return pd.read_csv(
            Path(self.root) / _PREPARED_CSV,
            usecols=None if columns is None else list(columns),
            dtype=str,
            keep_default_na=False,
        )

    def category_codes(
        self, columns: Sequence[str] | None = None
    ) -> dict[str, dict[str, int]]:
        """Integer codes for the text values of each column.

        An export with labels holds text such as ``Male``, which
        :class:`~pyhealth.tasks.SEERSurvivalPrediction` needs as numbers
        when ``encoding="numeric"``. In each column with a non-numeric
        value, the text values are sorted and numbered from the column's
        largest number plus one (or from 0). The outcome is not used, so
        this is a code book, not a fitted statistic.

        Args:
            columns: Columns to code. Defaults to all attribute columns.

        Returns:
            ``{column: {text value: code}}`` for the columns that hold text.

        Examples:
            >>> dataset.category_codes(["sex"])  # doctest: +SKIP
            {'sex': {'Female': 0, 'Male': 1}}
        """
        names = list(columns) if columns is not None else self.columns
        table = self._read_prepared(names)
        codes: dict[str, dict[str, int]] = {}
        for name in names:
            values = sorted(set(table[name]) - {""})
            numbers = [float(v) for v in values if _NUMBER.match(v)]
            texts = [v for v in values if not _NUMBER.match(v)]
            if texts:
                start = int(max(numbers)) + 1 if numbers else 0
                codes[name] = {text: start + i for i, text in enumerate(texts)}
        return codes

    def temporal_split(
        self,
        train_years: tuple[int, int] = (2004, 2007),
        test_years: tuple[int, int] = (2008, 2009),
        val_ratio: float = 0.1,
        seed: int = 0,
    ) -> SubjectSplit:
        """Splits patients by year of diagnosis.

        Patients diagnosed in ``train_years`` are divided at random into
        training and validation patients; those diagnosed in ``test_years``
        are the test patients. Patients with records in both periods, or in
        neither, are left out, and both counts are logged.

        Args:
            train_years: First and last year, inclusive, of the training
                and validation patients.
            test_years: First and last year, inclusive, of the test
                patients.
            val_ratio: Fraction of the ``train_years`` patients used for
                validation.
            seed: Seed for choosing the validation patients.

        Returns:
            A :class:`~pyhealth.datasets.SubjectSplit` for
            ``set_task(task, split=...)``.

        Raises:
            ValueError: If a period is not ordered, the periods overlap,
                ``val_ratio`` is not in (0, 1), or a part has no patient.

        Examples:
            >>> split = dataset.temporal_split(  # doctest: +SKIP
            ...     train_years=(2004, 2007), test_years=(2008, 2009)
            ... )
            >>> train, valid, test = dataset.set_task(  # doctest: +SKIP
            ...     task, split=split
            ... )
        """
        for first, last in (train_years, test_years):
            if first > last:
                raise ValueError(f"Period {(first, last)} is not ordered")
        if train_years[1] >= test_years[0] and test_years[1] >= train_years[0]:
            raise ValueError(f"Periods {train_years} and {test_years} overlap")
        if not 0 < val_ratio < 1:
            raise ValueError(f"val_ratio must be in (0, 1), got {val_ratio}")

        table = self._read_prepared(["patient_id", "year_of_diagnosis"])
        years = table["year_of_diagnosis"].astype(int)
        early = set(table.loc[years.between(*train_years), "patient_id"])
        late = set(table.loc[years.between(*test_years), "patient_id"])
        both = early & late
        outside = set(table["patient_id"]) - early - late
        logger.info(
            "Temporal split leaves out %d patients with records in both periods "
            "and %d with none in either",
            len(both),
            len(outside),
        )
        pool = sorted(early - both)
        test = sorted(late - both)
        order = np.random.default_rng(seed).permutation(len(pool))
        n_valid = round(len(pool) * val_ratio)
        valid = sorted(pool[i] for i in order[:n_valid])
        train = sorted(pool[i] for i in order[n_valid:])
        if not train or not valid or not test:
            raise ValueError(
                "Temporal split needs patients in every part, got "
                f"{len(train)} training, {len(valid)} validation and "
                f"{len(test)} test patients"
            )
        return SubjectSplit(subjects=(tuple(train), tuple(valid), tuple(test)))
