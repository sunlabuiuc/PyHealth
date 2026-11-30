"""Local YAML-backed Framingham Heart Study teaching cohort.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
Jeanselme, Yoon, Tom and Barrett, CHIL 2023.
https://proceedings.mlr.press/v209/jeanselme23a.html

The paper evaluates competing-risk models on the first examination of the
4,434 participants of the Framingham teaching dataset, predicting
cardiovascular disease with death as a competing risk. This module loads the
longitudinal ``framingham.csv`` the authors distribute and leaves cohort
construction to :class:`~pyhealth.tasks.CompetingRisksFramingham`.
"""

import csv
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from ..tasks.competing_risks_framingham import (
    FRAMINGHAM_FEATURES,
    FRAMINGHAM_OUTCOME_COLUMNS,
    CompetingRisksFramingham,
)
from .base_dataset import BaseDataset
from .configs.config import load_yaml_config

logger = logging.getLogger(__name__)

FRAMINGHAM_PATIENT_ID = "RANDID"
_PATIENT_ID_KEY = FRAMINGHAM_PATIENT_ID.lower()
FRAMINGHAM_REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {*FRAMINGHAM_FEATURES, *FRAMINGHAM_OUTCOME_COLUMNS}
)
"""Source columns the default configuration and task need, besides RANDID."""


class FraminghamDataset(BaseDataset):
    """Load the Framingham Heart Study teaching dataset for competing risks.

    The source is the ``framingham.csv`` teaching dataset (4,434 participants,
    up to three examinations each, 11,627 rows) that Neural Fine-Gray reads
    from the pinned `DeepSurvivalMachines fork
    <https://github.com/Jeanselme/DeepSurvivalMachines/tree/e4b07b3f497f2266eaa71d0e182195e95663d367/dsm/datasets>`_
    of the `Auton Lab repository
    <https://github.com/autonlab/DeepSurvivalMachines>`_. The same anonymized
    teaching dataset is shipped by the R package `riskCommunicator
    <https://cran.r-project.org/package=riskCommunicator>`_ (``framingham``)
    and by NHLBI BioLINCC for teaching use. Each row is one examination with
    the participant identifier ``RANDID``, the exam day ``TIME``, baseline
    covariates, and the first-event indicators and days (``CVD``/``TIMECVD``,
    ``DEATH``/``TIMEDTH``). This loader performs no learned preprocessing and
    neither downloads nor redistributes records.

    Getting the data:
        - Source: the fork above (``dsm/datasets/framingham.csv``), or in R
          ``write.csv(riskCommunicator::framingham, "framingham.csv",
          row.names = FALSE)``.
        - Access: open; review the teaching dataset's terms of use.
        - ``root``: the folder holding ``framingham.csv``.

    Args:
        root: Directory containing framingham.csv (or the configured CSV).
        tables: None or ["framingham"].
        dataset_name: Cache/display name; defaults to "framingham".
        config_path: Optional YAML with the same identifier and attributes.
        **kwargs: BaseDataset options such as cache_dir, num_workers and dev.

    Raises:
        FileNotFoundError: The local CSV or configuration does not exist.
        ValueError: Tables, configuration or CSV columns are incompatible, or a
            row lacks a patient identifier.

    Examples:
        >>> from pyhealth.datasets import FraminghamDataset
        >>> from pyhealth.tasks import CompetingRisksFramingham
        >>> dataset = FraminghamDataset(  # doctest: +SKIP
        ...     root="/data/framingham", cache_dir="/data/cache"
        ... )
        >>> samples = dataset.set_task(CompetingRisksFramingham())  # doctest: +SKIP
    """

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs: Any,
    ) -> None:
        tables = ["framingham"] if tables is None else list(tables)
        if tables != ["framingham"]:
            raise ValueError('FraminghamDataset supports only tables=["framingham"]')
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = str(Path(__file__).parent / "configs" / "framingham.yaml")
        config = load_yaml_config(config_path)
        table = config.tables.get("framingham")
        if (
            table is None
            or table.patient_id.lower() != _PATIENT_ID_KEY
            or table.timestamp is not None
            or table.join
            or not {name.lower() for name in FRAMINGHAM_REQUIRED_COLUMNS}.issubset(
                name.lower() for name in table.attributes
            )
        ):
            raise ValueError(
                "Framingham configuration must keep RANDID, no timestamp, no joins "
                "and every covariate and outcome column"
            )
        relative = Path(table.file_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Framingham source must be a local file inside root")
        path = Path(root) / relative
        with path.open(newline="", encoding="utf-8-sig") as stream:
            columns = next(csv.reader(stream), [])
        # BaseDataset matches column names case-insensitively.
        lowered = [name.lower() for name in columns]
        missing = {_PATIENT_ID_KEY, *(a.lower() for a in table.attributes)}
        missing = missing.difference(lowered)
        if missing or len(lowered) != len(set(lowered)):
            raise ValueError(
                f"Missing or duplicate Framingham columns: {sorted(missing)}"
            )
        id_column = columns[lowered.index(_PATIENT_ID_KEY)]
        identifiers = pd.read_csv(path, usecols=[id_column], dtype=str)[id_column]
        if (identifiers.isna() | identifiers.str.strip().eq("")).any():
            raise ValueError("Every Framingham row must have a nonempty patient ID")
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name or "framingham",
            config_path=config_path,
            **kwargs,
        )

    @property
    def default_task(self) -> CompetingRisksFramingham:
        """CVD vs. death competing-risk task on all 18 baseline covariates."""
        return CompetingRisksFramingham()
