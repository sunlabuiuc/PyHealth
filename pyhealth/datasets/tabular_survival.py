"""Loaders for four public survival cohorts distributed as one CSV each: FLCHAIN, MGUS2, NWTCO and the R version of the PBC trial.

The tables come from the R ``survival`` package through the Rdatasets mirror (https://vincentarelbundock.github.io/Rdatasets/); each file
has the row number as its first column (``rownames``), used as the patient id. See :mod:`pyhealth.tasks.survival_tabular` for the
time-to-event tasks.
"""

import logging
from pathlib import Path

from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

__all__ = ["FLChainDataset", "MGUS2Dataset", "NWTCODataset", "PBCRDataset"]


class _TabularSurvivalCSV(BaseDataset):
    """One CSV with one record per patient."""

    default_table = ""
    default_config = ""

    def __init__(
        self,
        root: str,
        tables: list[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        tables = [self.default_table] if tables is None else list(tables)
        if tables != [self.default_table]:
            raise ValueError(f'{type(self).__name__} supports only tables=["{self.default_table}"]')
        if not (Path(root).expanduser() / f"{self.default_table}.csv").is_file():
            raise FileNotFoundError(f"no {self.default_table}.csv under {root}")
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = Path(__file__).parent / "configs" / self.default_config
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name or self.default_table,
            config_path=config_path,
            **kwargs,
        )


class FLChainDataset(_TabularSurvivalCSV):
    """Serum free light chain study (Dispenzieri et al. 2012): 7,874 residents of Olmsted County, Minnesota, with death follow-up.

    Source: R ``survival::flchain``. ``root`` holds ``flchain.csv``.

    R documentation of the table: https://vincentarelbundock.github.io/Rdatasets/doc/survival/flchain.html

    Examples:
        >>> from pyhealth.datasets import FLChainDataset
        >>> dataset = FLChainDataset(root="/data/flchain", tables=["flchain"])  # doctest: +SKIP
    """

    default_table = "flchain"
    default_config = "flchain.yaml"


class NWTCODataset(_TabularSurvivalCSV):
    """National Wilms Tumor Study, a case-cohort sample of 4,028 children (D'Angio et al. 1989; Breslow and Chatterjee 1999).

    Source: R ``survival::nwtco``. ``root`` holds ``nwtco.csv``.

    R documentation of the table: https://vincentarelbundock.github.io/Rdatasets/doc/survival/nwtco.html

    Examples:
        >>> from pyhealth.datasets import NWTCODataset
        >>> dataset = NWTCODataset(root="/data/nwtco", tables=["nwtco"])  # doctest: +SKIP
    """

    default_table = "nwtco"
    default_config = "nwtco.yaml"


class PBCRDataset(_TabularSurvivalCSV):
    """Mayo Clinic primary biliary cirrhosis trial and registry, 418 patients (Therneau and Grambsch 2000), R ``survival::pbc``.

    ``root`` holds ``pbc_r.csv`` (the R ``pbc`` table saved under that name, to keep it apart from the longitudinal ``pbc2.csv`` of
    :class:`~pyhealth.datasets.PBCDataset`).

    R documentation of the table: https://vincentarelbundock.github.io/Rdatasets/doc/survival/pbc.html

    Examples:
        >>> from pyhealth.datasets import PBCRDataset
        >>> dataset = PBCRDataset(root="/data/pbc_r", tables=["pbc_r"])  # doctest: +SKIP
    """

    default_table = "pbc_r"
    default_config = "pbc_r.yaml"


class MGUS2Dataset(_TabularSurvivalCSV):
    """Monoclonal gammopathy of undetermined significance, 1,384 patients of Olmsted County (Kyle et al. 2006), R ``survival::mgus2``.

    ``root`` holds ``mgus2.csv``; times are in months. The two competing outcomes are progression to a plasma cell malignancy and death.

    R documentation of the table: https://vincentarelbundock.github.io/Rdatasets/doc/survival/mgus2.html

    Examples:
        >>> from pyhealth.datasets import MGUS2Dataset
        >>> dataset = MGUS2Dataset(root="/data/mgus2", tables=["mgus2"])  # doctest: +SKIP
    """

    default_table = "mgus2"
    default_config = "mgus2.yaml"
