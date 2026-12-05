import logging
from pathlib import Path
from typing import List, Optional

import narwhals as pl

from .base_dataset import BaseDataset
from pyhealth.utils import _warn_user

logger = logging.getLogger(__name__)


class MIMIC3Dataset(BaseDataset):
    """
    A dataset class for handling MIMIC-III data.

    This class is responsible for loading and managing the MIMIC-III dataset,
    which includes tables such as patients, admissions, and icustays.

    Getting the data:
        - Source: https://physionet.org/content/mimiciii/1.4/
        - Access: credentialed. Create a PhysioNet account, complete
          credentialing (https://physionet.org/settings/credentialing/) and
          the CITI "Data or Specimens Only Research" course, then sign the
          data use agreement on the dataset page.
        - Download: ``wget -r -N -c -np --user <username> --ask-password
          https://physionet.org/files/mimiciii/1.4/``
        - ``root``: the folder holding ``PATIENTS.csv.gz``,
          ``ADMISSIONS.csv.gz``, and so on (``.csv`` files also work).
        - No access yet? The open 100-patient demo works with this class:
          https://physionet.org/content/mimiciii-demo/1.4/

    Attributes:
        root (str): The root directory where the dataset is stored.
        tables (List[str]): A list of tables to be included in the dataset.
        dataset_name (Optional[str]): The name of the dataset.
        config_path (Optional[str]): The path to the configuration file.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> # Load MIMIC-III dataset with clinical tables
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["diagnoses_icd", "procedures_icd", "labevents"],
        ... )
        >>> dataset.stats()
    """

    def __init__(
        self,
        root: str,
        tables: List[str],
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        """
        Initializes the MIMIC4Dataset with the specified parameters.

        Args:
            root (str): The root directory where the dataset is stored.
            tables (List[str]): A list of additional tables to include.
            dataset_name (Optional[str]): The name of the dataset. Defaults to "mimic3".
            config_path (Optional[str]): The path to the configuration file. If not provided, a default config is used.
        """
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = Path(__file__).parent / "configs" / "mimic3.yaml"
        default_tables = ["patients", "admissions", "icustays"]
        tables = default_tables + tables
        if "prescriptions" in tables:
            _warn_user(
                "Events from prescriptions table only have date timestamp (no specific time). "
                "This may affect temporal ordering of events.",
                UserWarning,
            )
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name or "mimic3",
            config_path=config_path,
            **kwargs,
        )
        return



    def preprocess_noteevents(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Preprocess clinical notes while preserving timestamp provenance.

        Missing chart times are replaced with midnight on the chart date,
        preserving the existing dataset behavior. A separate indicator
        allows downstream tasks to distinguish recorded timestamps from
        imputed timestamps and apply conservative temporal filtering.
        See: https://mimic.mit.edu/docs/iii/tables/noteevents/#chartdate-charttime-storetime.

        Args:
            df: Lazy frame containing MIMIC-III clinical notes.

        Returns:
            The processed frame with chart times and an indicator of
            whether the original chart time was missing.
        """
        # Preserve compatibility with note tables that omit ISERROR.
        if "iserror" not in df.collect_schema().names():
            df = df.with_columns(
                pl.lit(None, dtype=pl.String).alias("iserror")
            )

        df = df.with_columns(
            pl.when(pl.col("charttime").is_null())
            .then(pl.lit("true"))
            .otherwise(pl.lit("false"))
            .alias("charttime_missing")
        )

        df = df.with_columns(
            pl.when(pl.col("charttime").is_null())
            .then(pl.col("chartdate") + pl.lit(" 00:00:00"))
            .otherwise(pl.col("charttime"))
            .alias("charttime")
        )
        return df

