"""VitalDB: intraoperative biosignals and clinical data of surgical patients.

Contributor: Md Ahsan Karim.
Paper: Lee et al., "VitalDB, a high-fidelity multi-parameter vital signs
database in surgical patients", Scientific Data 9:279 (2022),
https://doi.org/10.1038/s41597-022-01411-5.
Data: https://physionet.org/content/vitaldb/1.0.0/ (open access, CC BY 4.0).

One event per surgical case, holding the case's row of ``clinical_data.csv``
and the path of its ``.vital`` recording. Recordings are read lazily, by the
task.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import narwhals as nw

from .base_dataset import BaseDataset

if TYPE_CHECKING:
    from pyhealth.tasks import IntraoperativeHypotensionPrediction

logger = logging.getLogger(__name__)


class VitalDBDataset(BaseDataset):
    """VitalDB (6,388 surgical cases of 6,090 subjects).

    VitalDB holds waveforms (arterial pressure, ECG, photoplethysmogram, ...)
    and numeric vital signs recorded during non-cardiac surgery at Seoul
    National University Hospital. It is available from
    https://physionet.org/content/vitaldb/1.0.0/.

    A patient is a subject (``subjectid``), and each of the subject's operations
    is one ``cases`` event. Subjects with several operations therefore stay on
    one side of a patient-level split, which splitting by ``caseid`` would not
    guarantee.

    The full release is 95 GB, so ``root`` may hold only some of the
    recordings. Every case of ``clinical_data.csv`` is loaded; ``vital_file`` is
    null for those without a recording. The set of available recordings is part
    of the dataset name, so downloading more never reuses a stale cache.

    Args:
        root: Directory containing ``clinical_data.csv`` and ``vital_files/``.
        dataset_name: Prefix of the stored dataset name, which also
            carries a hash of the available recordings, as in
            ``"vitaldb_1a2b3c4d"``. Defaults to ``"vitaldb"``.
        config_path: YAML config. Defaults to the packaged
            ``configs/vitaldb.yaml``.
        cache_dir: Cache directory, see :class:`BaseDataset`.
        num_workers: Number of workers for task processing.
        dev: Whether to run in dev mode (limits the number of patients).

    Raises:
        FileNotFoundError: If ``root`` has no ``clinical_data.csv``.

    Examples:
        >>> from pyhealth.datasets import VitalDBDataset  # doctest: +SKIP
        >>> ds = VitalDBDataset(root="/data/vitaldb/1.0.0")  # doctest: +SKIP
        >>> samples = ds.set_task()  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([3000, 1])
    """

    def __init__(
        self,
        root: str | Path,
        dataset_name: str | None = None,
        config_path: str | Path | None = None,
        cache_dir: str | Path | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        root_path = Path(root).expanduser().resolve()
        if not (root_path / "clinical_data.csv").is_file():
            raise FileNotFoundError(f"No clinical_data.csv found in {root_path}")

        # File names are zero-padded case IDs, e.g. 0001.vital.
        self.vital_files = {
            str(int(path.stem)): str(path)
            for path in sorted((root_path / "vital_files").glob("*.vital"))
            if path.stem.isdigit()
        }
        if not self.vital_files:
            logger.warning(f"No .vital recordings found in {root_path / 'vital_files'}")
        files_key = hashlib.sha1("\n".join(self.vital_files).encode()).hexdigest()[:10]
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "vitaldb.yaml"

        super().__init__(
            root=str(root_path),
            tables=["cases"],
            dataset_name=f"{dataset_name or 'vitaldb'}_{files_key}",
            config_path=str(config_path),
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def preprocess_cases(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Adds the path of each case's recording as ``vital_file``.

        Args:
            df: The ``clinical_data.csv`` table.

        Returns:
            nw.LazyFrame: The table with a ``vital_file`` column, null for cases
            whose recording is not in ``vital_files/``.

        Examples:
            >>> ds.load_table("cases").collect()  # doctest: +SKIP
        """
        files = nw.from_dict(
            {
                "caseid": list(self.vital_files.keys()),
                "vital_file": list(self.vital_files.values()),
            },
            schema={"caseid": nw.String, "vital_file": nw.String},
            backend="polars",
        ).lazy()
        return df.join(files, on="caseid", how="left")

    @property
    def default_task(self) -> IntraoperativeHypotensionPrediction:
        """Default task: predicting hypotension from the photoplethysmogram.

        Returns:
            IntraoperativeHypotensionPrediction: Task with default settings.

        Examples:
            >>> task = ds.default_task  # doctest: +SKIP
        """
        from pyhealth.tasks import IntraoperativeHypotensionPrediction

        return IntraoperativeHypotensionPrediction()
