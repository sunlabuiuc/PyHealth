"""MESA Sleep polysomnography dataset (NSRR).

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign
Paper: written to reproduce wav2sleep (Carter and Tarassenko, ML4H 2024),
    https://proceedings.mlr.press/v259/carter25a.html
Description: Indexes the overnight polysomnography of the Multi-Ethnic
    Study of Atherosclerosis (MESA) Sleep exam, as distributed by the
    National Sleep Research Resource: one EDF and one NSRR-harmonized XML
    annotation file per night. One metadata row is written per night that
    has both files.

References:
    - Chen, X. et al. Racial/Ethnic Differences in Sleep Disturbances: The
      Multi-Ethnic Study of Atherosclerosis (MESA). Sleep 38(6):877-888,
      2015.
    - Zhang, G.-Q. et al. The National Sleep Research Resource: towards a
      sleep data commons. JAMIA 25(10):1351-1358, 2018.
"""

import logging
from pathlib import Path

import pandas as pd

from pyhealth.tasks import MultiSignalSleepStaging

from .base_dataset import BaseDataset
from .metadata_csv import (
    metadata_csv_exists,
    resolve_metadata_root,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

_CSV_NAME = "mesa-pyhealth.csv"
_EDF_DIR = Path("polysomnography") / "edfs"
_XML_DIR = Path("polysomnography") / "annotations-events-nsrr"


class MESADataset(BaseDataset):
    """MESA Sleep: overnight polysomnography of 2,056 MESA participants.

    The MESA Sleep exam (2010-2012) recorded one night of in-home
    polysomnography per participant, aged 54-95. Each EDF holds EEG, EOG,
    EMG, ECG (``EKG``, 256 Hz), finger photoplethysmography (``Pleth``,
    256 Hz), thoracic and abdominal respiratory effort (``Thor`` and
    ``Abdo``, 32 Hz), airflow and oximetry. Sleep stages, scored per 30 s
    epoch, are in the NSRR-harmonized XML files.

    The first call writes ``mesa-pyhealth.csv``, one row per night that has
    both an EDF and an XML file, next to the raw files, or under
    ``~/.cache/pyhealth/mesa/<hash of root>/`` when ``root`` is not
    writable. A partial download is fine: nights missing either file are
    left out with a warning. The default task,
    :class:`~pyhealth.tasks.MultiSignalSleepStaging`, prepares the
    cardio-respiratory inputs of :class:`~pyhealth.models.Wav2Sleep`.

    Getting the data:
        - Source: https://sleepdata.org/datasets/mesa
        - Access: restricted; free for research after an approved NSRR Data
          Access and Use Agreement. Data may not be shared or uploaded.
        - Download: with the NSRR gem and your own token, e.g.
          ``nsrr download mesa/polysomnography/edfs`` and
          ``nsrr download mesa/polysomnography/annotations-events-nsrr``.
        - ``root``: the ``mesa`` folder holding ``polysomnography/edfs/``
          and ``polysomnography/annotations-events-nsrr/``.

    Args:
        root: The ``mesa`` folder of the NSRR download.
        dataset_name: Name stored on the dataset. Defaults to ``"mesa"``.
        config_path: YAML config. Defaults to ``configs/mesa.yaml``.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`
            (``dev``, ``refresh_cache``, ``num_workers``, ``cache_dir``).

    Raises:
        FileNotFoundError: If ``root`` has no ``polysomnography/edfs`` or no
            annotation folder.
        ValueError: If no night has both an EDF and an XML file.

    Examples:
        >>> from pyhealth.datasets import MESADataset
        >>> from pyhealth.tasks import MultiSignalSleepStaging
        >>> dataset = MESADataset(root="/path/to/nsrr/mesa")
        >>> dataset.stats()
        >>> samples = dataset.set_task(MultiSignalSleepStaging())
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = str(Path(__file__).parent / "configs" / "mesa.yaml")
        self.root = root
        self.prepare_metadata()
        super().__init__(
            root=resolve_metadata_root(root, "mesa", _CSV_NAME),
            tables=["polysomnography"],
            dataset_name=dataset_name or "mesa",
            config_path=config_path,
            **kwargs,
        )

    def prepare_metadata(self) -> None:
        """Writes ``mesa-pyhealth.csv`` if it is not already on disk.

        The CSV has one row per night with ``patient_id`` (the four-digit
        MESA id, e.g. ``"0001"``), ``record_id`` (e.g.
        ``"mesa-sleep-0001"``), ``signal_file`` and ``label_file``
        (absolute paths). An existing CSV, in ``root`` or in the cache, is
        left untouched; delete it to index a larger download.

        Raises:
            FileNotFoundError: If either data folder is missing.
            ValueError: If no night has both files.
        """
        root = Path(self.root)
        if metadata_csv_exists(root, "mesa", _CSV_NAME):
            return
        edf_dir, xml_dir = root / _EDF_DIR, root / _XML_DIR
        for folder in (edf_dir, xml_dir):
            if not folder.is_dir():
                raise FileNotFoundError(
                    f"{folder} not found; root must be the NSRR 'mesa' folder."
                )

        edfs = {p.stem: p for p in edf_dir.glob("mesa-sleep-*.edf")}
        xmls = {
            p.name.removesuffix("-nsrr.xml"): p
            for p in xml_dir.glob("mesa-sleep-*-nsrr.xml")
        }
        records = sorted(edfs.keys() & xmls.keys())
        unpaired = len(edfs.keys() | xmls.keys()) - len(records)
        if unpaired:
            logger.warning(
                "%d MESA nights have only an EDF or only an XML file; they are "
                "left out.",
                unpaired,
            )
        if not records:
            raise ValueError(f"No MESA night under {root} has both files.")

        df = pd.DataFrame(
            {
                "patient_id": [r.removeprefix("mesa-sleep-") for r in records],
                "record_id": records,
                "signal_file": [str(edfs[r].resolve()) for r in records],
                "label_file": [str(xmls[r].resolve()) for r in records],
            }
        )
        write_metadata_csv(df, root, "mesa", _CSV_NAME)

    @property
    def default_task(self) -> MultiSignalSleepStaging:
        """Returns the default task, :class:`~pyhealth.tasks.MultiSignalSleepStaging`.

        Returns:
            MultiSignalSleepStaging: The task with all four signals.
        """
        return MultiSignalSleepStaging()
