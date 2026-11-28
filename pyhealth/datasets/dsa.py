"""UCI Daily and Sports Activities (DSA) dataset.

Contributors: Yang Li (yangl32)
Paper: Zhang et al., "Daily Physical Activity Monitoring: Adaptive Learning
    from Multi-source Motion Sensor Data", CHIL 2024 (PMLR 248:39-54).
    https://proceedings.mlr.press/v248/zhang24a.html
"""

from __future__ import annotations

import hashlib
import logging
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from ..tasks.dsa_activity_classification import (
    DSAActivityClassification,
    activity_name,
)
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

DSA_URL = "https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip"
METADATA_FILE = "dsa-pyhealth.csv"
METADATA_COLUMNS = [
    "patient_id",
    "record_id",
    "activity_id",
    "activity",
    "segment",
    "signal_file",
]


class DSADataset(BaseDataset):
    """UCI Daily and Sports Activities: 19 activities, 8 subjects, 5 IMUs.

    Eight subjects performed 19 daily and sports activities for 5 minutes each
    while wearing five Xsens units (torso, both arms, both legs). Each unit
    records a 3-axis accelerometer, gyroscope and magnetometer at 25 Hz. The
    recordings are cut into 60 non-overlapping 5-second segments per subject
    and activity, so the full dataset has 19 x 8 x 60 = 9,120 segments, each a
    ``125 x 45`` text file. Because all units record the same moment, the
    segments of different sensors are naturally *paired*, which is what the
    IPD transfer method of Zhang et al. (CHIL 2024) relies on.

    Each subject is a PyHealth patient and each segment is one event of the
    ``segments`` table. Use :class:`~pyhealth.tasks.DSAActivityClassification`
    to turn segments into samples.

    Getting the data:
        - Source: https://archive.ics.uci.edu/dataset/256/daily+and+sports+activities
          (Altun, Barshan and Tuncel, Pattern Recognition 43(10), 2010).
        - Access: open, CC BY 4.0, no account needed.
        - Download: pass ``download=True`` to fetch and unzip the archive
          (about 160 MB) into ``root``.
        - ``root``: a folder that contains the ``a01`` ... ``a19`` activity
          folders, directly or under ``data/``, each holding ``p1`` ... ``p8``
          with ``s01.txt`` ... ``s60.txt``.

    Args:
        root: Folder holding (or receiving) the DSA files.
        dataset_name: Optional name. Defaults to ``"dsa"``.
        config_path: Optional path to the YAML config. Defaults to the
            bundled ``configs/dsa.yaml``.
        download: Whether to download the archive when no segments are found.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`, e.g.
            ``cache_dir`` or ``dev``.

    Raises:
        FileNotFoundError: If no segment files are found and ``download`` is
            False.

    Examples:
        >>> from pyhealth.datasets import DSADataset
        >>> from pyhealth.tasks import DSAActivityClassification
        >>> dataset = DSADataset(root="/path/to/dsa", download=True)
        >>> dataset.stats()
        >>> samples = dataset.set_task(
        ...     DSAActivityClassification(target_sensor="left_arm")
        ... )
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        download: bool = False,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "dsa.yaml")
        self.root = str(root)
        self.download = download
        self.prepare_metadata()
        super().__init__(
            root=self.root,
            tables=["segments"],
            dataset_name=f"{dataset_name or 'dsa'}_{self._metadata_cache_key()}",
            config_path=config_path,
            **kwargs,
        )

    def _find_segments(self) -> list[dict[str, object]]:
        """Finds every ``aNN/pN/sNN.txt`` segment file below ``root``.

        Returns:
            One metadata row per segment, sorted by subject, activity and
            segment number.
        """
        rows: list[dict[str, object]] = []
        for path in Path(self.root).rglob("s*.txt"):
            parts = path.parts[-3:]
            if len(parts) < 3:
                continue
            a = re.fullmatch(r"a(\d{2})", parts[0])
            p = re.fullmatch(r"p(\d+)", parts[1])
            s = re.fullmatch(r"s(\d{2})\.txt", parts[2])
            if not (a and p and s):
                continue
            activity_id, subject, segment = int(a[1]), int(p[1]), int(s[1])
            rows.append(
                {
                    "patient_id": f"p{subject}",
                    "record_id": f"a{activity_id:02d}_p{subject}_s{segment:02d}",
                    "activity_id": activity_id,
                    "activity": activity_name(activity_id),
                    "segment": segment,
                    "signal_file": str(path.resolve()),
                }
            )
        rows.sort(key=lambda r: (r["patient_id"], r["activity_id"], r["segment"]))
        return rows

    def _download(self) -> None:
        """Downloads and unzips the UCI archive into ``root``."""
        root = Path(self.root)
        root.mkdir(parents=True, exist_ok=True)
        archive = root / "dsa.zip"
        if not archive.exists():
            logger.info("Downloading DSA from %s", DSA_URL)
            urllib.request.urlretrieve(DSA_URL, archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(root)

    def prepare_metadata(self) -> None:
        """Writes ``dsa-pyhealth.csv`` listing every segment file.

        The CSV is rebuilt when it is missing or lists a file that no longer
        exists, so moving the dataset folder is safe.

        Raises:
            FileNotFoundError: If no segment files are found and ``download``
                is False.
        """
        csv_path = Path(self.root) / METADATA_FILE
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if set(METADATA_COLUMNS) <= set(df.columns) and len(df) and all(
                    Path(f).is_file() for f in df["signal_file"]
                ):
                    return
            except (pd.errors.ParserError, pd.errors.EmptyDataError, OSError):
                pass
        rows = self._find_segments()
        if not rows and self.download:
            self._download()
            rows = self._find_segments()
        if not rows:
            raise FileNotFoundError(
                f"No DSA segment files (aNN/pN/sNN.txt) found under {self.root}. "
                "Pass download=True to fetch the dataset."
            )
        pd.DataFrame(rows, columns=METADATA_COLUMNS).to_csv(csv_path, index=False)
        logger.info("Wrote DSA metadata for %d segments to %s", len(rows), csv_path)

    def _metadata_cache_key(self) -> str:
        """Fingerprints the metadata CSV so caches follow its content.

        Returns:
            The first 10 hex digits of the CSV's SHA-1.
        """
        data = (Path(self.root) / METADATA_FILE).read_bytes()
        return hashlib.sha1(data).hexdigest()[:10]

    @property
    def default_task(self) -> DSAActivityClassification:
        """The default task: left-arm activity classification.

        Returns:
            A :class:`~pyhealth.tasks.DSAActivityClassification`.
        """
        return DSAActivityClassification()
