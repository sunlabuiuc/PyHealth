"""PECARN pediatric head-trauma public use dataset loader."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from filelock import FileLock

from .base_dataset import BaseDataset
from .imaging.io import _resolve_metadata_dir

logger = logging.getLogger(__name__)

PECARN_DATA_URL = "https://pecarn.org/datasets/"
DEFAULT_PECARN_FILENAMES: tuple[str, ...] = (
    "TBI PUD 10-08-2013.csv",
    "TBI_PUD_10-08-2013.csv",
    "tbi_pud.csv",
    "pecarn_tbi.csv",
)

_METADATA_FILE = "pecarn-head-trauma-pyhealth.csv"
_MARKER_FILE = "pecarn-head-trauma-source.txt"

PECARN_CANONICAL_COLUMNS: tuple[str, ...] = (
    "PatNum",
    "AgeInMonth",
    "AgeinYears",
    "AgeTwoPlus",
    "Gender",
    "Race",
    "Ethnicity",
    "GCSEye",
    "GCSVerbal",
    "GCSMotor",
    "GCSTotal",
    "GCSGroup",
    "AMS",
    "AMSAgitated",
    "AMSSleep",
    "AMSSlow",
    "AMSRepeat",
    "AMSOth",
    "SFxPalp",
    "SFxPalpDep",
    "SFxBas",
    "SFxBasHem",
    "SFxBasOto",
    "SFxBasPer",
    "SFxBasRet",
    "SFxBasRhi",
    "Hema",
    "HemaLoc",
    "HemaSize",
    "LOCSeparate",
    "LocLen",
    "InjuryMech",
    "High_impact_InjSev",
    "ActNorm",
    "HA_verb",
    "HASeverity",
    "HAStart",
    "Vomit",
    "VomitNbr",
    "VomitStart",
    "VomitLast",
    "Amnesia_verb",
    "Seiz",
    "SeizOccur",
    "SeizLen",
    "Dizzy",
    "FontBulg",
    "Clav",
    "ClavFace",
    "ClavNeck",
    "ClavFro",
    "ClavOcc",
    "ClavPar",
    "ClavTem",
    "NeuroD",
    "NeuroDMotor",
    "NeuroDSensory",
    "NeuroDCranial",
    "NeuroDReflex",
    "NeuroDOth",
    "OSI",
    "Drugs",
    "Intubated",
    "Paralyzed",
    "Sedated",
    "CTDone",
    "EDCT",
    "PosCT",
    "PosIntFinal",
    "HospHead",
    "HospHeadPosCT",
    "Intub24Head",
    "Neurosurgery",
    "DeathTBI",
    "EDDisposition",
    "Observed",
)
"""Canonical PECARN TBI Public Use Dataset columns exported to metadata CSV."""

_CANONICAL_BY_LOWER: dict[str, str] = {
    col.lower(): col for col in PECARN_CANONICAL_COLUMNS
}


def _format_patient_id(raw_patnum: Any, row_idx: int) -> str:
    """Format a deterministic patient identifier from ``PatNum`` or row index."""
    if raw_patnum is not None and not (
        isinstance(raw_patnum, float) and math.isnan(raw_patnum)
    ):
        text = str(raw_patnum).strip()
        if text and text.lower() not in ("na", "nan", "none"):
            try:
                num = float(text)
                if math.isfinite(num) and num.is_integer():
                    return f"pat_{int(num):06d}"
            except ValueError:
                pass
            return f"pat_{text}"
    return f"row_{row_idx:06d}"


class PECARNHeadTraumaDataset(BaseDataset):
    """Pediatric blunt head-trauma dataset following the PECARN TBI PUD schema.

    Loads a user's locally obtained copy of the Pediatric Emergency Care
    Applied Research Network (PECARN) traumatic brain injury Public Use Dataset
    (``TBI PUD 10-08-2013.csv``, 43,399 pediatric emergency department
    encounters, ages 0-18 years; Kuppermann et al., *The Lancet* 2009).

    Data-use agreement notice:
        The PECARN TBI Public Use Dataset is distributed under a Data Use
        Agreement through https://pecarn.org/datasets/. This class **never**
        downloads, bundles, or redistributes patient records; callers must
        request their own copy and pass its local directory via ``root``. Note
        that the PECARN data-use agreement bars using the study name in paper
        titles.

    Each encounter row becomes one ``head_trauma`` event. ``PatNum`` maps to a
    zero-padded ``patient_id`` (``pat_<PatNum:06d>``) when present and falls
    back to ``row_<index:06d>`` otherwise. Official PECARN skip-logic and
    non-verbal codes (``92`` = Not Applicable, ``91`` = Pre-verbal/non-verbal)
    are preserved verbatim in the derived metadata CSV so downstream tasks and
    clinical decision rules can distinguish conditional skip-logic from true
    missingness. Derived metadata is written strictly to ``metadata_dir`` under
    the PyHealth cache and never modifies ``root``.

    Getting the data:
        - Source: https://pecarn.org/datasets/ (TBI Public Use Dataset).
        - Access: Free upon Data Use Agreement submission at pecarn.org.
        - ``root`` layout::

              pecarn_tbi/                       <- root
                  TBI PUD 10-08-2013.csv        (or filename via csv_filename)

    Citation:
        Kuppermann, N., Holmes, J. F., Dayan, P. S., Hoyle, J. D., Jr.,
        Atabaki, S. M., Holubkov, R., Nadel, F. M., Monroe, D., Stanley, R. M.,
        Borgialli, D. A., Badawy, M. K., Schunk, J. E., Quayle, K. S., Mahajan,
        P., Lichenstein, R., Lillis, K. A., Tunik, M. G., Jacobs, E. S.,
        Callahan, J. M., Gorelick, M. H., Glass, T. F., Lee, L. K., Bachman,
        M. C., Cooper, A., Powell, E. C., Gerardi, M. J., Melville, K. A.,
        Muizelaar, J. P., Wisner, D. H., Zuspan, S. J., Dean, J. M., &
        Wootton-Gorges, S. L. (2009). Identification of children at very low
        risk of clinically-important brain injuries after head trauma: a
        prospective cohort study. *The Lancet*, 374(9696), 1160-1170.
        https://doi.org/10.1016/S0140-6736(09)61558-0

    Args:
        root: Local directory containing the user's PECARN TBI PUD CSV file.
        csv_filename: Optional filename inside ``root`` (or explicit path) if
            the CSV does not use one of :data:`DEFAULT_PECARN_FILENAMES`.
        dataset_name: Optional dataset name override.
        config_path: Optional YAML table configuration path.
        cache_dir: Directory for processed caches.
        metadata_dir: Directory for the derived metadata CSV.
        num_workers: Number of dataset processing workers.
        dev: Limit cohort to 1000 patients for quick development runs.
        refresh_metadata: Rebuild the derived metadata CSV unconditionally.

    Examples:
        >>> from pyhealth.datasets import PECARNHeadTraumaDataset
        >>> PECARNHeadTraumaDataset.default_dataset_name
        'pecarn_head_trauma'
        >>> ds = PECARNHeadTraumaDataset(  # doctest: +SKIP
        ...     root="/path/to/pecarn_tbi"
        ... )
    """

    default_dataset_name = "pecarn_head_trauma"
    default_table = "head_trauma"

    def __init__(
        self,
        root: str | Path,
        csv_filename: str | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        self.source_root = Path(root).expanduser().resolve()
        self.csv_filename = csv_filename
        self.source_csv_path = self._resolve_source_csv()

        name = dataset_name or self.default_dataset_name
        self.metadata_dir = (
            Path(metadata_dir).expanduser().resolve()
            if metadata_dir is not None
            else _resolve_metadata_dir(cache_dir, name)
        )
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_path = self.metadata_dir / _METADATA_FILE
        self._source_key = self._compute_source_key()
        marker = self.metadata_dir / _MARKER_FILE
        with FileLock(str(self.metadata_path) + ".lock"):
            current = (
                marker.read_text(encoding="utf-8").strip()
                if marker.exists()
                else None
            )
            if (
                refresh_metadata
                or not self.metadata_path.exists()
                or current != self._source_key
            ):
                self.prepare_metadata()
                marker.write_text(self._source_key, encoding="utf-8")

        if config_path is None:
            config_path = str(
                Path(__file__).parent / "configs" / "pecarn_head_trauma.yaml"
            )
        super().__init__(
            root=str(self.metadata_dir),
            tables=[self.default_table],
            dataset_name=name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def _resolve_source_csv(self) -> Path:
        """Locate the user's PECARN TBI CSV inside ``source_root``."""
        if self.csv_filename is not None:
            explicit = Path(self.csv_filename).expanduser()
            cand = (
                explicit.resolve()
                if explicit.is_absolute()
                else (self.source_root / explicit).resolve()
            )
            if cand.is_file():
                return cand
            raise FileNotFoundError(
                f"PECARN CSV file not found at {cand}. Request the TBI Public "
                f"Use Dataset under its Data Use Agreement at {PECARN_DATA_URL}."
            )

        if self.source_root.is_file() and self.source_root.suffix.lower() == ".csv":
            return self.source_root

        for fname in DEFAULT_PECARN_FILENAMES:
            cand = self.source_root / fname
            if cand.is_file():
                return cand

        if self.source_root.is_dir():
            csv_files = sorted(
                p for p in self.source_root.iterdir()
                if p.is_file() and p.suffix.lower() == ".csv"
            )
            if len(csv_files) == 1:
                return csv_files[0]
            if len(csv_files) > 1:
                names = ", ".join(p.name for p in csv_files)
                raise FileNotFoundError(
                    f"Multiple CSV files found in {self.source_root} ({names}). "
                    "Pass csv_filename=... to select the PECARN TBI PUD file."
                )

        raise FileNotFoundError(
            f"No PECARN TBI Public Use Dataset CSV found in {self.source_root}. "
            f"Request your own copy under the PECARN Data Use Agreement at "
            f"{PECARN_DATA_URL} and place 'TBI PUD 10-08-2013.csv' in {self.source_root}."
        )

    def _compute_source_key(self) -> str:
        """Build a fingerprint of the resolved source CSV."""
        st = self.source_csv_path.stat()
        return (
            f"path={self.source_csv_path}|size={st.st_size}|"
            f"mtime_ns={st.st_mtime_ns}"
        )

    def _read_source_dataframe(self) -> pd.DataFrame:
        """Read and normalize column names of the local PECARN PUD CSV."""
        df = pd.read_csv(self.source_csv_path, low_memory=False)
        rename_map: dict[str, str] = {}
        seen_targets: set[str] = set()
        for col in df.columns:
            cleaned = str(col).strip()
            canonical = _CANONICAL_BY_LOWER.get(cleaned.lower())
            if canonical is not None and canonical not in seen_targets:
                rename_map[col] = canonical
                seen_targets.add(canonical)
            elif cleaned != col:
                rename_map[col] = cleaned
        if rename_map:
            df = df.rename(columns=rename_map)
        return df

    def prepare_metadata(self) -> None:
        """Write the normalized metadata CSV to ``metadata_dir``.

        Examples:
            >>> ds = PECARNHeadTraumaDataset(  # doctest: +SKIP
            ...     root="/path/to/pecarn_tbi"
            ... )
            >>> ds.prepare_metadata()  # doctest: +SKIP
        """
        df = self._read_source_dataframe().reset_index(drop=True)
        if "PosIntFinal" not in df.columns and "PosCT" not in df.columns:
            raise ValueError(
                f"Source table {self.source_csv_path} lacks expected PECARN "
                "outcome columns ('PosIntFinal' or 'PosCT')."
            )

        pat_series = df["PatNum"] if "PatNum" in df.columns else [np.nan] * len(df)
        patient_ids = [
            _format_patient_id(raw_id, idx)
            for idx, raw_id in enumerate(pat_series)
        ]

        out = pd.DataFrame({"patient_id": patient_ids})
        for col in PECARN_CANONICAL_COLUMNS:
            if col in df.columns:
                out[col] = df[col].values
            else:
                out[col] = np.nan

        tmp_path = self.metadata_path.with_suffix(".csv.tmp")
        out.to_csv(tmp_path, index=False)
        tmp_path.replace(self.metadata_path)
        logger.info(
            "Prepared PECARN head-trauma metadata (%d rows) at %s",
            len(out),
            self.metadata_path,
        )
