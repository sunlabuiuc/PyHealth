"""Regensburg Pediatric Appendicitis dataset (UCI 938 / Zenodo 7711412)."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from filelock import FileLock

from ..utils import download_file
from .base_dataset import BaseDataset
from .imaging.io import _download_archives, _resolve_metadata_dir

if TYPE_CHECKING:
    from ..tasks.regensburg_pediatric_appendicitis import PediatricAppendicitisTask

logger = logging.getLogger(__name__)

UCI_938_CSV_URL = "https://archive.ics.uci.edu/static/public/938/data.csv"
ZENODO_XLSX_URL = "https://zenodo.org/records/7711412/files/app_data.xlsx?download=1"
ZENODO_US_ZIP_URL = (
    "https://zenodo.org/records/7711412/files/US_Pictures.zip?download=1"
)

_XLSX_FILE = "app_data.xlsx"
_CSV_FILE = "data.csv"
_US_DIR = "US_Pictures"
_METADATA_FILE = "regensburg-pediatric-appendicitis-pyhealth.csv"
_MARKER_FILE = "regensburg-pediatric-appendicitis-source.txt"
_IMAGE_SUFFIXES = (".bmp", ".png", ".jpg", ".jpeg")
_US_VIEW_RE = re.compile(r"^(\d+)\.(\d+)(?:\D|$)")

REGENSBURG_TABULAR_COLUMNS: tuple[str, ...] = (
    "Age",
    "BMI",
    "Sex",
    "Height",
    "Weight",
    "Length_of_Stay",
    "Management",
    "Severity",
    "Diagnosis_Presumptive",
    "Diagnosis",
    "Alvarado_Score",
    "Pediatric_Appendicitis_Score",
    "Appendix_on_US",
    "Appendix_Diameter",
    "Migratory_Pain",
    "Lower_Right_Abd_Pain",
    "Contralateral_Rebound_Tenderness",
    "Coughing_Pain",
    "Nausea",
    "Loss_of_Appetite",
    "Body_Temperature",
    "WBC_Count",
    "Neutrophil_Percentage",
    "Segmented_Neutrophils",
    "Neutrophilia",
    "RBC_Count",
    "Hemoglobin",
    "RDW",
    "Thrombocyte_Count",
    "Ketones_in_Urine",
    "RBC_in_Urine",
    "WBC_in_Urine",
    "CRP",
    "Dysuria",
    "Stool",
    "Peritonitis",
    "Psoas_Sign",
    "Ipsilateral_Rebound_Tenderness",
    "US_Performed",
    "US_Number",
    "Free_Fluids",
    "Appendix_Wall_Layers",
    "Target_Sign",
    "Appendicolith",
    "Perfusion",
    "Perforation",
    "Surrounding_Tissue_Reaction",
    "Appendicular_Abscess",
    "Abscess_Location",
    "Pathological_Lymph_Nodes",
    "Lymph_Nodes_Location",
    "Bowel_Wall_Thickening",
    "Conglomerate_of_Bowel_Loops",
    "Ileus",
    "Coprostasis",
    "Meteorism",
    "Enteritis",
    "Gynecological_Findings",
)
"""Canonical tabular columns exported to the PyHealth metadata CSV."""


def _col_ref_to_index(cell_ref: str) -> int:
    """Convert an Excel cell reference such as ``'BD1'`` to 0-based column index."""
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return max(idx - 1, 0)


def _safe_xml_fromstring(raw: bytes) -> ET.Element:
    """Parse OpenXML bytes after rejecting DOCTYPE or ENTITY declarations."""
    lowered = raw.lower()
    if b"<!doctype" in lowered or b"<!entity" in lowered:
        raise ValueError("Refusing to parse workbook XML with DOCTYPE/ENTITY.")
    return ET.fromstring(raw)


def _read_xlsx_first_sheet(path: Path) -> pd.DataFrame:
    """Read the first worksheet of ``app_data.xlsx`` using the Python stdlib.

    ``openpyxl`` is not a required PyHealth dependency, so this helper parses
    the OpenXML workbook directly via :mod:`zipfile` and :mod:`xml.etree`.
    """
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    rel_attr = (
        "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id"
    )
    with zipfile.ZipFile(path) as zf:
        shared: list[str] = []
        if "xl/sharedStrings.xml" in zf.namelist():
            sroot = _safe_xml_fromstring(zf.read("xl/sharedStrings.xml"))
            for si in sroot.findall("m:si", ns):
                shared.append("".join(t.text or "" for t in si.findall(".//m:t", ns)))
        wb = _safe_xml_fromstring(zf.read("xl/workbook.xml"))
        rels = _safe_xml_fromstring(zf.read("xl/_rels/workbook.xml.rels"))
        rel_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels}
        first_sheet = wb.find(".//m:sheets/m:sheet", ns)
        if first_sheet is None or rel_attr not in first_sheet.attrib:
            raise ValueError(f"Workbook {path} contains no readable worksheet.")
        target = rel_map[first_sheet.attrib[rel_attr]].lstrip("/")
        if not target.startswith("xl/"):
            target = f"xl/{target}"
        ws = _safe_xml_fromstring(zf.read(target))

    parsed_rows: list[dict[int, Any]] = []
    for row_el in ws.findall(".//m:sheetData/m:row", ns):
        row_values: dict[int, Any] = {}
        for fallback_idx, cell in enumerate(row_el.findall("m:c", ns)):
            r_attr = cell.attrib.get("r")
            col_idx = _col_ref_to_index(r_attr) if r_attr else fallback_idx
            ctype = cell.attrib.get("t", "")
            if ctype == "inlineStr":
                val: Any = "".join(t.text or "" for t in cell.findall(".//m:t", ns))
            else:
                v_el = cell.find("m:v", ns)
                if v_el is None or v_el.text is None:
                    val = np.nan
                elif ctype == "s":
                    val = shared[int(v_el.text)]
                elif ctype == "b":
                    val = bool(int(v_el.text))
                elif ctype == "str":
                    val = v_el.text
                else:
                    raw_text = v_el.text.strip()
                    try:
                        num = float(raw_text)
                        val = (
                            int(num)
                            if num.is_integer()
                            and "." not in raw_text
                            and "e" not in raw_text.lower()
                            else num
                        )
                    except ValueError:
                        val = raw_text
            row_values[col_idx] = val
        parsed_rows.append(row_values)

    if not parsed_rows:
        raise ValueError(f"Worksheet in {path} is empty.")
    header_map = {
        col_idx: str(name).strip()
        for col_idx, name in sorted(parsed_rows[0].items())
        if name is not None
        and not (isinstance(name, float) and math.isnan(name))
        and str(name).strip()
    }
    if not header_map:
        raise ValueError(f"Worksheet in {path} has no column headers.")
    ordered_cols = sorted(header_map)
    headers = [header_map[col_idx] for col_idx in ordered_cols]
    records = [
        [row.get(col_idx, np.nan) for col_idx in ordered_cols]
        for row in parsed_rows[1:]
    ]
    df = pd.DataFrame(records, columns=headers)
    return df.replace({"": np.nan, "NA": np.nan})


def _index_ultrasound_images(us_root: Path) -> dict[int, list[str]]:
    """Group ultrasound view files under ``us_root`` by integer ``US_Number``.

    Filenames follow ``<us_number>.<view_idx> <optional_description>.<ext>``.
    Exact ``.png.bmp`` re-saves of an existing ``.png`` view in the same folder
    are skipped so a view is not duplicated.
    """
    if not us_root.is_dir():
        return {}
    all_files: list[Path] = []
    for dirpath, _, filenames in os.walk(us_root):
        for fname in filenames:
            if fname.lower().endswith(_IMAGE_SUFFIXES):
                all_files.append(Path(dirpath, fname).resolve())
    seen_names = {(p.parent, p.name) for p in all_files}
    grouped: dict[int, list[tuple[int, str, str]]] = defaultdict(list)
    for img_path in sorted(all_files):
        if img_path.name.lower().endswith(".png.bmp"):
            png_equiv = img_path.name[:-4]
            if (img_path.parent, png_equiv) in seen_names:
                continue
        match = _US_VIEW_RE.match(img_path.name)
        if match is None:
            continue
        us_num = int(match.group(1))
        view_idx = int(match.group(2))
        grouped[us_num].append((view_idx, img_path.name, str(img_path)))
    return {
        us_num: [entry[2] for entry in sorted(entries)]
        for us_num, entries in grouped.items()
    }


class RegensburgPediatricAppendicitisDataset(BaseDataset):
    """Regensburg Pediatric Appendicitis clinical + ultrasound dataset (UCI 938).

    782 pediatric admissions (ages 0-18 years) evaluated for suspected acute
    appendicitis at Children's Hospital St. Hedwig in Regensburg, Germany
    (2016-2021). Each record includes admission demographics, physical
    examination signs, routine blood and urine laboratory tests, both
    clinician-recorded bedside scores (``Alvarado_Score`` and
    ``Pediatric_Appendicitis_Score``), structured abdominal ultrasound
    findings, three clinical targets (``Diagnosis``, ``Management`` and
    ``Severity``), and optional multi-view B-mode / Doppler ultrasound images
    in ``US_Pictures/`` (1-15 views per imaged patient).

    Each admission row becomes one ``appendicitis`` event. When ``US_Number``
    is present, ``patient_id`` is zero-padded to four digits as
    ``us_<US_Number:04d>`` (for example ``us_0101``) so any duplicate
    examination numbers stay in the same split under
    :class:`~pyhealth.datasets.PatientSplit`; rows without ``US_Number``
    receive ``row_<index:04d>`` (for example ``row_0000``). The raw Excel typo
    ``Paedriatic_Appendicitis_Score`` is normalized to
    ``Pediatric_Appendicitis_Score``. Derived metadata is written only to
    ``metadata_dir`` under the PyHealth cache, never into ``root``.

    Getting the data:
        - Source: UCI Machine Learning Repository ID 938
          (https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis)
          for the tabular data, and Zenodo
          (https://doi.org/10.5281/zenodo.7711412, concept DOI
          https://doi.org/10.5281/zenodo.7669214) for ``app_data.xlsx`` plus
          ``US_Pictures.zip``.
        - Access: open public release; no account or data-use agreement.
        - ``root`` layout::

              regensburg_appendicitis/          <- root
                  app_data.xlsx                 (or data.csv from UCI 938)
                  US_Pictures/                  (optional, from Zenodo)
                      1.1 RLQ_Pathological Lymphnodes.png
                      100.1 App_M.bmp ...

          Passing ``download=True`` downloads ``data.csv`` from UCI 938 when
          neither ``app_data.xlsx`` nor ``data.csv`` is present; passing
          ``download_ultrasound=True`` with ``download=True`` also downloads
          and extracts ``US_Pictures.zip`` from Zenodo.

    Licence:
        UCI 938 tabular release: CC BY 4.0
        (https://creativecommons.org/licenses/by/4.0/).
        Zenodo multimodal release (7711412): CC BY-NC 4.0
        (https://creativecommons.org/licenses/by-nc/4.0/).

    Citation:
        Marcinkevics, R., Reis Wolfertstetter, P., Klimiene, U., Chin-Cheong,
        K., Paschke, A., Zerres, J., Denzinger, M., Niederberger, D.,
        Wellmann, S., Ozkan, E., Knorr, C., & Vogt, J. E. (2023). Regensburg
        Pediatric Appendicitis Dataset (1.02) [Data set]. Zenodo.
        https://doi.org/10.5281/zenodo.7711412

    Args:
        root: Directory containing ``app_data.xlsx`` or ``data.csv``, and
            optionally ``US_Pictures/``.
        download: Download missing tabular data into ``root``.
        download_ultrasound: When ``download=True``, also fetch and extract
            ``US_Pictures.zip`` from Zenodo if ``US_Pictures/`` is absent.
        dataset_name: Optional dataset name override.
        config_path: Optional YAML table configuration path.
        cache_dir: Directory for processed caches.
        metadata_dir: Directory for the derived metadata CSV.
        num_workers: Number of dataset processing workers.
        dev: Limit cohort to 1000 patients (full dataset has 782).
        refresh_metadata: Rebuild the derived metadata CSV unconditionally.

    Examples:
        >>> from pyhealth.datasets import RegensburgPediatricAppendicitisDataset
        >>> RegensburgPediatricAppendicitisDataset.default_dataset_name
        'regensburg_pediatric_appendicitis'
        >>> ds = RegensburgPediatricAppendicitisDataset(  # doctest: +SKIP
        ...     root="/path/to/regensburg_appendicitis"
        ... )
    """

    default_dataset_name = "regensburg_pediatric_appendicitis"
    default_table = "appendicitis"

    def __init__(
        self,
        root: str | Path,
        download: bool = False,
        download_ultrasound: bool = False,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | None = None,
        metadata_dir: str | None = None,
        num_workers: int = 1,
        dev: bool = False,
        refresh_metadata: bool = False,
    ) -> None:
        self.source_root = Path(root).expanduser().resolve()
        self.download_ultrasound = bool(download_ultrasound)
        if download:
            self._download()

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
                Path(__file__).parent
                / "configs"
                / "regensburg_pediatric_appendicitis.yaml"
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

    def _compute_source_key(self) -> str:
        """Build a fingerprint of the tabular file and ultrasound directory."""
        xlsx_path = self.source_root / _XLSX_FILE
        csv_path = self.source_root / _CSV_FILE
        tab_sig = "missing"
        for cand in (xlsx_path, csv_path):
            if cand.is_file():
                st = cand.stat()
                tab_sig = f"{cand.name}:{st.st_size}:{st.st_mtime_ns}"
                break
        us_dir = self.source_root / _US_DIR
        us_names: list[str] = []
        if us_dir.is_dir():
            for dirpath, _, filenames in os.walk(us_dir):
                for fname in filenames:
                    if fname.lower().endswith(_IMAGE_SUFFIXES):
                        rel = Path(dirpath, fname).relative_to(us_dir).as_posix()
                        us_names.append(rel)
        us_hash = hashlib.sha256("\n".join(sorted(us_names)).encode()).hexdigest()[:16]
        return f"root={self.source_root}|tab={tab_sig}|us={len(us_names)}:{us_hash}"

    def _download(self) -> None:
        """Download missing tabular data and optional ultrasound archive."""
        self.source_root.mkdir(parents=True, exist_ok=True)
        xlsx_path = self.source_root / _XLSX_FILE
        csv_path = self.source_root / _CSV_FILE
        if not xlsx_path.is_file() and not csv_path.is_file():
            download_file(UCI_938_CSV_URL, str(csv_path))
        us_dir = self.source_root / _US_DIR
        if self.download_ultrasound and not us_dir.is_dir():
            _download_archives(
                [ZENODO_US_ZIP_URL],
                us_dir,
                archive_type="zip",
                expected=["."],
                extract_to_parent=True,
            )

    def _read_source_dataframe(self) -> pd.DataFrame:
        """Load ``app_data.xlsx`` or ``data.csv`` from ``source_root``."""
        xlsx_path = self.source_root / _XLSX_FILE
        csv_path = self.source_root / _CSV_FILE
        if xlsx_path.is_file():
            df = _read_xlsx_first_sheet(xlsx_path)
        elif csv_path.is_file():
            df = pd.read_csv(csv_path)
        else:
            raise FileNotFoundError(
                f"Neither {_XLSX_FILE} nor {_CSV_FILE} found in {self.source_root}. "
                f"Download from {UCI_938_CSV_URL} or {ZENODO_XLSX_URL}, or pass "
                "download=True."
            )
        if "Paedriatic_Appendicitis_Score" in df.columns and (
            "Pediatric_Appendicitis_Score" not in df.columns
        ):
            col_map = {
                "Paedriatic_Appendicitis_Score": "Pediatric_Appendicitis_Score"
            }
            df = df.rename(columns=col_map)
        return df

    def prepare_metadata(self) -> None:
        """Write the normalized metadata CSV to ``metadata_dir``.

        Examples:
            >>> ds = RegensburgPediatricAppendicitisDataset(  # doctest: +SKIP
            ...     root="/path/to/regensburg_appendicitis"
            ... )
            >>> ds.prepare_metadata()  # doctest: +SKIP
        """
        df = self._read_source_dataframe().reset_index(drop=True)
        if "Diagnosis" not in df.columns and "Management" not in df.columns:
            raise ValueError(
                f"Source table in {self.source_root} lacks expected outcome columns."
            )
        us_index = _index_ultrasound_images(self.source_root / _US_DIR)
        patient_ids: list[str] = []
        us_paths_col: list[str] = []
        us_counts_col: list[int] = []
        us_numbers = (
            df["US_Number"]
            if "US_Number" in df.columns
            else [np.nan] * len(df)
        )
        for row_idx, raw_us in enumerate(us_numbers):
            us_int: int | None = None
            if raw_us is not None and not pd.isna(raw_us):
                try:
                    us_int = int(float(raw_us))
                except (TypeError, ValueError):
                    us_int = None
            if us_int is not None:
                patient_ids.append(f"us_{us_int:04d}")
                matched_paths = us_index.get(us_int, [])
            else:
                patient_ids.append(f"row_{row_idx:04d}")
                matched_paths = []
            us_paths_col.append(json.dumps(matched_paths))
            us_counts_col.append(len(matched_paths))

        out = pd.DataFrame({"patient_id": patient_ids})
        for col in REGENSBURG_TABULAR_COLUMNS:
            out[col] = df[col] if col in df.columns else np.nan
        out["ultrasound_paths"] = us_paths_col
        out["ultrasound_count"] = us_counts_col
        out.to_csv(self.metadata_path, index=False)
        logger.info(
            "Wrote %d Regensburg appendicitis admissions (%d with ultrasound) to %s",
            len(out),
            sum(1 for c in us_counts_col if c > 0),
            self.metadata_path,
        )

    @property
    def default_task(self) -> PediatricAppendicitisTask:
        """Return the default :class:`~pyhealth.tasks.PediatricAppendicitisTask`.

        Examples:
            >>> ds = RegensburgPediatricAppendicitisDataset(  # doctest: +SKIP
            ...     root="/path/to/regensburg_appendicitis"
            ... )
            >>> ds.default_task.target  # doctest: +SKIP
            'diagnosis'
        """
        from ..tasks.regensburg_pediatric_appendicitis import PediatricAppendicitisTask

        return PediatricAppendicitisTask()
