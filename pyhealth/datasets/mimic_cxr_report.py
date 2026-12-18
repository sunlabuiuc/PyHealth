"""PyHealth dataset pairing MIMIC-CXR chest X-rays with their report findings.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)

Dataset links:
    Images and metadata: https://physionet.org/content/mimic-cxr-jpg/2.1.0/
    Free-text reports: https://physionet.org/content/mimic-cxr/2.1.0/
    (``mimic-cxr-reports.zip``)

Dataset paper: (please cite if you use this dataset)
    Alistair E. W. Johnson, Tom J. Pollard, Seth J. Berkowitz, et al.
    "MIMIC-CXR, a de-identified publicly available database of chest
    radiographs with free-text reports." Scientific Data 6, 317 (2019).

Paper reproduced with this dataset:
    William Boag, Tzu-Ming Harry Hsu, Matthew McDermott, Gabriela Berner,
    Emily Alsentzer, and Peter Szolovits. "Baselines for Chest X-Ray Report
    Generation." Proceedings of the Machine Learning for Health NeurIPS
    Workshop, PMLR 116:126-140, 2020.
    https://proceedings.mlr.press/v116/boag20a.html

Description:
    :class:`~pyhealth.datasets.MIMIC4CXRDataset` loads the MIMIC-CXR-JPG image
    metadata and CheXpert labels but no report text. This dataset adds the
    *findings* section of each study's free-text report, which is the target
    of report generation, and applies the cohort rules of Boag et al.: one
    view position (AP by default), one image per study and only studies whose
    report has a non-empty findings section. Section headers are found as in
    the authors' ``report_parser.py``: a line-start title followed by a colon.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from .base_dataset import BaseDataset
from .metadata_csv import (
    metadata_csv_exists,
    resolve_metadata_root,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

_DATASET_KEY = "mimic_cxr_report"

REPORTS_CSV = "mimic-cxr-report-pyhealth.csv"
"""Name of the table written by :func:`prepare_mimic_cxr_report`."""

METADATA_CSV = "mimic-cxr-2.0.0-metadata.csv.gz"
"""MIMIC-CXR-JPG metadata file read from ``root``."""

_SETTINGS_JSON = "mimic-cxr-report-pyhealth.json"
_REQUIRED_COLUMNS = (
    "dicom_id",
    "subject_id",
    "study_id",
    "ViewPosition",
    "StudyDate",
    "StudyTime",
)
_OUTPUT_COLUMNS = (
    "subject_id",
    "study_id",
    "dicom_id",
    "studydate",
    "studytime",
    "viewposition",
    "image_path",
    "findings",
)
_SECTION_HEADER = re.compile(r"^(?P<title>[ \w()]+):", re.MULTILINE)


def parse_findings(report: str) -> str:
    """Returns the findings section of a radiology report, or ``""``.

    A section starts at a line-start title followed by a colon (``FINDINGS:``)
    and runs to the next such title, matching the authors' report parser.
    Titles are compared case-insensitively and whitespace is collapsed. The
    de-identification placeholders (``___``) are kept.

    Args:
        report: Full text of one report.

    Returns:
        The findings text on one line, or an empty string when the report has
        no findings section or it is empty.

    Examples:
        >>> text = "INDICATION: cough\\n FINDINGS:\\n Lungs are\\n clear.\\n"
        >>> parse_findings(text + " IMPRESSION: Normal.")
        'Lungs are clear.'
        >>> parse_findings("IMPRESSION: Normal.")
        ''
    """
    matches = list(_SECTION_HEADER.finditer(report))
    for match, following in zip(matches, matches[1:] + [None]):
        if match.group("title").strip().lower() == "findings":
            end = following.start() if following is not None else len(report)
            return " ".join(report[match.end() : end].split())
    return ""


def _study_time(value: object) -> str:
    """Formats a StudyTime such as ``93012.5`` as six digits (``093012``)."""
    try:
        return f"{int(float(str(value))):06d}"
    except ValueError:
        return str(value)


def _image_path(root: Path, row: pd.Series) -> str:
    subject = str(row["subject_id"])
    return str(
        root
        / "files"
        / f"p{subject[:2]}"
        / f"p{subject}"
        / f"s{row['study_id']}"
        / f"{row['dicom_id']}.jpg"
    )


def _report_path(report_root: Path, subject: str, study: str) -> Path:
    return report_root / "files" / f"p{subject[:2]}" / f"p{subject}" / f"s{study}.txt"


def prepare_mimic_cxr_report(
    root: str | Path,
    report_root: str | Path | None = None,
    views: Sequence[str] | None = ("AP",),
    require_images: bool = True,
) -> Path:
    """Builds the ``reports`` table: one row per study with its findings.

    Steps: keep images whose ``ViewPosition`` is in ``views``; optionally keep
    only images present on disk; keep the first remaining image of each study
    (this stands in for the paper's removal of brightness/contrast duplicates);
    read each study's report and keep studies with non-empty findings.

    Args:
        root: The MIMIC-CXR-JPG directory, holding ``files/`` and
            ``mimic-cxr-2.0.0-metadata.csv.gz``.
        report_root: The directory holding the unzipped reports
            (``files/pXX/pXXXXXXXX/sXXXXXXXX.txt``). Defaults to ``root``.
        views: View positions to keep, e.g. ``("AP",)`` or ``("AP", "PA")``.
            ``None`` keeps every view.
        require_images: Drop images whose JPG is not on disk, for example when
            only a subset was downloaded.

    Returns:
        Path of the CSV written, in ``root`` or, when ``root`` is read-only,
        under ``~/.cache/pyhealth/mimic_cxr_report``.

    Raises:
        FileNotFoundError: If the metadata file or the reports directory is
            missing.
        ValueError: If the metadata file lacks a required column.

    Examples:
        >>> from pyhealth.datasets.mimic_cxr_report import prepare_mimic_cxr_report
        >>> root = "/data/mimic-cxr-jpg/2.1.0"
        >>> csv_path = prepare_mimic_cxr_report(root)  # doctest: +SKIP
    """
    root = Path(root).expanduser()
    report_root = Path(report_root).expanduser() if report_root else root
    metadata_path = root / METADATA_CSV
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"{metadata_path} not found. Download it from "
            "https://physionet.org/content/mimic-cxr-jpg/2.1.0/"
        )
    if not (report_root / "files").is_dir():
        raise FileNotFoundError(
            f"No reports under {report_root / 'files'}. Unzip mimic-cxr-reports.zip "
            "from https://physionet.org/content/mimic-cxr/2.1.0/ there, or pass "
            "report_root."
        )
    metadata = pd.read_csv(metadata_path, dtype=str)
    missing = [col for col in _REQUIRED_COLUMNS if col not in metadata.columns]
    if missing:
        raise ValueError(f"{metadata_path} is missing columns: {missing}")

    images = metadata[list(_REQUIRED_COLUMNS)]
    if views is not None:
        images = images[images["ViewPosition"].isin(list(views))]
    images = images.assign(image_path=images.apply(lambda r: _image_path(root, r), 1))
    if require_images:
        images = images[images["image_path"].map(lambda p: Path(p).exists())]
    images = images.drop_duplicates("study_id", keep="first")

    findings, missing_reports = [], 0
    for subject, study in zip(images["subject_id"], images["study_id"]):
        path = _report_path(report_root, subject, study)
        if not path.exists():
            missing_reports += 1
            findings.append("")
            continue
        findings.append(parse_findings(path.read_text(errors="replace")))
    images = images.assign(findings=findings)
    if missing_reports:
        logger.warning(
            "%d studies have no report file and were skipped", missing_reports
        )
    kept = images[images["findings"] != ""]
    logger.info(
        "MIMIC-CXR reports: %d studies with images, %d with findings, %d patients",
        len(images),
        len(kept),
        kept["subject_id"].nunique(),
    )
    table = pd.DataFrame(
        {
            "subject_id": kept["subject_id"],
            "study_id": kept["study_id"],
            "dicom_id": kept["dicom_id"],
            "studydate": kept["StudyDate"],
            "studytime": kept["StudyTime"].map(_study_time),
            "viewposition": kept["ViewPosition"],
            "image_path": kept["image_path"],
            "findings": kept["findings"],
        },
        columns=list(_OUTPUT_COLUMNS),
    )
    return write_metadata_csv(table, root, _DATASET_KEY, REPORTS_CSV)


def _settings(
    root: str | Path,
    report_root: str | Path | None,
    views: Sequence[str] | None,
    require_images: bool,
) -> dict:
    return {
        "report_root": str(Path(report_root or root).expanduser().resolve()),
        "views": sorted(views) if views is not None else None,
        "require_images": require_images,
    }


def _settings_path(root: str | Path) -> Path:
    csv_dir = Path(resolve_metadata_root(root, _DATASET_KEY, REPORTS_CSV))
    return csv_dir / _SETTINGS_JSON


class MIMICCXRReportDataset(BaseDataset):
    """MIMIC-CXR chest X-rays paired with the findings of their reports.

    One table, ``reports``, keyed by ``subject_id`` and timestamped with the
    study date and time. Each event is one study with the attributes
    ``study_id``, ``dicom_id``, ``viewposition``, ``image_path`` (the JPG) and
    ``findings`` (the findings section on one line).

    Unlike :class:`~pyhealth.datasets.MIMIC4CXRDataset`, which loads image
    metadata and CheXpert labels, this dataset reads the free-text reports and
    applies the report-generation cohort of Boag et al. (2020): AP views only
    (configurable), one image per study, and studies with a non-empty findings
    section. The table is built once and written into ``root`` (or under
    ``~/.cache/pyhealth/mimic_cxr_report`` when ``root`` is read-only). It is
    rebuilt when ``views``, ``require_images`` or ``report_root`` change, or
    with ``refresh=True``, for example after downloading more images.

    Args:
        root: The MIMIC-CXR-JPG directory, holding ``files/`` and
            ``mimic-cxr-2.0.0-metadata.csv.gz``. Access needs PhysioNet
            credentials and the signed data use agreements of MIMIC-CXR and
            MIMIC-CXR-JPG.
        report_root: Directory holding the unzipped ``mimic-cxr-reports.zip``
            (``files/pXX/pXXXXXXXX/sXXXXXXXX.txt``). Defaults to ``root``.
        views: View positions to keep. Defaults to ``("AP",)`` as in the
            paper; ``None`` keeps every view.
        require_images: Keep only images present on disk, so a downloaded
            subset can be used. Defaults to True.
        refresh: Rebuild the table even if it exists.
        dataset_name: Name of the dataset. Defaults to ``"mimic_cxr_report"``.
        config_path: Path to a YAML config. Defaults to the bundled one.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`
            (e.g. ``cache_dir``, ``dev``, ``num_workers``).

    Examples:
        >>> from pyhealth.datasets import MIMICCXRReportDataset
        >>> dataset = MIMICCXRReportDataset(
        ...     root="/data/mimic-cxr-jpg/2.1.0",
        ...     report_root="/data/mimic-cxr/2.1.0",
        ... )  # doctest: +SKIP
        >>> patient = dataset.get_patient("10000032")  # doctest: +SKIP
        >>> event = patient.get_events("reports")[0]  # doctest: +SKIP
        >>> sorted(event.attr_dict)  # doctest: +SKIP
        ['dicom_id', 'findings', 'image_path', 'study_id', 'viewposition']
    """

    def __init__(
        self,
        root: str,
        report_root: str | None = None,
        views: Sequence[str] | None = ("AP",),
        require_images: bool = True,
        refresh: bool = False,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        settings = _settings(root, report_root, views, require_images)
        settings_path = _settings_path(root)
        stale = (
            refresh
            or not metadata_csv_exists(root, _DATASET_KEY, REPORTS_CSV)
            or not settings_path.exists()
            or json.loads(settings_path.read_text()) != settings
        )
        if stale:
            logger.info("Building the MIMIC-CXR report table from %s", root)
            csv_path = prepare_mimic_cxr_report(
                root, report_root, views, require_images
            )
            (csv_path.parent / _SETTINGS_JSON).write_text(json.dumps(settings))
        if config_path is None:
            config_path = str(
                Path(__file__).parent / "configs" / "mimic_cxr_report.yaml"
            )
        super().__init__(
            root=resolve_metadata_root(root, _DATASET_KEY, REPORTS_CSV),
            tables=["reports"],
            dataset_name=dataset_name or "mimic_cxr_report",
            config_path=config_path,
            **kwargs,
        )
