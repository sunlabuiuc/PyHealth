# Contributors: Siddhi Jhunjhunwala (NetID: siddhij2, siddhij2@illinois.edu),
#               Kaushal Vyas (NetID: kpvyas2, kpvyas2@illinois.edu)
# Paper: Song et al. (2025), "Multimodal Cancer Modeling in the Age of
#        Foundation Model Embeddings", ML4H, PMLR 297.
#        https://arxiv.org/abs/2505.07683
"""Pan-cancer TCGA dataset with clinical, RNA-seq and pathology report data.

This module adds :class:`TCGAPanCancerDataset`, which loads open-access data
from the NCI Genomic Data Commons (GDC) for any set of TCGA projects. It was
written to reproduce the data side of:

    Song, S., Borjigin-Wang, M., Madejski, I., and Grossman, R. L. (2025).
    Multimodal Cancer Modeling in the Age of Foundation Model Embeddings.
    Proceedings of Machine Learning for Health (ML4H), PMLR 297.
    https://arxiv.org/abs/2505.07683

Raw inputs are the standard files you get from the GDC Data Portal or the
``gdc-client`` tool. On first use the dataset converts them into three tidy
CSV tables (one row per patient) that ``BaseDataset`` loads through the
``tcga_pancancer.yaml`` config:

* ``tcga_pancancer_clinical.csv``: demographics, cancer type, survival time
  and an event indicator.
* ``tcga_pancancer_expression.csv``: log2(TPM + 1) values for the most
  variable protein-coding genes, averaged over a patient's tumor samples.
* ``tcga_pancancer_reports.csv`` (optional): pathology report text from the
  public TCGA-Reports corpus (Kefeli and Tatonetti, 2024).

Only open-access GDC data is used, so no data use agreement is needed.

How it differs from the existing TCGA datasets:

* :class:`~pyhealth.datasets.TCGAPRADDataset` covers prostate cancer only.
* :class:`~pyhealth.datasets.TCGARNASeqDataset` is pan-cancer but loads one
  precomputed CSV of BulkRNABert embeddings, with no clinical features, raw
  gene values or report text.
* This dataset is built from the raw GDC files themselves and adds the
  paper's demographic and cancer-type features, raw gene expression and
  pathology reports.
"""

import logging
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from ..tasks.base_task import BaseTask
from .base_dataset import BaseDataset

logger = logging.getLogger(__name__)

CLINICAL_TABLE = "tcga_pancancer_clinical.csv"
EXPRESSION_TABLE = "tcga_pancancer_expression.csv"
REPORTS_TABLE = "tcga_pancancer_reports.csv"
GENE_LIST_FILE = "tcga_pancancer_genes.txt"

# Values GDC uses for "missing" in its TSV exports.
_MISSING_TOKENS = {"'--", "--", "", "nan", "NaN", "None", "null"}

# GDC has exported clinical TSVs with two column styles over time: an older
# flat style (``vital_status``) and a newer dotted style
# (``demographic.vital_status``). Each standardized field lists every name
# we accept, in order of preference.
_CLINICAL_ALIASES: Dict[str, List[str]] = {
    "patient_id": [
        "cases.submitter_id",
        "case_submitter_id",
        "submitter_id",
    ],
    "project_id": ["project.project_id", "project_id"],
    # Newer GDC releases renamed gender to sex_at_birth.
    "gender": [
        "demographic.gender",
        "gender",
        "demographic.sex_at_birth",
        "sex_at_birth",
    ],
    "race": ["demographic.race", "race"],
    "ethnicity": ["demographic.ethnicity", "ethnicity"],
    "vital_status": ["demographic.vital_status", "vital_status"],
    "days_to_death": ["demographic.days_to_death", "days_to_death"],
    "age_at_diagnosis": ["diagnoses.age_at_diagnosis", "age_at_diagnosis"],
    "age_at_index": ["demographic.age_at_index", "age_at_index"],
}

# Follow-up time can live in several places depending on the export, so we
# take the maximum over every column that is present.
_FOLLOW_UP_COLUMNS: List[str] = [
    "diagnoses.days_to_last_follow_up",
    "days_to_last_follow_up",
    "follow_ups.days_to_follow_up",
]

# GDC sample types that come from tumor tissue. The paper keeps tumor-derived
# RNA-seq only, so normal tissue and blood samples are dropped.
_TUMOR_SAMPLE_KEYWORDS = ("tumor", "metastatic", "cancer")


def _clean(series: pd.Series) -> pd.Series:
    """Replaces GDC missing-value tokens with NaN."""
    series = series.astype("string").str.strip()
    return series.mask(series.isin(_MISSING_TOKENS))


def _first_present(df: pd.DataFrame, candidates: Sequence[str]) -> pd.Series:
    """Combines the ``candidates`` columns, row by row, in order of preference.

    For each row the value comes from the first listed column that has a
    non-missing value there. This handles exports that keep an old column
    (e.g. an empty ``demographic.gender``) next to its replacement
    (``demographic.sex_at_birth``).

    Args:
        df: Raw clinical table.
        candidates: Column names in order of preference.

    Returns:
        The cleaned, combined column, or an all-NaN series if none is present.
    """
    result = pd.Series(pd.NA, index=df.index, dtype="string")
    for name in candidates:
        if name in df.columns:
            result = result.fillna(_clean(df[name]))
    return result


def _read_follow_up(path: Path) -> pd.DataFrame:
    """Returns the latest follow-up day per patient from ``follow_up.tsv``.

    Newer GDC clinical downloads keep many follow-up times in a separate
    ``follow_up.tsv`` instead of ``clinical.tsv``.

    Args:
        path: Path to a GDC ``follow_up.tsv``.

    Returns:
        A DataFrame with columns ``patient_id`` and ``follow_up_days``.
    """
    raw = pd.read_csv(path, sep="\t", dtype=str, low_memory=False)
    ids = _first_present(raw, _CLINICAL_ALIASES["patient_id"])
    cols = [c for c in _FOLLOW_UP_COLUMNS if c in raw.columns]
    if ids.isna().all() or not cols:
        return pd.DataFrame(columns=["patient_id", "follow_up_days"])
    days = pd.concat(
        [pd.to_numeric(_clean(raw[c]), errors="coerce") for c in cols], axis=1
    ).max(axis=1)
    out = pd.DataFrame({"patient_id": ids, "follow_up_days": days})
    out = out.dropna(subset=["patient_id"])
    return out.groupby("patient_id", as_index=False)["follow_up_days"].max()


def prepare_clinical_table(
    clinical_path: Path,
    projects: Optional[Iterable[str]] = None,
    follow_up_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Builds one standardized clinical row per TCGA patient.

    Survival follows Song et al. (2025): the time between primary diagnosis
    and death, or between diagnosis and last follow-up for living patients.
    In TCGA both ``days_to_death`` and ``days_to_last_follow_up`` are already
    measured from diagnosis. As in the paper, patients without a usable age
    at diagnosis, sex or survival time are excluded.

    Args:
        clinical_path: Path to a GDC clinical TSV export (``clinical.tsv``).
        projects: Optional TCGA project IDs to keep, e.g. ``["TCGA-BRCA"]``.
        follow_up_path: Optional GDC ``follow_up.tsv``. If it exists, its
            follow-up times extend ``days_to_last_follow_up``.

    Returns:
        A DataFrame with columns ``patient_id``, ``project_id``, ``gender``,
        ``race``, ``ethnicity``, ``age_at_diagnosis_years``,
        ``survival_days`` and ``event``.

    Raises:
        FileNotFoundError: If ``clinical_path`` does not exist.
        ValueError: If no patient-ID or vital-status column can be found.
    """
    if not clinical_path.exists():
        raise FileNotFoundError(f"Clinical file not found: {clinical_path}")

    raw = pd.read_csv(clinical_path, sep="\t", dtype=str, low_memory=False)
    fields = {
        name: _first_present(raw, aliases)
        for name, aliases in _CLINICAL_ALIASES.items()
    }
    if fields["patient_id"].isna().all():
        raise ValueError(
            "Could not find a patient ID column in the clinical file. "
            f"Expected one of {_CLINICAL_ALIASES['patient_id']}."
        )
    if fields["vital_status"].isna().all():
        raise ValueError("Could not find a vital status column.")

    follow_up_cols = [c for c in _FOLLOW_UP_COLUMNS if c in raw.columns]
    follow_up = (
        pd.concat(
            [pd.to_numeric(_clean(raw[c]), errors="coerce") for c in follow_up_cols],
            axis=1,
        ).max(axis=1)
        if follow_up_cols
        else pd.Series(np.nan, index=raw.index)
    )

    df = pd.DataFrame(
        {
            "patient_id": fields["patient_id"],
            "project_id": fields["project_id"],
            "gender": fields["gender"].str.lower(),
            "race": fields["race"].str.lower(),
            "ethnicity": fields["ethnicity"].str.lower(),
            "vital_status": fields["vital_status"].str.lower(),
            "days_to_death": pd.to_numeric(
                fields["days_to_death"], errors="coerce"
            ),
            "days_to_last_follow_up": follow_up,
            "age_at_diagnosis_days": pd.to_numeric(
                fields["age_at_diagnosis"], errors="coerce"
            ),
            "age_at_index_years": pd.to_numeric(
                fields["age_at_index"], errors="coerce"
            ),
        }
    )
    df = df.dropna(subset=["patient_id"])
    if projects is not None:
        df = df[df["project_id"].isin(set(projects))]

    # Clinical exports repeat a patient once per diagnosis or treatment row,
    # so collapse to one row per patient.
    df = df.groupby("patient_id", as_index=False).agg(
        project_id=("project_id", "first"),
        gender=("gender", "first"),
        race=("race", "first"),
        ethnicity=("ethnicity", "first"),
        vital_status=("vital_status", "first"),
        days_to_death=("days_to_death", "max"),
        days_to_last_follow_up=("days_to_last_follow_up", "max"),
        age_at_diagnosis_days=("age_at_diagnosis_days", "min"),
        age_at_index_years=("age_at_index_years", "min"),
    )

    if follow_up_path is not None and follow_up_path.exists():
        extra = _read_follow_up(follow_up_path)
        df = df.merge(extra, on="patient_id", how="left")
        df["days_to_last_follow_up"] = df[
            ["days_to_last_follow_up", "follow_up_days"]
        ].max(axis=1)
        df = df.drop(columns="follow_up_days")

    df["event"] = (df["vital_status"] == "dead").astype(int)
    df["survival_days"] = np.where(
        df["event"] == 1, df["days_to_death"], df["days_to_last_follow_up"]
    )
    df["age_at_diagnosis_years"] = (
        df["age_at_diagnosis_days"] / 365.25
    ).fillna(df["age_at_index_years"])

    # Missing race or ethnicity is recoded rather than dropped, as in the
    # paper.
    # Sex is required, as in the paper: "unknown" or "not reported"
    # counts as missing so those patients are excluded below.
    df["gender"] = df["gender"].where(df["gender"].isin(["female", "male"]))

    for col in ("race", "ethnicity"):
        df[col] = df[col].fillna("not reported")

    before = len(df)
    df = df.dropna(
        subset=["project_id", "gender", "age_at_diagnosis_years", "survival_days"]
    )
    df = df[df["vital_status"].isin(["alive", "dead"])]
    # Survival models need strictly positive times, matching the convention
    # of PyHealth's other survival datasets.
    df = df[df["survival_days"] > 0]
    dropped = before - len(df)
    if dropped:
        logger.info(
            "Dropped %d patients without valid age, sex or survival data.",
            dropped,
        )

    columns = [
        "patient_id",
        "project_id",
        "gender",
        "race",
        "ethnicity",
        "age_at_diagnosis_years",
        "survival_days",
        "event",
    ]
    return df[columns].sort_values("patient_id").reset_index(drop=True)


def _read_star_counts(path: Path) -> pd.Series:
    """Reads TPM values for protein-coding genes from one STAR counts file.

    Args:
        path: A GDC ``*.rna_seq.augmented_star_gene_counts.tsv`` file.

    Returns:
        A series of TPM values indexed by Ensembl gene ID.

    Raises:
        ValueError: If the file lacks the expected columns.
    """
    df = pd.read_csv(path, sep="\t", comment="#")
    required = {"gene_id", "gene_type", "tpm_unstranded"}
    if not required.issubset(df.columns):
        raise ValueError(f"{path} is missing columns {required - set(df.columns)}")
    df = df[df["gene_type"] == "protein_coding"]
    return df.set_index("gene_id")["tpm_unstranded"].astype(float)


def prepare_expression_table(
    sample_sheet_path: Path,
    expression_dir: Path,
    patient_ids: Iterable[str],
    n_genes: int = 5000,
    gene_list: Optional[Sequence[str]] = None,
) -> pd.DataFrame:
    """Builds one log2(TPM + 1) expression vector per patient.

    Tumor samples are matched to patients through the GDC sample sheet. Each
    sample is log-transformed first, and patients with several tumor samples
    get the average of their log-scaled profiles, mirroring how Song et al.
    (2025) average per-sample embeddings. Genes are then ranked by variance
    across patients and the top ``n_genes`` are kept, ordered from most to
    least variable, so a task can take the first ``k`` genes to vary the
    feature set.

    Gene selection is unsupervised (it never looks at survival labels), but
    it does see every patient. For a strict evaluation, pass ``gene_list``
    computed on the training split only.

    Args:
        sample_sheet_path: GDC sample sheet (``gdc_sample_sheet.tsv``).
        expression_dir: Directory containing the downloaded counts files.
            Files are found by name, so ``gdc-client``'s nested folders work.
        patient_ids: Patients to keep (normally those with valid clinical
            data).
        n_genes: Number of most variable genes to keep.
        gene_list: Optional explicit list of Ensembl IDs, which overrides the
            variance ranking.

    Returns:
        A DataFrame with columns ``patient_id``, ``n_samples`` and
        ``expression`` (a comma-separated string of floats). The selected
        gene IDs are stored in ``DataFrame.attrs["genes"]``.

    Raises:
        FileNotFoundError: If the sample sheet or expression directory is
            missing.
        ValueError: If ``n_genes`` is not positive or no files match.
    """
    if n_genes <= 0:
        raise ValueError("n_genes must be a positive integer.")
    if not sample_sheet_path.exists():
        raise FileNotFoundError(f"Sample sheet not found: {sample_sheet_path}")
    if not expression_dir.exists():
        raise FileNotFoundError(f"Expression dir not found: {expression_dir}")

    sheet = pd.read_csv(sample_sheet_path, sep="\t", dtype=str)
    # Older sample sheets have "Sample Type" (e.g. "Primary Tumor"); newer
    # ones have "Tissue Type" ("Tumor" or "Normal").
    type_col = next(
        (c for c in ("Sample Type", "Tissue Type") if c in sheet.columns), None
    )
    if type_col is None:
        raise ValueError(
            "Sample sheet needs a 'Sample Type' or 'Tissue Type' column."
        )
    sample_type = sheet[type_col].fillna("").str.lower()
    sheet = sheet[
        sample_type.str.contains("|".join(_TUMOR_SAMPLE_KEYWORDS))
        & ~sample_type.str.contains("normal")
    ]
    # A file can list several comma-separated case IDs; the first is the
    # patient the tumor sample came from.
    sheet = sheet.assign(patient_id=sheet["Case ID"].str.split(",").str[0].str.strip())
    sheet = sheet[sheet["patient_id"].isin(set(patient_ids))]

    files_by_name = {p.name: p for p in expression_dir.rglob("*.tsv")}
    per_patient: Dict[str, List[pd.Series]] = {}
    for patient_id, file_name in zip(sheet["patient_id"], sheet["File Name"]):
        path = files_by_name.get(file_name)
        if path is None:
            continue
        per_patient.setdefault(patient_id, []).append(_read_star_counts(path))

    if not per_patient:
        raise ValueError(
            "No expression files matched the sample sheet. Check that "
            "expression_dir contains the downloaded counts files."
        )

    matrix = pd.DataFrame(
        {
            pid: np.log2(pd.concat(samples, axis=1) + 1.0).mean(axis=1)
            for pid, samples in per_patient.items()
        }
    ).T.sort_index()
    n_samples = {pid: len(samples) for pid, samples in per_patient.items()}

    if gene_list is not None:
        missing = [g for g in gene_list if g not in matrix.columns]
        if missing:
            logger.warning("%d requested genes were not found.", len(missing))
        genes = [g for g in gene_list if g in matrix.columns]
    else:
        variances = matrix.var(axis=0).sort_values(ascending=False)
        genes = list(variances.index[:n_genes])

    selected = matrix[genes]
    out = pd.DataFrame(
        {
            "patient_id": selected.index,
            "n_samples": [n_samples[pid] for pid in selected.index],
            "expression": [
                ",".join(f"{v:.4f}" for v in values)
                for values in selected.to_numpy()
            ],
        }
    )
    out.attrs["genes"] = genes
    return out


def prepare_reports_table(
    reports_path: Path, patient_ids: Iterable[str]
) -> pd.DataFrame:
    """Loads pathology report text from the TCGA-Reports corpus.

    Args:
        reports_path: ``TCGA_Reports.csv`` with columns ``patient_filename``
            and ``text``.
        patient_ids: Patients to keep.

    Returns:
        A DataFrame with columns ``patient_id`` and ``report_text``. Patients
        with several reports get them joined with a blank line.

    Raises:
        FileNotFoundError: If ``reports_path`` does not exist.
        ValueError: If the expected columns are missing.
    """
    if not reports_path.exists():
        raise FileNotFoundError(f"Reports file not found: {reports_path}")
    raw = pd.read_csv(reports_path, dtype=str)
    if not {"patient_filename", "text"}.issubset(raw.columns):
        raise ValueError("Reports file needs 'patient_filename' and 'text' columns.")
    # File names look like "TCGA-BP-5195.<uuid>"; the part before the first
    # dot is the patient barcode.
    barcodes = raw["patient_filename"].str.split(".").str[0]
    raw["patient_id"] = barcodes.str.strip()
    raw = raw[raw["patient_id"].isin(set(patient_ids))]
    reports = (
        raw.dropna(subset=["text"])
        .groupby("patient_id")["text"]
        .apply(lambda texts: "\n\n".join(texts))
        .reset_index()
        .rename(columns={"text": "report_text"})
    )
    return reports


class TCGAPanCancerDataset(BaseDataset):
    """Pan-cancer TCGA dataset for survival analysis.

    Loads open-access clinical, RNA-seq and (optionally) pathology report
    data for any set of TCGA projects. Each patient has one event per table:
    ``clinical`` (demographics, cancer type, survival time and event
    indicator), ``expression`` (log2 TPM of highly variable genes) and,
    optionally, ``reports`` (pathology report text).

    The expected layout of ``root`` before first use is::

        root/
            clinical.tsv            # GDC clinical export
            follow_up.tsv           # optional, same GDC clinical download
            gdc_sample_sheet.tsv    # GDC sample sheet for the RNA-seq files
            rna_seq/                # downloaded STAR counts files
            TCGA_Reports.csv        # optional, from TCGA-Reports

    Processed tables are written to ``root`` and reused on later runs. Pass
    ``refresh=True`` to rebuild them, for example after changing
    ``projects`` or ``n_genes``.

    Paper: Song et al. (2025), "Multimodal Cancer Modeling in the Age of
    Foundation Model Embeddings", ML4H. https://arxiv.org/abs/2505.07683

    Args:
        root: Directory with the raw GDC files.
        tables: Tables to load. Defaults to ``["clinical", "expression"]``;
            add ``"reports"`` to include pathology text.
        projects: TCGA project IDs to keep, e.g. ``["TCGA-BRCA",
            "TCGA-LUAD"]``. ``None`` keeps every project in the files.
        n_genes: Number of most variable genes to store.
        gene_list: Optional explicit Ensembl gene IDs to store instead.
        clinical_file: Name of the clinical TSV inside ``root``.
        sample_sheet_file: Name of the sample sheet inside ``root``.
        expression_dir: Name of the counts directory inside ``root``.
        reports_file: Name of the TCGA-Reports CSV inside ``root``.
        refresh: Rebuild processed tables even if they already exist.
        dataset_name: Optional dataset name. Defaults to
            ``"tcga_pancancer"``.
        config_path: Optional path to a custom YAML config.
        **kwargs: Passed through to :class:`BaseDataset` (for example
            ``cache_dir``, ``num_workers`` or ``dev``).

    Examples:
        >>> from pyhealth.datasets import TCGAPanCancerDataset
        >>> from pyhealth.tasks import TCGAPanCancerSurvivalPrediction
        >>> dataset = TCGAPanCancerDataset(  # doctest: +SKIP
        ...     root="/data/tcga",
        ...     projects=["TCGA-BRCA", "TCGA-KIRC"],
        ...     cache_dir="/data/tcga/cache",
        ... )
        >>> dataset.stats()  # doctest: +SKIP
        >>> task = TCGAPanCancerSurvivalPrediction()
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    VALID_TABLES = ("clinical", "expression", "reports")

    def __init__(
        self,
        root: str,
        tables: Optional[List[str]] = None,
        projects: Optional[List[str]] = None,
        n_genes: int = 5000,
        gene_list: Optional[List[str]] = None,
        clinical_file: str = "clinical.tsv",
        sample_sheet_file: str = "gdc_sample_sheet.tsv",
        expression_dir: str = "rna_seq",
        reports_file: str = "TCGA_Reports.csv",
        refresh: bool = False,
        dataset_name: Optional[str] = None,
        config_path: Optional[str] = None,
        **kwargs,
    ) -> None:
        tables = list(tables) if tables is not None else ["clinical", "expression"]
        unknown = set(tables) - set(self.VALID_TABLES)
        if unknown:
            raise ValueError(
                f"Unknown tables {sorted(unknown)}. "
                f"Choose from {list(self.VALID_TABLES)}."
            )
        if "clinical" not in tables:
            # Survival labels live in the clinical table, so it is required.
            tables = ["clinical"] + tables

        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "tcga_pancancer.yaml")

        self.projects = projects
        self.n_genes = n_genes
        self.prepare_tables(
            root=Path(root),
            tables=tables,
            projects=projects,
            n_genes=n_genes,
            gene_list=gene_list,
            clinical_file=clinical_file,
            sample_sheet_file=sample_sheet_file,
            expression_dir=expression_dir,
            reports_file=reports_file,
            refresh=refresh,
        )
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name or "tcga_pancancer",
            config_path=config_path,
            **kwargs,
        )

    @staticmethod
    def prepare_tables(
        root: Path,
        tables: Sequence[str],
        projects: Optional[Sequence[str]] = None,
        n_genes: int = 5000,
        gene_list: Optional[Sequence[str]] = None,
        clinical_file: str = "clinical.tsv",
        sample_sheet_file: str = "gdc_sample_sheet.tsv",
        expression_dir: str = "rna_seq",
        reports_file: str = "TCGA_Reports.csv",
        refresh: bool = False,
    ) -> None:
        """Converts raw GDC files into the CSV tables named in the config.

        Each table is only rebuilt if it is missing or ``refresh`` is set.

        Args:
            root: Dataset root directory.
            tables: Tables that will be loaded.
            projects: TCGA project IDs to keep.
            n_genes: Number of most variable genes to store.
            gene_list: Optional explicit gene IDs to store.
            clinical_file: Clinical TSV file name.
            sample_sheet_file: Sample sheet file name.
            expression_dir: Counts directory name.
            reports_file: TCGA-Reports CSV file name.
            refresh: Rebuild tables even if they exist.
        """
        if not root.exists():
            raise FileNotFoundError(f"Dataset root not found: {root}")

        clinical_out = root / CLINICAL_TABLE
        if refresh or not clinical_out.exists():
            clinical = prepare_clinical_table(
                root / clinical_file,
                projects,
                follow_up_path=root / "follow_up.tsv",
            )
            clinical.to_csv(clinical_out, index=False)
            logger.info("Wrote %d patients to %s", len(clinical), clinical_out)
        patient_ids = pd.read_csv(clinical_out, usecols=["patient_id"])[
            "patient_id"
        ].tolist()

        expression_out = root / EXPRESSION_TABLE
        if "expression" in tables and (refresh or not expression_out.exists()):
            expression = prepare_expression_table(
                root / sample_sheet_file,
                root / expression_dir,
                patient_ids,
                n_genes=n_genes,
                gene_list=gene_list,
            )
            expression.to_csv(expression_out, index=False)
            (root / GENE_LIST_FILE).write_text("\n".join(expression.attrs["genes"]))
            logger.info("Wrote expression for %d patients", len(expression))

        reports_out = root / REPORTS_TABLE
        if "reports" in tables and (refresh or not reports_out.exists()):
            reports = prepare_reports_table(root / reports_file, patient_ids)
            reports.to_csv(reports_out, index=False)
            logger.info("Wrote reports for %d patients", len(reports))

    @property
    def default_task(self) -> BaseTask:
        """Returns the default task for this dataset.

        Returns:
            A :class:`~pyhealth.tasks.TCGAPanCancerSurvivalPrediction`.
        """
        from ..tasks.tcga_pancancer_survival import (
            TCGAPanCancerSurvivalPrediction,
        )

        return TCGAPanCancerSurvivalPrediction()
