"""PPMI / AMP-PD multimodal dataset loader for Parkinson's disease prediction.

Paper:
    Mary B. Makarious, Hampton L. Leonard, Dan Vitale, Hirotaka Iwaki,
    Lana Sargent, Anant Dadu, Ivo Violich, Elizabeth Hutchins, David Saffo,
    Sara Bandres-Ciga, Jonggeol Jeffrey Kim, Yeajin Song, Melina Maleknia,
    Matt Bookman, Wael Nojpour, George D. Mellick, Juan A. Botia,
    John F. Carter, Eimear Repetto, ... Mike A. Nalls, and Faraz Faghri.
    "Multi-modality machine learning predicting Parkinson's disease."
    npj Parkinson's Disease, 8, 35 (2022).
    https://doi.org/10.1038/s41531-022-00288-w

Official code:
    https://github.com/GenoML/GenoML_multimodal_PD
    https://github.com/GenoML/genoml2

Description:
    Loader for harmonized Parkinson's Progression Markers Initiative (PPMI)
    and Parkinson's Disease Biomarker Program (PDBP) multimodal cohorts
    containing clinico-demographic assessments, polygenic risk scores and
    GWAS risk variants (genetics), whole-blood RNA-seq gene expression
    (transcriptomics), and optional genetic ancestry principal components
    (confounders).

    Real PPMI and PDBP data require approved access via the PPMI LONI portal
    (https://www.ppmi-info.org/) and the Accelerating Medicines Partnership
    Parkinson's Disease (AMP-PD) Knowledge Platform (https://amp-pd.org/)
    under their respective Data Use Agreements and cannot be redistributed.
    The synthetic fixture and cohort generators in this module contain no
    PPMI or AMP-PD data.
"""

from __future__ import annotations

import csv
import hashlib
import logging
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl

from .base_dataset import BaseDataset

if TYPE_CHECKING:
    from ..tasks.parkinsons_ppmi import ParkinsonsPredictionPPMI

logger = logging.getLogger(__name__)

PPMI_FILE_NAME = "ppmi_multimodal.csv"

#: Clinico-demographic columns used by Makarious et al. (2022), lowercase.
PPMI_CLINICAL_COLUMNS: tuple[str, ...] = (
    "age",
    "male",
    "education",
    "family_history",
    "upsit",
    "infaj",
)

#: Polygenic risk score column prefix / default name from Makarious et al. (2022).
PPMI_PRS_COLUMNS: tuple[str, ...] = ("prs90",)

_RESERVED_COLUMNS: frozenset[str] = frozenset({"id", "pheno"})
_PC_PATTERN = re.compile(r"^pc\d+$")
_SNP_PATTERN = re.compile(r"^rs\d+")
_ENSG_PATTERN = re.compile(r"^ensg\d+")


def infer_ppmi_modality_columns(
    columns: Sequence[str],
) -> dict[str, list[str]]:
    """Partitions PPMI / GenoML header columns into modality feature lists.

    Follows the naming conventions of Makarious et al. (2022) and
    ``GenoML_multimodal_PD`` (all names compared and returned in lowercase):

    * ``"clinical"``: clinico-demographic features in
      :data:`PPMI_CLINICAL_COLUMNS` (``age``, ``male``, ``education``,
      ``family_history``, ``upsit``, ``infaj``) or columns prefixed with
      ``"clin_"``.
    * ``"genetics"``: polygenic risk scores (``prs*``, e.g. ``prs90``),
      rsID SNP dosage columns (``rs*``), or columns prefixed with ``"geno_"``.
    * ``"transcriptomics"``: Ensembl gene expression columns (``ensg*``) or
      columns prefixed with ``"rna_"`` / ``"tx_"``.
    * ``"confounders"``: genetic/WGS principal components (``pc1``, ``pc2``,
      ...) or columns prefixed with ``"conf_"``.

    Args:
        columns: Column names from a PPMI/PDBP/GenoML table header.

    Returns:
        Dictionary mapping ``"clinical"``, ``"genetics"``,
        ``"transcriptomics"``, and ``"confounders"`` to ordered lowercase
        column name lists.

    Examples:
        >>> from pyhealth.datasets.ppmi import infer_ppmi_modality_columns
        >>> cols = ["ID", "PHENO", "AGE", "UPSIT", "PRS90", "rs356182",
        ...         "ENSG00000000938", "PC1"]
        >>> groups = infer_ppmi_modality_columns(cols)
        >>> groups["clinical"], groups["genetics"]
        (['age', 'upsit'], ['prs90', 'rs356182'])
        >>> groups["transcriptomics"], groups["confounders"]
        (['ensg00000000938'], ['pc1'])
    """
    clinical: list[str] = []
    genetics: list[str] = []
    transcriptomics: list[str] = []
    confounders: list[str] = []

    known_clinical = set(PPMI_CLINICAL_COLUMNS)
    for raw in columns:
        col = raw.strip().lower()
        if not col or col in _RESERVED_COLUMNS:
            continue
        if col in known_clinical or col.startswith("clin_"):
            clinical.append(col)
        elif (
            col in PPMI_PRS_COLUMNS
            or col.startswith(("prs", "geno_"))
            or _SNP_PATTERN.match(col)
        ):
            genetics.append(col)
        elif _ENSG_PATTERN.match(col) or col.startswith(("rna_", "tx_")):
            transcriptomics.append(col)
        elif _PC_PATTERN.match(col) or col.startswith("conf_"):
            confounders.append(col)

    return {
        "clinical": clinical,
        "genetics": genetics,
        "transcriptomics": transcriptomics,
        "confounders": confounders,
    }


def merge_ppmi_tables(
    output_path: str | Path,
    pheno_path: str | Path,
    clinical_path: str | Path | None = None,
    genetics_path: str | Path | None = None,
    transcriptomics_path: str | Path | None = None,
    confounders_path: str | Path | None = None,
    id_col: str = "ID",
    how: str = "inner",
) -> Path:
    """Merges separate GenoML / AMP-PD modality tables into one PPMI CSV.

    Mirrors the table merging step of ``GenoML_49models_fullprocess.ipynb``
    (joining phenotype, clinico-demographic, PRS/SNP genotype dosage,
    transcriptomics, and optional WGS confounder tables on participant ID)
    into a single CSV file readable by :class:`PPMIDataset`.

    Args:
        output_path: Destination path for the merged CSV file.
        pheno_path: Path to the phenotype CSV/TSV containing ``id_col`` and
            ``PHENO`` (0 = control, 1 = PD case).
        clinical_path: Optional path to clinico-demographic CSV/TSV.
        genetics_path: Optional path to PRS and/or SNP dosage CSV/TSV.
        transcriptomics_path: Optional path to RNA-seq expression CSV/TSV.
        confounders_path: Optional path to ancestry/WGS PCs CSV/TSV.
        id_col: Participant identifier column name. Defaults to ``"ID"``.
        how: Merge join strategy (``"inner"`` or ``"left"``). Defaults to
            ``"inner"`` to match Makarious et al. (2022).

    Returns:
        Path to the written merged CSV file.

    Raises:
        ValueError: If ``pheno_path`` lacks ``id_col`` or ``PHENO``, or if
            ``how`` is not ``"inner"`` or ``"left"``.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import pandas as pd
        >>> from pyhealth.datasets.ppmi import merge_ppmi_tables
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     p = Path(tmp)
        ...     pd.DataFrame({"ID": ["s1", "s2"], "PHENO": [0, 1]}).to_csv(
        ...         p / "pheno.csv", index=False
        ...     )
        ...     pd.DataFrame({"ID": ["s1", "s2"], "AGE": [60, 65]}).to_csv(
        ...         p / "clin.csv", index=False
        ...     )
        ...     out = merge_ppmi_tables(
        ...         p / "ppmi_multimodal.csv",
        ...         pheno_path=p / "pheno.csv",
        ...         clinical_path=p / "clin.csv",
        ...     )
        ...     list(pd.read_csv(out).columns)
        ['ID', 'PHENO', 'AGE']
    """
    if how not in ("inner", "left"):
        raise ValueError(f"how must be 'inner' or 'left', got {how!r}.")

    def _read_table(path: str | Path) -> pd.DataFrame:
        p = Path(path)
        sep = "\t" if p.suffix.lower() in {".tsv", ".tab"} else ","
        df = pd.read_csv(p, sep=sep)
        rename = {}
        for col in df.columns:
            if col.strip().lower() == id_col.strip().lower():
                rename[col] = "ID"
        if rename:
            df = df.rename(columns=rename)
        if "ID" not in df.columns:
            raise ValueError(f"Table {p} is missing identifier column {id_col!r}.")
        df["ID"] = df["ID"].astype(str)
        return df

    merged = _read_table(pheno_path)
    pheno_cols = [c for c in merged.columns if c.strip().lower() == "pheno"]
    if not pheno_cols:
        raise ValueError(f"Phenotype table {pheno_path} is missing 'PHENO' column.")
    if pheno_cols[0] != "PHENO":
        merged = merged.rename(columns={pheno_cols[0]: "PHENO"})

    for path in (
        clinical_path,
        genetics_path,
        transcriptomics_path,
        confounders_path,
    ):
        if path is None:
            continue
        other = _read_table(path)
        existing_lower = {c.lower() for c in merged.columns}
        keep_cols = ["ID"] + [
            c for c in other.columns if c != "ID" and c.lower() not in existing_lower
        ]
        merged = merged.merge(other[keep_cols], on="ID", how=how)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, index=False)
    return out


class PPMIDataset(BaseDataset):
    """PPMI / AMP-PD multimodal Parkinson's disease cohort dataset.

    Loads a harmonized multimodal CSV/TSV file matching the GenoML schema of
    Makarious et al. (2022) (*npj Parkinson's Disease*, 8, 35;
    https://doi.org/10.1038/s41531-022-00288-w). Each row corresponds to one
    participant (``ID``) with binary Parkinson's disease status (``PHENO``:
    ``0`` = control, ``1`` = PD case) and any combination of:

    * **Clinico-demographic features** (e.g. ``AGE``, ``MALE``,
      ``EDUCATION``, ``FAMILY_HISTORY``, ``UPSIT``, ``InfAJ``).
    * **Genetic features** (e.g. ``PRS90`` polygenic risk score and
      GWAS risk-variant allele dosages ``rs*``).
    * **Transcriptomic features** (whole-blood RNA-seq expression ``ENSG*``).
    * **Confounders** (optional genetic/WGS principal components ``PC1..PCk``
      for training-split OLS covariate residualization).

    Raw feature values are kept without imputation or scaling during dataset
    loading so that preprocessing statistics are fitted strictly on the
    training split downstream (preventing train/test leakage). Source
    directories may be read-only: modality vectors are packed lazily in
    :meth:`preprocess_ppmi` during event-table caching.

    Getting the data:
        - Source: Parkinson's Progression Markers Initiative (PPMI,
          https://www.ppmi-info.org/) and AMP-PD Knowledge Platform
          (https://amp-pd.org/), with preprocessing scripts in
          https://github.com/GenoML/GenoML_multimodal_PD.
        - Access: restricted / credentialed (requires an approved PPMI and/or
          AMP-PD Data Use Agreement).
        - Layout: place the merged CSV as ``ppmi_multimodal.csv`` inside
          ``root`` (or pass ``file_name=...`` for another filename such as a
          PDBP external validation cohort). Use :func:`merge_ppmi_tables` to
          combine separate phenotype, clinical, genetic, transcriptomic, and
          confounder tables. For offline testing without credentialed data,
          use :func:`write_ppmi_fixture` or :func:`generate_synthetic_ppmi`.

    Args:
        root: Directory containing ``file_name`` (default
            ``"ppmi_multimodal.csv"``).
        file_name: Source CSV/TSV filename inside ``root``. Defaults to
            ``"ppmi_multimodal.csv"``.
        clinical_columns: Explicit clinico-demographic column names. If None,
            inferred with :func:`infer_ppmi_modality_columns`.
        genetics_columns: Explicit genetics column names (PRS + SNPs). If
            None, inferred automatically.
        transcriptomics_columns: Explicit RNA-seq gene expression column
            names. If None, inferred automatically.
        confounder_columns: Explicit covariate/confounder column names (e.g.
            WGS PCs). If None, inferred automatically.
        dataset_name: Optional dataset name. Defaults to ``"ppmi"``.
        config_path: Optional YAML config path. Defaults to the bundled
            ``configs/ppmi.yaml``.
        cache_dir: Directory for PyHealth's processed cache.
        num_workers: Number of worker processes used by ``set_task``.
        dev: If True, caps the cohort at 1,000 participants.

    Raises:
        FileNotFoundError: If ``root`` or ``file_name`` does not exist.
        ValueError: If ``ID`` or ``PHENO`` is missing, an explicit column is
            absent from the header, or no predictive modality columns exist.

    Examples:
        >>> import tempfile
        >>> from pyhealth.datasets import PPMIDataset
        >>> from pyhealth.datasets.ppmi import write_ppmi_fixture
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     _ = write_ppmi_fixture(tmp)
        ...     ds = PPMIDataset(root=tmp, cache_dir=tmp + "/cache")
        ...     len(ds.unique_patient_ids), ds.available_modalities
        (24, ('clinical', 'genetics', 'transcriptomics'))
    """

    def __init__(
        self,
        root: str,
        file_name: str = PPMI_FILE_NAME,
        clinical_columns: Sequence[str] | None = None,
        genetics_columns: Sequence[str] | None = None,
        transcriptomics_columns: Sequence[str] | None = None,
        confounder_columns: Sequence[str] | None = None,
        dataset_name: str | None = None,
        config_path: str | None = None,
        cache_dir: str | Path | None = None,
        num_workers: int = 1,
        dev: bool = False,
    ) -> None:
        self.file_name = file_name
        self._custom_config = config_path is not None
        source = self.validate_source(root, file_name=file_name)
        header = self._read_header(source)
        inferred = infer_ppmi_modality_columns(header)
        present = {c.strip().lower() for c in header}

        def _resolve(
            override: Sequence[str] | None, key: str
        ) -> tuple[str, ...]:
            if override is None:
                return tuple(inferred[key])
            resolved = tuple(c.strip().lower() for c in override)
            missing = [c for c in resolved if c not in present]
            if missing:
                raise ValueError(
                    f"{file_name} is missing requested {key} columns: {missing}"
                )
            return resolved

        self.clinical_columns: tuple[str, ...] = _resolve(
            clinical_columns, "clinical"
        )
        self.genetics_columns: tuple[str, ...] = _resolve(
            genetics_columns, "genetics"
        )
        self.transcriptomics_columns: tuple[str, ...] = _resolve(
            transcriptomics_columns, "transcriptomics"
        )
        self.confounder_columns: tuple[str, ...] = _resolve(
            confounder_columns, "confounders"
        )

        if not (
            self.clinical_columns
            or self.genetics_columns
            or self.transcriptomics_columns
        ):
            raise ValueError(
                f"{file_name} contains no recognized clinical, genetics, or "
                "transcriptomics feature columns. Pass explicit column lists "
                "or follow the GenoML/PPMI column naming convention."
            )

        has_custom_cols = any(
            x is not None
            for x in (
                clinical_columns,
                genetics_columns,
                transcriptomics_columns,
                confounder_columns,
            )
        )
        resolved_name = dataset_name or "ppmi"
        if has_custom_cols and dataset_name is None:
            sig = "|".join(
                ",".join(cols)
                for cols in (
                    self.clinical_columns,
                    self.genetics_columns,
                    self.transcriptomics_columns,
                    self.confounder_columns,
                )
            )
            digest = hashlib.sha256(sig.encode()).hexdigest()[:8]
            resolved_name = f"ppmi_{digest}"

        if config_path is None:
            config_path = str(Path(__file__).parent / "configs" / "ppmi.yaml")

        super().__init__(
            root=root,
            tables=["ppmi"],
            dataset_name=resolved_name,
            config_path=config_path,
            cache_dir=cache_dir,
            num_workers=num_workers,
            dev=dev,
        )

    def _init_cache_dir(self, cache_dir: str | Path | None) -> Path:
        if (
            not self._custom_config
            and self.config is not None
            and "ppmi" in self.config.tables
        ):
            self.config.tables["ppmi"].file_path = self.file_name
        return super()._init_cache_dir(cache_dir)

    @staticmethod
    def _read_header(source: Path) -> list[str]:
        delimiter = "\t" if source.suffix.lower() in {".tsv", ".tab"} else ","
        with open(source, newline="", encoding="utf-8-sig") as handle:
            return next(csv.reader(handle, delimiter=delimiter), [])

    @staticmethod
    def validate_source(root: str, file_name: str = PPMI_FILE_NAME) -> Path:
        """Checks that ``root`` contains a readable PPMI multimodal table.

        Args:
            root: Directory expected to hold ``file_name``.
            file_name: Filename to validate. Defaults to
                ``"ppmi_multimodal.csv"``.

        Returns:
            Path to the validated source file.

        Raises:
            FileNotFoundError: If ``root`` or ``file_name`` is missing.
            ValueError: If ``ID`` or ``PHENO`` is missing from the header.
        """
        root_path = Path(root)
        if not root_path.is_dir():
            raise FileNotFoundError(f"PPMI root directory not found: {root}")
        source = root_path / file_name
        if not source.is_file():
            raise FileNotFoundError(
                f"{file_name} not found in {root}. Request access to PPMI "
                "(https://www.ppmi-info.org/) and AMP-PD (https://amp-pd.org/) "
                "and place the merged multimodal CSV in this directory, or use "
                "pyhealth.datasets.ppmi.generate_synthetic_ppmi() for offline "
                "testing."
            )
        header = PPMIDataset._read_header(source)
        present = {name.strip().lower() for name in header}
        missing = [c for c in ("id", "pheno") if c not in present]
        if missing:
            raise ValueError(
                f"{file_name} is missing required columns: {missing}"
            )
        return source

    @property
    def available_modalities(self) -> tuple[str, ...]:
        """Modalities with at least one column present in the source table."""
        mods = []
        if self.clinical_columns:
            mods.append("clinical")
        if self.genetics_columns:
            mods.append("genetics")
        if self.transcriptomics_columns:
            mods.append("transcriptomics")
        return tuple(mods)

    @property
    def feature_names(self) -> dict[str, list[str]]:
        """Mapping from each present modality key to its column names."""
        names: dict[str, list[str]] = {}
        if self.clinical_columns:
            names["clinical"] = list(self.clinical_columns)
        if self.genetics_columns:
            names["genetics"] = list(self.genetics_columns)
        if self.transcriptomics_columns:
            names["transcriptomics"] = list(self.transcriptomics_columns)
        if self.confounder_columns:
            names["confounders"] = list(self.confounder_columns)
        return names

    def preprocess_ppmi(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Packs modality columns into delimited numeric strings lazily.

        Called automatically by :class:`BaseDataset` before table attribute
        selection. Raw missing entries are encoded as ``"nan"`` so no
        imputation occurs prior to train/test splitting.

        Args:
            df: Raw ``ppmi`` table with lowercased string columns.

        Returns:
            LazyFrame with ``clinical_values``, ``genetics_values``,
            ``transcriptomics_values``, and ``confounder_values`` columns
            added.
        """
        pl_df: pl.LazyFrame = df.to_native()

        def _pack(cols: tuple[str, ...], alias: str) -> pl.Expr:
            if not cols:
                return pl.lit("", dtype=pl.String).alias(alias)
            return pl.concat_str(
                [
                    pl.col(c)
                    .cast(pl.String)
                    .str.strip_chars()
                    .fill_null("nan")
                    for c in cols
                ],
                separator=";",
                ignore_nulls=False,
            ).alias(alias)

        pl_df = pl_df.with_columns(
            [
                _pack(self.clinical_columns, "clinical_values"),
                _pack(self.genetics_columns, "genetics_values"),
                _pack(self.transcriptomics_columns, "transcriptomics_values"),
                _pack(self.confounder_columns, "confounder_values"),
            ]
        )
        return nw.from_native(pl_df)

    @property
    def default_task(self) -> ParkinsonsPredictionPPMI:
        """Returns :class:`ParkinsonsPredictionPPMI` for available modalities."""
        from ..tasks import ParkinsonsPredictionPPMI

        return ParkinsonsPredictionPPMI(modalities=self.available_modalities)


def _write_ppmi_csv(
    root: str | Path,
    df: pd.DataFrame,
    file_name: str = PPMI_FILE_NAME,
) -> Path:
    os.makedirs(root, exist_ok=True)
    path = Path(root) / file_name
    df.to_csv(path, index=False)
    return path


def write_ppmi_fixture(
    root: str | Path,
    file_name: str = PPMI_FILE_NAME,
) -> Path:
    """Writes a 24-subject synthetic PPMI multimodal CSV for unit tests.

    Includes clinico-demographic features (``AGE``, ``MALE``, ``EDUCATION``,
    ``FAMILY_HISTORY``, ``UPSIT``, ``InfAJ``), genetics (``PRS90`` plus 12
    ``rs*`` SNP dosages), whole-blood transcriptomics (20 ``ENSG*`` gene
    expression values), and 5 ancestry/WGS principal components
    (``PC1``--``PC5``), along with deterministic missing values. Contains no
    real PPMI or AMP-PD data.

    Args:
        root: Directory to write the CSV into (created if missing).
        file_name: Output filename. Defaults to ``"ppmi_multimodal.csv"``.

    Returns:
        Path to the written synthetic fixture CSV.

    Examples:
        >>> import tempfile
        >>> from pyhealth.datasets import PPMIDataset
        >>> from pyhealth.datasets.ppmi import write_ppmi_fixture
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = write_ppmi_fixture(tmp)
        ...     checked = PPMIDataset.validate_source(tmp)
        >>> path.name, checked == path
        ('ppmi_multimodal.csv', True)
    """
    return generate_synthetic_ppmi(
        root=root,
        num_patients=24,
        n_snps=12,
        n_transcripts=20,
        n_pcs=5,
        missing_rate=0.05,
        seed=7,
        file_name=file_name,
    )


def generate_synthetic_ppmi(
    root: str | Path,
    num_patients: int = 300,
    n_snps: int = 40,
    n_transcripts: int = 60,
    n_pcs: int = 5,
    missing_rate: float = 0.05,
    seed: int = 42,
    cohort: str = "ppmi",
    file_name: str = PPMI_FILE_NAME,
) -> Path:
    """Writes a synthetic multimodal Parkinson's cohort matching PPMI/PDBP.

    Generates realistic clinico-demographic, genetic (PRS90 + allele dosages
    ``rs*``), whole-blood transcriptomic (``ENSG*``), and ancestry PC
    (``PC1``--``PCk``) features with complementary disease signal across all
    three modalities so multimodal integration improves discrimination over
    single modalities, mimicking Makarious et al. (2022). Contains no real
    PPMI or PDBP participant data.

    Args:
        root: Directory to write the CSV into (created if missing).
        num_patients: Number of synthetic participants. Defaults to 300.
        n_snps: Number of ``rs*`` SNP dosage columns. Defaults to 40.
        n_transcripts: Number of ``ENSG*`` RNA-seq columns. Defaults to 60.
        n_pcs: Number of WGS ancestry principal components (``PC1..PCk``).
            Defaults to 5.
        missing_rate: Fraction of random missing entries inserted into
            predictive features. Defaults to 0.05.
        seed: Random seed for reproducibility. Defaults to 42.
        cohort: ``"ppmi"`` (discovery-like prevalence ~0.68) or ``"pdbp"``
            (mild external-validation covariate shift and prevalence ~0.60).
        file_name: Output filename. Defaults to ``"ppmi_multimodal.csv"``.

    Returns:
        Path to the written CSV file.

    Raises:
        ValueError: If ``num_patients < 4`` or ``cohort`` is invalid.

    Examples:
        >>> import tempfile
        >>> import pandas as pd
        >>> from pyhealth.datasets.ppmi import generate_synthetic_ppmi
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     path = generate_synthetic_ppmi(tmp, num_patients=20, seed=0)
        ...     df = pd.read_csv(path)
        >>> df.shape[0], "UPSIT" in df.columns, "PRS90" in df.columns
        (20, True, True)
    """
    if num_patients < 4:
        raise ValueError("num_patients must be at least 4.")
    if cohort not in ("ppmi", "pdbp"):
        raise ValueError(f"cohort must be 'ppmi' or 'pdbp', got {cohort!r}.")

    rng = np.random.default_rng(seed)
    shift = 0.25 if cohort == "pdbp" else 0.0
    pos_frac = 0.60 if cohort == "pdbp" else 0.68
    n_cases = max(2, min(num_patients - 2, round(num_patients * pos_frac)))
    y = np.array([1] * n_cases + [0] * (num_patients - n_cases), dtype=int)
    rng.shuffle(y)

    # Shared genetic ancestry PCs inducing population-structure confounding.
    pcs = rng.normal(loc=shift * 0.5, scale=1.0, size=(num_patients, n_pcs))

    # Clinico-demographic features (UPSIT olfactory score is strongly lower in PD).
    age = np.clip(
        61.0 + 2.5 * y + shift * 2.0 + rng.normal(0.0, 8.5, size=num_patients),
        35.0,
        90.0,
    )
    male = (rng.random(num_patients) < (0.62 * y + 0.50 * (1 - y))).astype(float)
    education = np.clip(
        np.round(15.5 + rng.normal(0.0, 2.5, size=num_patients)), 8.0, 22.0
    )
    family_history = (
        rng.random(num_patients) < (0.28 * y + 0.12 * (1 - y))
    ).astype(float)
    # Lower UPSIT indicates hyposmia/anosmia (top clinical predictor in paper).
    upsit = np.clip(
        33.5 - 9.0 * y + shift * 1.2 + rng.normal(0.0, 6.0, size=num_patients),
        5.0,
        40.0,
    )
    inf_aj = (rng.random(num_patients) < (0.14 * y + 0.07 * (1 - y))).astype(float)

    # Genetic features: PRS90 + SNP allele dosages (0/1/2) with ancestry effects.
    snp_names = [f"rs{100000 + i}" for i in range(n_snps)]
    n_causal_snps = min(6, n_snps)
    base_maf = rng.uniform(0.10, 0.45, size=n_snps)
    snps = np.zeros((num_patients, n_snps), dtype=float)
    for j in range(n_snps):
        effect = 0.12 * y if j < n_causal_snps else 0.0
        pc_effect = 0.04 * pcs[:, j % n_pcs] if n_pcs > 0 else 0.0
        p_allele = np.clip(base_maf[j] + effect + pc_effect, 0.05, 0.90)
        snps[:, j] = rng.binomial(2, p_allele).astype(float)

    snp_contrib = (
        0.25 * snps[:, :n_causal_snps].mean(axis=1)
        if n_causal_snps > 0
        else np.zeros(num_patients, dtype=float)
    )
    prs90 = (
        0.75 * y
        + snp_contrib
        + rng.normal(0.0, 0.85, size=num_patients)
    )

    # Transcriptomics: whole-blood RNA-seq log-expression (ENSG*) with signal + noise.
    ensg_names = [f"ENSG{10000000 + i:011d}" for i in range(n_transcripts)]
    n_signal_genes = min(10, n_transcripts)
    genes = rng.normal(loc=shift * 0.2, scale=1.0, size=(num_patients, n_transcripts))
    for j in range(n_signal_genes):
        sign = 1.0 if j % 2 == 0 else -1.0
        genes[:, j] += sign * 0.65 * y
    if n_pcs > 0:
        for j in range(n_transcripts):
            genes[:, j] += 0.20 * pcs[:, j % n_pcs]

    data: dict[str, object] = {
        "ID": [f"{cohort.upper()}_{i:04d}" for i in range(num_patients)],
        "PHENO": y,
        "AGE": np.round(age, 2),
        "MALE": male,
        "EDUCATION": education,
        "FAMILY_HISTORY": family_history,
        "UPSIT": np.round(upsit, 2),
        "InfAJ": inf_aj,
        "PRS90": np.round(prs90, 4),
    }
    for j, name in enumerate(snp_names):
        data[name] = snps[:, j]
    for j, name in enumerate(ensg_names):
        data[name] = np.round(genes[:, j], 4)
    for j in range(n_pcs):
        data[f"PC{j + 1}"] = np.round(pcs[:, j], 4)

    df = pd.DataFrame(data)
    if missing_rate > 0:
        feature_cols = [
            c
            for c in df.columns
            if c not in {"ID", "PHENO"} and not c.startswith("PC")
        ]
        mask = rng.random((num_patients, len(feature_cols))) < missing_rate
        # Keep at least one observed value per row across all features.
        all_missing = mask.all(axis=1)
        mask[all_missing, 0] = False
        values = df[feature_cols].to_numpy(dtype=float, copy=True)
        values[mask] = np.nan
        df[feature_cols] = values

    return _write_ppmi_csv(root, df, file_name=file_name)
