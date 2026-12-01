"""Sepsis 28-day mortality prediction on MIMIC-III (Uni-ACS reproduction).

Reproduces the MIMIC-III sepsis cohort and mortality prediction task used in:

    Li, A., Ong, M. L., Oei, C. W., Lian, W., Phua, H. P., Htet, L. H.,
    Lim, W. Y., and Motani, M. "Unified Auto Clinical Scoring (Uni-ACS)
    with Interpretable ML models." Proceedings of Machine Learning Research
    182:1-27, 2022 (Machine Learning for Healthcare).

Paper link:
    https://proceedings.mlr.press/v182/li22a.html

Reference code:
    https://github.com/llja0112/Uni-ACS

The paper proposes Uni-ACS, a framework that converts SHAP-compatible ML
models into additive integer clinical scores. This task reproduces the data
and prediction target the paper uses on MIMIC-III: predict whether a
sepsis-admitted patient dies within 28 days of admission.

Cohort (per the paper's methodology):
    - Admission has ICD-9 diagnosis code 99591 (sepsis) or 99592
      (severe sepsis).
    - Patient is at least 18 years old at the time of admission.
    - Keep only the earliest qualifying admission per patient.

Label:
    1 if the patient died within 28 calendar days of admission start,
    else 0. Derived from ``PATIENTS.dod`` (date of death) compared to
    ``ADMISSIONS.admittime``.

Features (11 total, reduced from the paper's 113 to a maintainable set):
    - Demographics: age (years, capped at 90 for MIMIC-III anonymization),
      gender (0 = female, 1 = male).
    - Medical history (binary, from ICD-9 code prefixes on the admission):
      hypertension, hyperlipidemia, diabetes.
    - Labs (median value during the admission, NaN if never measured):
      sodium, creatinine, bun, wbc, hemoglobin, lactate.

Use with:
    >>> from pyhealth.datasets import MIMIC3Dataset
    >>> from pyhealth.tasks import SepsisMortalityMIMIC3
    >>> dataset = MIMIC3Dataset(
    ...     root="/path/to/mimic-iii/1.4",
    ...     tables=["diagnoses_icd", "labevents"],
    ... )
    >>> task = SepsisMortalityMIMIC3()
    >>> samples = dataset.set_task(task)
"""

import logging
from typing import Any, ClassVar

import numpy as np
import polars as pl

from pyhealth.data import Patient

from .base_task import BaseTask

logger = logging.getLogger(__name__)


# ICD-9 codes that define the sepsis cohort
SEPSIS_ICD9: tuple[str, ...] = ("99591", "99592")

# Medical history flags: feature name -> ICD-9 code prefixes that mark it.
# A patient with any diagnosis on the admission whose ICD-9 code starts with
# one of these prefixes gets a 1 for that feature.
HISTORY_PREFIXES: dict[str, tuple[str, ...]] = {
    "hypertension": ("401", "402", "403", "404", "405"),
    "hyperlipidemia": ("2720", "2721", "2722", "2723", "2724"),
    "diabetes": ("250",),
}

# Lab features: feature name -> LABEVENTS.itemid values that record it.
# Some labs have multiple itemids (e.g. one for blood gas, one for chemistry);
# all are treated as the same feature. We take the median of all observed
# values during the admission.
LAB_ITEMIDS: dict[str, tuple[int, ...]] = {
    "sodium": (50824, 50983),
    "creatinine": (50912,),
    "bun": (51006,),
    "wbc": (51300, 51301),
    "hemoglobin": (50811, 51222),
    "lactate": (50813,),
}

# Age cap used by MIMIC-III for anonymization: patients older than 89 at
# admission have DOB shifted 300 years in the past. We follow the paper and
# cap age at 90 so these patients get a sensible value.
AGE_CAP: float = 90.0

# Minimum age (years) at admission for inclusion.
MIN_AGE: int = 18

# Mortality horizon (days from admission).
HORIZON_DAYS: int = 28


# Ordered feature names (must match the output column order of
# _build_cohort). Exposed via ``feature_names()`` for downstream models.
FEATURE_NAMES: list[str] = (
    ["age", "gender"]
    + list(HISTORY_PREFIXES.keys())
    + list(LAB_ITEMIDS.keys())
)


# Columns ``_build_cohort`` reads from the dataset's global event frame.
# The frame comes from MIMIC3Dataset loaded with
#     tables=["diagnoses_icd", "labevents"]
# (the default also loads "patients" and "admissions").
_REQUIRED_COLUMNS: tuple[str, ...] = (
    "patient_id",
    "event_type",
    "timestamp",
    "patients/gender",
    "patients/dob",
    "patients/dod",
    "admissions/hadm_id",
    "admissions/dischtime",
    "diagnoses_icd/hadm_id",
    "diagnoses_icd/icd9_code",
    "labevents/hadm_id",
    "labevents/itemid",
    "labevents/valuenum",
)


def _check_columns(df: pl.LazyFrame) -> None:
    """Raise ValueError if the event frame is missing a column we read.

    Args:
        df: The dataset's ``global_event_df``.

    Raises:
        ValueError: If a required column is missing. The message tells the
            caller which MIMIC-III tables are needed.
    """
    present = set(df.collect_schema().names())
    missing = [col for col in _REQUIRED_COLUMNS if col not in present]
    if missing:
        raise ValueError(
            f"global_event_df has no column(s) {missing}. "
            "SepsisMortalityMIMIC3 needs MIMIC-III diagnoses and labs: "
            "load MIMIC3Dataset(..., tables=['diagnoses_icd', 'labevents'])."
        )


def _parse_date(col: str) -> pl.Expr:
    """Parse a MIMIC-III timestamp string column to a ``Datetime`` expression.

    MIMIC-III stores times as ``YYYY-MM-DD HH:MM:SS``. We use millisecond
    resolution to avoid overflow for the shifted-forward dates of elderly
    patients (DOB can be ~300 years before admission).

    Args:
        col: Name of the string column to parse.

    Returns:
        A polars expression that casts ``col`` to Datetime(ms).
    """
    return pl.col(col).str.to_datetime(
        "%Y-%m-%d %H:%M:%S", time_unit="ms", strict=False
    )


def _build_cohort(df: pl.LazyFrame) -> pl.DataFrame:
    """Build the sepsis cohort with features and labels.

    Steps:
        1. Pull the earliest admission per patient that has an ICD-9 code in
           ``SEPSIS_ICD9`` and happens at or after the patient's 18th birthday.
        2. Compute the 28-day mortality label from PATIENTS.dod.
        3. Compute age (capped at 90) and gender (0/1) features.
        4. Compute history binary flags from ICD-9 code prefixes on the
           selected admission.
        5. Compute lab features as the median valuenum per itemid group over
           all labevents rows belonging to the selected admission.

    Args:
        df: The dataset's ``global_event_df``, loaded with at least
            ``tables=["diagnoses_icd", "labevents"]``.

    Returns:
        One row per cohort patient, sorted by ``patient_id`` (string), with
        columns ``patient_id``, ``hadm_id``, ``mortality`` (Int8) and the
        ``FEATURE_NAMES`` columns (all Float64, NaN where not observed).

    Raises:
        ValueError: If a required column is missing from ``df``.
    """
    _check_columns(df)

    # --- Step 1: pick the earliest qualifying sepsis admission per patient.

    # patients: one row per patient with gender and DOB (parsed).
    patients = df.filter(pl.col("event_type") == "patients").select(
        "patient_id",
        pl.col("patients/gender").alias("gender_raw"),
        _parse_date("patients/dob").alias("dob"),
        _parse_date("patients/dod").alias("dod"),
    )

    # admissions: one row per admission with admittime (= event timestamp)
    # and hadm_id. We keep the admittime as the Datetime it already is.
    admissions = df.filter(pl.col("event_type") == "admissions").select(
        "patient_id",
        pl.col("timestamp").cast(pl.Datetime("ms")).alias("admittime"),
        pl.col("admissions/hadm_id").alias("hadm_id"),
    )

    # Admissions carrying a sepsis ICD-9 code. One row per matching
    # (admission, code) pair; we only need the admission id, so dedup.
    sepsis_admission_ids = (
        df.filter(
            (pl.col("event_type") == "diagnoses_icd")
            & pl.col("diagnoses_icd/icd9_code").is_in(list(SEPSIS_ICD9))
        )
        .select(pl.col("diagnoses_icd/hadm_id").alias("hadm_id"))
        .unique()
    )

    # Join patient demographics to admissions, filter to sepsis admissions
    # and adults, then keep each patient's earliest such admission.
    cohort = (
        admissions.join(patients, on="patient_id", how="inner")
        .join(sepsis_admission_ids, on="hadm_id", how="inner")
        .with_columns(
            age=(
                (pl.col("admittime") - pl.col("dob")).dt.total_days() / 365.25
            ).clip(upper_bound=AGE_CAP)
        )
        .filter(pl.col("age") > MIN_AGE)
        .sort("patient_id", "admittime", "hadm_id")
        .group_by("patient_id", maintain_order=True)
        .first()
        .collect()
    )

    if cohort.is_empty():
        logger.warning("Sepsis cohort is empty after filtering.")
        return _empty_cohort()

    # --- Step 2: 28-day mortality label.

    # Died within 28 days of admission (non-null DOD within horizon).
    died_within_horizon = (pl.col("dod").is_not_null()) & (
        (pl.col("dod") - pl.col("admittime")).dt.total_days() <= HORIZON_DAYS
    ) & ((pl.col("dod") - pl.col("admittime")).dt.total_days() >= 0)
    cohort = cohort.with_columns(mortality=died_within_horizon.cast(pl.Int8))

    # --- Step 3: gender -> 0/1 feature.

    cohort = cohort.with_columns(
        gender=pl.when(pl.col("gender_raw") == "M")
        .then(1.0)
        .otherwise(0.0)
        .cast(pl.Float64)
    )

    # --- Step 4: medical history binary flags.

    # All diagnoses for the cohort's selected admissions.
    cohort_hadm_ids = cohort["hadm_id"].to_list()
    diag_codes = (
        df.filter(
            (pl.col("event_type") == "diagnoses_icd")
            & pl.col("diagnoses_icd/hadm_id").is_in(cohort_hadm_ids)
        )
        .select(
            pl.col("diagnoses_icd/hadm_id").alias("hadm_id"),
            pl.col("diagnoses_icd/icd9_code").alias("icd9_code"),
        )
        .collect()
    )

    # For each history feature, compute a per-admission 0/1 flag.
    for feature, prefixes in HISTORY_PREFIXES.items():
        # A diagnosis row contributes to this feature if its code starts
        # with any of the listed prefixes. Collect the matching hadm_ids.
        has_feature = (
            diag_codes.filter(
                pl.col("icd9_code").str.starts_with(prefixes[0])
                if len(prefixes) == 1
                else pl.any_horizontal(
                    [pl.col("icd9_code").str.starts_with(p) for p in prefixes]
                )
            )
            .select("hadm_id")
            .unique()
        )
        flagged_ids = set(has_feature["hadm_id"].to_list())
        cohort = cohort.with_columns(
            pl.col("hadm_id")
            .is_in(list(flagged_ids))
            .cast(pl.Float64)
            .alias(feature)
        )

    # --- Step 5: lab features (median valuenum per lab during admission).

    # Flat list of all itemids we care about, and reverse map to feature name.
    itemid_to_feature: dict[int, str] = {
        itemid: feature
        for feature, itemids in LAB_ITEMIDS.items()
        for itemid in itemids
    }
    all_itemids = list(itemid_to_feature.keys())

    labs = (
        df.filter(
            (pl.col("event_type") == "labevents")
            & pl.col("labevents/hadm_id").is_in(cohort_hadm_ids)
            & pl.col("labevents/itemid").cast(pl.Int64, strict=False).is_in(all_itemids)
        )
        .select(
            pl.col("labevents/hadm_id").alias("hadm_id"),
            pl.col("labevents/itemid")
            .cast(pl.Int64, strict=False)
            .alias("itemid"),
            pl.col("labevents/valuenum")
            .cast(pl.Float64, strict=False)
            .alias("value"),
        )
        .filter(pl.col("value").is_not_null())
        .collect()
    )

    # Map itemid to feature name, then median per (hadm_id, feature).
    if labs.is_empty():
        lab_wide = pl.DataFrame({"hadm_id": cohort["hadm_id"]})
    else:
        labs = labs.with_columns(
            feature=pl.col("itemid").replace_strict(itemid_to_feature)
        )
        lab_wide = (
            labs.group_by("hadm_id", "feature")
            .agg(pl.col("value").median())
            .pivot(on="feature", index="hadm_id", values="value")
        )

    # Ensure every expected lab column exists (as NaN) even if no cohort
    # patient ever had it measured.
    for feature in LAB_ITEMIDS:
        if feature not in lab_wide.columns:
            lab_wide = lab_wide.with_columns(
                pl.lit(None, dtype=pl.Float64).alias(feature)
            )

    cohort = cohort.join(lab_wide, on="hadm_id", how="left")

    # --- Final ordering and column selection.

    return cohort.select(
        pl.col("patient_id").cast(pl.String),
        pl.col("hadm_id").cast(pl.String),
        "mortality",
        *FEATURE_NAMES,
    ).sort("patient_id")


def _empty_cohort() -> pl.DataFrame:
    """Return an empty cohort frame with the expected schema."""
    schema: dict[str, Any] = {
        "patient_id": pl.String,
        "hadm_id": pl.String,
        "mortality": pl.Int8,
    }
    for feature in FEATURE_NAMES:
        schema[feature] = pl.Float64
    return pl.DataFrame(schema=schema)


class SepsisMortalityMIMIC3(BaseTask):
    """Predicts 28-day mortality for adult sepsis patients in MIMIC-III.

    Reproduces the data and prediction task of Li et al., "Unified Auto
    Clinical Scoring (Uni-ACS) with Interpretable ML models" (ML4H 2022,
    PMLR 182). The paper's contribution is Uni-ACS, a method to translate
    SHAP explanations of a trained model into an additive integer clinical
    score. This task provides the dataset side of that reproduction so a
    downstream model (and the Uni-ACS ablation in the example script) can be
    trained and evaluated.

    Cohort selection runs once in :meth:`pre_filter`: adult admissions with
    ICD-9 99591 or 99592, earliest per patient. Features and labels are
    stored on the task instance; :meth:`__call__` returns one sample per
    cohort patient.

    Each sample has:
        - ``patient_id`` (str): MIMIC-III ``SUBJECT_ID``.
        - ``hadm_id`` (str): MIMIC-III ``HADM_ID`` of the selected admission.
        - ``features`` (float32, shape (11,)): in ``feature_names()`` order.
        - ``mortality`` (int): 1 if the patient died within 28 days of
          admission, else 0.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> from pyhealth.tasks import SepsisMortalityMIMIC3
        >>> dataset = MIMIC3Dataset(
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["diagnoses_icd", "labevents"],
        ... )
        >>> task = SepsisMortalityMIMIC3()
        >>> samples = dataset.set_task(task)
        >>> samples[0]["features"].shape
        torch.Size([11])
    """

    task_name: str = "SepsisMortalityMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def __init__(self) -> None:
        """Initialize the task.

        Cohort state is populated by :meth:`pre_filter` (called by
        ``dataset.set_task``) and consumed by :meth:`__call__`.
        """
        super().__init__()
        # Map from patient_id string to the row index in self._features/_labels
        # /_hadm_ids. Populated by pre_filter.
        self._row_by_patient: dict[str, int] = {}
        self._features: np.ndarray | None = None
        self._labels: np.ndarray | None = None
        self._hadm_ids: list[str] | None = None

    def feature_names(self) -> list[str]:
        """Return the ordered names of the ``features`` columns.

        Returns:
            List of 11 feature names, matching the column order of the
            ``features`` tensor in each sample.
        """
        return list(FEATURE_NAMES)

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Build the sepsis cohort and cache features and labels on ``self``.

        Called once by ``dataset.set_task``. Does the cohort selection,
        label derivation and feature extraction in one pass, so
        :meth:`__call__` only has to look up a per-patient row.

        Args:
            df: The dataset's ``global_event_df``, loaded with at least
                ``tables=["diagnoses_icd", "labevents"]``.

        Returns:
            The ``patients`` rows of the cohort, so ``__call__`` runs once
            per cohort patient.

        Raises:
            ValueError: If ``df`` is missing a required column.
        """
        cohort = _build_cohort(df)

        if cohort.is_empty():
            self._row_by_patient = {}
            self._features = np.zeros(
                (0, len(FEATURE_NAMES)), dtype=np.float32)
            self._labels = np.zeros(0, dtype=np.int64)
            self._hadm_ids = []
            # Return something that yields no patients.
            return df.filter(pl.lit(False))

        patient_ids = cohort["patient_id"].to_list()
        self._row_by_patient = {pid: row for row,
                                pid in enumerate(patient_ids)}
        self._features = (
            cohort.select(FEATURE_NAMES).to_numpy().astype(np.float32)
        )
        self._labels = cohort["mortality"].to_numpy().astype(np.int64)
        self._hadm_ids = cohort["hadm_id"].to_list()

        logger.info(
            "SepsisMortalityMIMIC3 cohort: %d patients, %d deaths within "
            "%d days (%.1f%%).",
            len(patient_ids),
            int(self._labels.sum()),
            HORIZON_DAYS,
            100.0 * self._labels.mean() if len(self._labels) else 0.0,
        )

        return df.filter(
            (pl.col("event_type") == "patients")
            & pl.col("patient_id").is_in(patient_ids)
        )

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Return the sample for one cohort patient.

        Args:
            patient: A patient object from the dataset. Patients outside the
                sepsis cohort (filtered out by :meth:`pre_filter`) will not
                reach this method in normal use; if one does, an empty list
                is returned.

        Returns:
            A list containing exactly one sample dict (or empty if the
            patient is not in the cohort). The sample has ``patient_id``,
            ``hadm_id``, ``features`` and ``mortality`` keys.

        Raises:
            RuntimeError: If ``pre_filter`` has not been called first (i.e.
                the task was used outside ``dataset.set_task``).
        """
        if self._features is None:
            raise RuntimeError(
                "SepsisMortalityMIMIC3 must be used through "
                "dataset.set_task(task); pre_filter has not run."
            )
        row = self._row_by_patient.get(patient.patient_id)
        if row is None:
            return []
        return [
            {
                "patient_id": patient.patient_id,
                "hadm_id": self._hadm_ids[row],
                "features": self._features[row].copy(),
                "mortality": int(self._labels[row]),
            }
        ]
