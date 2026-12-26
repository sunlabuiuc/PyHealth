"""Rare-condition ICU prediction task for KnowRare on eICU-CRD.

KnowRare (Zhu et al., "Bridging data gaps of rare conditions in ICU: a
multi-disease adaptation approach for clinical prediction", npj Digital
Medicine 2025, https://arxiv.org/abs/2507.06432) predicts outcomes for ICU
patients whose primary condition is rare. Every sample carries, besides the
model inputs and the label, the stay's primary ICD condition, the hospital
visit identifier (``patienthealthsystemstayid``), and the stay-level
diagnoses and medications that the condition knowledge graph is built from
(:class:`~pyhealth.models.knowrare.ConditionKnowledgeGraph`).

This module implements KnowRare's eICU ICU mortality setting (first 24
hours of the ICU stay, hourly bins), reusing the YAIB cohort and feature
extraction of :mod:`pyhealth.tasks.yaib_eicu` and the ICD category helper
of :mod:`pyhealth.tasks.knowrare_mimic4`.
"""

import re
from typing import Any, ClassVar

import numpy as np
import polars as pl

from ..data.records import Code, Numeric, SeriesNode, StructNode
from .knowrare_mimic4 import icd_category
from .yaib_eicu import YAIBMortalityEICU

__all__ = [
    "KnowRareICUMortalityEICU",
]

# Pre-dot syntax patterns for ICD-9-CM and ICD-10-CM codes.
_ICD9_NUM_RE = re.compile(r"^(?:[0-9]{3}(?:\.[0-9]{1,2})?|[0-9]{3,5})$")
_ICD9_V_RE = re.compile(r"^(?:V[0-9]{2}(?:\.[0-9]{1,2})?|V[0-9]{2,4})$")
_ICD9_E_DOT_RE = re.compile(r"^E[0-9]{3}\.[0-9]$")
_ICD9_E_NODOT_RE = re.compile(r"^E(?:0[0-2][0-9]|030|[89][0-9]{2})[0-9]?$")
_ICD10_RE = re.compile(
    r"^(?:[A-Z][0-9][0-9A-Z](?:\.[0-9A-Z]{1,4})?|[A-Z][0-9][0-9A-Z][0-9A-Z]{0,4})$"
)


def _fill_both_ways(values: np.ndarray) -> np.ndarray:
    """Forward-fills, then backward-fills, each column (NaN = missing)."""
    values = values.copy()
    for column in range(values.shape[1]):
        series = values[:, column]
        observed = np.flatnonzero(~np.isnan(series))
        if observed.size == 0:
            continue
        last = np.maximum.accumulate(
            np.where(~np.isnan(series), np.arange(len(series)), -1)
        )
        last[last < 0] = observed[0]
        values[:, column] = series[last]
    return values


def _parse_icd_token(token: str) -> tuple[int, str] | None:
    """Validates one raw eICU code token (before stripping dots) -> (ver, clean)."""
    if not token:
        return None
    if _ICD9_NUM_RE.fullmatch(token):
        return 9, token.replace(".", "")
    if _ICD9_V_RE.fullmatch(token):
        return 9, token.replace(".", "")
    if _ICD9_E_DOT_RE.fullmatch(token):
        return 9, token.replace(".", "")
    if "." not in token and _ICD9_E_NODOT_RE.fullmatch(token):
        return 9, token
    if _ICD10_RE.fullmatch(token):
        return 10, token.replace(".", "")
    return None


def _eicu_icd_categories(raw_code: str | None) -> list[str]:
    """Parses eICU's ``diagnosis.icd9code`` cell into versioned ICD categories.

    In eICU-CRD, ``diagnosis.icd9code`` often pairs ICD-9 and ICD-10 codes in
    one comma-separated string (e.g. ``"038.9, A41.9"``), lists multiple
    codes of the same version (e.g. ``"980.0, E980.2, T51.0"``), contains an
    ICD-10 code alone (e.g. ``"R51"`` or ``"E87.1"``), or is blank/malformed.
    Each comma-separated token is validated against ICD-9-CM / ICD-10-CM
    syntax *before* removing dots so malformed tokens (e.g. ``"1"``,
    ``"12ABC"``, ``"A4..1.9"``, ``"n/a"``) are rejected rather than coerced
    into bogus categories.

    When any ICD-9 token is present, all distinct ICD-9 categories in the
    cell are returned in order (ignoring ICD-10 translations so pairs like
    ``"038.9, A41.9"`` count once, while multi-code cells like
    ``"980.0, E980.2, T51.0"`` keep both ``ICD9:980`` and ``ICD9:E980``).
    Otherwise all distinct ICD-10 categories in the cell are returned. Dotted
    ``E``-codes distinguish ICD-9 (3 digits before dot and 1 digit after,
    e.g. ``E001.0``, ``E888.9``) from ICD-10 (2 digits before dot, e.g.
    ``E87.1``, ``E88.8``). Dotless ``E000``-``E030`` / ``E800``-``E999`` and
    all-digit ``V``-codes (e.g. ``V30.00``) remain inherently ambiguous
    without a version column and are mapped to ICD-9.
    """
    if raw_code is None:
        return []
    candidates: list[tuple[int, str]] = []
    for raw_part in str(raw_code).split(","):
        parsed = _parse_icd_token(raw_part.strip().upper())
        if parsed is not None:
            candidates.append(parsed)
    if not candidates:
        return []

    preferred = 9 if any(v == 9 for v, _ in candidates) else 10
    seen: list[str] = []
    for version, clean in candidates:
        if version != preferred:
            continue
        category = icd_category(clean, version)
        if category not in seen:
            seen.append(category)
    return seen


def _eicu_icd_category(raw_code: str | None) -> str | None:
    """Returns the first preferred ICD category from an eICU ``icd9code`` cell."""
    categories = _eicu_icd_categories(raw_code)
    return categories[0] if categories else None


def _dynamic_values(record: Any, n_features: int) -> np.ndarray:
    """Values of a YAIB ``dynamic`` field as a 2D array (``Record`` or legacy dict)."""
    if isinstance(record, SeriesNode):
        if not record.data:
            return np.empty((0, n_features), dtype=np.float64)
        return np.stack(
            [np.asarray(row.data, dtype=np.float64) for row in record.data]
        )
    return np.asarray(record["values"], dtype=np.float64)


def _slot_float(record: StructNode, name: str) -> float:
    node = record.data.get(name)
    if isinstance(node, Numeric):
        return float(np.asarray(node.data, dtype=np.float64).item())
    return float("nan")


def _static_values(record: Any) -> list[float]:
    """YAIB ``static`` as ``[age, sex, height, weight]`` floats.

    The YAIB tasks emit a ``StructNode`` whose ``sex`` slot is a ``Code``
    (``"male"``/``"female"``) and whose other slots are ``Numeric``;
    omitted slots become ``nan``. Legacy ``Numeric``/dict records are
    still accepted.
    """
    if isinstance(record, StructNode):
        sex_node = record.data.get("sex")
        sex = float("nan")
        if isinstance(sex_node, Code):
            sex = {"male": 1.0, "female": 0.0}.get(sex_node.code, float("nan"))
        elif isinstance(sex_node, Numeric):
            sex = float(np.asarray(sex_node.data, dtype=np.float64).item())
        return [
            _slot_float(record, "age"),
            sex,
            _slot_float(record, "height"),
            _slot_float(record, "weight"),
        ]
    if isinstance(record, Numeric):
        return list(np.asarray(record.data, dtype=np.float64))
    return list(record["values"][0])


class KnowRareICUMortalityEICU(YAIBMortalityEICU):
    """ICU mortality from the first 24 hours, grouped by primary condition.

    Works with :class:`~pyhealth.datasets.eICUDataset`.

    The eICU-CRD task for KnowRare's ICU-mortality setting. The cohort,
    label and features are those of
    :class:`~pyhealth.tasks.YAIBMortalityEICU` (adults; ICU stays of at
    least 30 hours; death in the ICU), restricted to stays that have a
    ``Primary`` diagnosis with a valid ICD code recorded strictly before
    the end of the observation window (``diagnosisoffset < observation_hours
    * 60``). Each sample holds:

    - ``dynamic``: ``[observation_hours, 48]`` hourly YAIB variables (labs,
      vitals, urine output) for hours ``0 .. observation_hours - 1`` of the
      stay. As in the paper, each variable is forward-filled and then
      backward-filled within the stay here; the processor then fills
      variables never measured in the stay with the training mean and
      z-scores every variable with training statistics (use
      ``set_task(task, split=PatientSplit(...))`` so the statistics come
      from the training patients only).
    - ``static``: age, sex, admission height and admission weight from
      ``patient.csv``, standardized, with missing-value indicators.
    - ``mortality``: 1 if the patient died in the ICU.
    - ``patienthealthsystemstayid``: the hospital visit identifier from
      ``patient.csv`` (exposed as metadata). Because eICU ``diagnosis``
      rows are keyed per ICU stay (``stay_id`` / ``patientunitstayid``) and
      :meth:`~pyhealth.models.knowrare.ConditionKnowledgeGraph.from_samples`
      keeps only the first sample's diagnoses per ``visit_key`` when
      counting diagnosis co-occurrence (without unioning across stays), pass
      ``visit_key="stay_id"`` when building the eICU graph so comorbidities
      from later ICU stays in the same hospitalization are not dropped and
      diagnosis edges remain order-invariant.
    - ``condition``: the ICD category of the stay's earliest ``Primary``
      diagnosis with a non-null ``diagnosisoffset < observation_hours * 60``
      and a valid ICD code (ties in ``diagnosisoffset`` break
      lexicographically by ``icd9code``). Used only as KnowRare's domain
      label and must not be added to ``input_schema``.
    - ``diagnoses`` and ``drugs``: stay-level metadata used only to build
      the condition knowledge graph (never model inputs). ``diagnoses``
      contains all valid ICD categories recorded for the stay across the
      ``diagnosis`` table; ``drugs`` contains active medication orders from
      ``medication`` with a non-null
      ``drugstartoffset <= observation_hours * 60``, excluding orders
      explicitly marked as cancelled (``drugordercancelled == "Yes"``) and
      retaining orders marked ``"No"``, blank, or null.

    Differences from the paper and authors' reference preprocessing:

    - **Cohort & aggregation**: YAIB's exclusions (ICU stays under 30 hours
      and deaths in the first 30 hours) instead of excluding stays under 24
      hours; YAIB's hourly median aggregation (sum for urine output)
      instead of the paper's mean; the 48 YAIB variables instead of the
      paper's variable list; height and weight instead of ethnicity among
      static variables.
    - **Medication table**: the paper text does not name the eICU drug
      table, while the authors' reference preprocessing script queries
      ``admissiondrug`` (pre-admission medications, ``drugoffset <= 1440``).
      Because :class:`~pyhealth.datasets.eICUDataset` configures
      ``medication`` rather than ``admissiondrug``, this task uses
      ``medication`` (active ICU medication orders, which do not guarantee
      actual administration and differ semantically from pre-admission
      drugs), excluding explicitly cancelled orders and restricting to
      ``drugstartoffset <= observation_hours * 60``.
    - **ICD codes & granularity**: V, E, and ICD-10-only codes are retained
      with version tags rather than dropped, matching
      :class:`~pyhealth.tasks.KnowRareICUMortalityMIMIC4`, so the number of
      distinct conditions differs from the paper's 303 ICD-9-only codes
      (and dotless ``E000``-``E030`` / ``E800``-``E999`` and all-digit
      ``V``-codes remain ambiguous between ICD-9 and ICD-10 without an
      external version column). Primary condition is assigned per ICU stay
      rather than per patient; pass ``patient_ids`` to
      :func:`~pyhealth.tasks.knowrare_mimic4.select_rare_conditions` for
      patient-level prevalence.

    Requires the ``lab``, ``vitalperiodic``, ``vitalaperiodic``,
    ``intakeoutput``, ``respiratorycharting``, ``nursecharting``,
    ``diagnosis`` and ``medication`` tables.

    Args:
        observation_hours: Hourly bins in ``dynamic`` (24 in the paper; up
            to 25 is accepted because YAIB emits bins ``0..24``).

    Examples:
        >>> from pyhealth.datasets import eICUDataset, PatientSplit
        >>> from pyhealth.tasks import KnowRareICUMortalityEICU
        >>> dataset = eICUDataset(  # doctest: +SKIP
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=["lab", "vitalperiodic", "vitalaperiodic",
        ...             "intakeoutput", "respiratorycharting",
        ...             "nursecharting", "diagnosis", "medication"],
        ... )
        >>> train, val, test = dataset.set_task(  # doctest: +SKIP
        ...     KnowRareICUMortalityEICU(),
        ...     split=PatientSplit(ratios=(0.67, 0.16, 0.17), seed=0),
        ... )
    """

    task_name: str = "KnowRareICUMortalityEICU"
    input_fields: ClassVar[tuple[str, ...]] = ()
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": ("tensor", {"normalization": "zscore", "impute_strategy": "zero"}),
        "static": (
            "tensor",
            {
                "normalization": "zscore",
                "missing_indicators": True,
                "impute_strategy": "zero",
            },
        ),
    }
    output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = ("diagnosis", "medication")
    _REQUIRED_DIAG_COLUMNS: ClassVar[tuple[str, ...]] = (
        "diagnosis/patientunitstayid",
        "diagnosis/icd9code",
        "diagnosis/diagnosispriority",
        "diagnosis/diagnosisoffset",
    )
    _REQUIRED_MED_COLUMNS: ClassVar[tuple[str, ...]] = (
        "medication/patientunitstayid",
        "medication/drugname",
        "medication/drugstartoffset",
        "medication/drugordercancelled",
    )

    def __init__(self, observation_hours: int = 24) -> None:
        super().__init__()
        if (
            isinstance(observation_hours, bool)
            or not isinstance(observation_hours, int)
            or not 1 <= observation_hours <= self.OBSERVATION_HOURS + 1
        ):
            raise ValueError(
                f"observation_hours must be an int in [1, {self.OBSERVATION_HOURS + 1}]"
            )
        self.observation_hours = observation_hours

    def _validate_graph_columns(self, columns: list[str] | tuple[str, ...]) -> None:
        """Checks required diagnosis and medication columns regardless of row count."""
        col_set = set(columns)
        missing_diag = [c for c in self._REQUIRED_DIAG_COLUMNS if c not in col_set]
        if missing_diag:
            raise ValueError(
                f"{self.task_name} requires diagnosis columns {missing_diag}."
            )
        missing_med = [c for c in self._REQUIRED_MED_COLUMNS if c not in col_set]
        if missing_med:
            raise ValueError(
                f"{self.task_name} requires medication columns {missing_med}."
            )

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Validates required eICU tables and graph columns before filtering."""
        df = super().pre_filter(df)
        self._validate_graph_columns(df.collect_schema().names())
        return df

    def _stay_graph_info(self, patient: Any) -> dict[int, dict[str, Any]]:
        """Primary condition (< window), diagnoses, and <= window drugs per stay."""
        cutoff_minutes = float(self.observation_hours * 60)
        info: dict[int, dict[str, Any]] = {}

        diagnoses = patient.get_events(event_type="diagnosis", return_df=True)
        meds = patient.get_events(event_type="medication", return_df=True)
        self._validate_graph_columns(diagnoses.columns)

        if diagnoses.height:
            rows = (
                diagnoses.select(
                    pl.col("diagnosis/patientunitstayid")
                    .cast(pl.Int64, strict=False)
                    .alias("stay_id"),
                    pl.col("diagnosis/icd9code")
                    .cast(pl.String)
                    .str.strip_chars()
                    .alias("raw_code"),
                    pl.col("diagnosis/diagnosispriority")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .alias("priority"),
                    pl.col("diagnosis/diagnosisoffset")
                    .cast(pl.Float64, strict=False)
                    .alias("offset"),
                )
                .drop_nulls(["stay_id", "raw_code"])
                .sort(
                    "stay_id",
                    "offset",
                    "raw_code",
                    nulls_last=True,
                    maintain_order=True,
                )
            )
            for stay_id, raw_code, priority, offset in rows.iter_rows():
                categories = _eicu_icd_categories(raw_code)
                if not categories:
                    continue
                entry = info.setdefault(
                    stay_id, {"condition": None, "diagnoses": set(), "drugs": set()}
                )
                if (
                    priority == "primary"
                    and entry["condition"] is None
                    and offset is not None
                    and offset < cutoff_minutes
                ):
                    entry["condition"] = categories[0]
                entry["diagnoses"].update(categories)

        if meds.height:
            for stay_id, drug, start_offset, cancelled in (
                meds.select(
                    pl.col("medication/patientunitstayid")
                    .cast(pl.Int64, strict=False)
                    .alias("stay_id"),
                    pl.col("medication/drugname")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .alias("drug"),
                    pl.col("medication/drugstartoffset")
                    .cast(pl.Float64, strict=False)
                    .alias("start_offset"),
                    pl.col("medication/drugordercancelled")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase()
                    .alias("cancelled"),
                )
                .drop_nulls(["stay_id", "drug", "start_offset"])
                .iter_rows()
            ):
                if (
                    stay_id in info
                    and drug
                    and start_offset <= cutoff_minutes
                    and (cancelled is None or cancelled in ("", "no"))
                ):
                    info[stay_id]["drugs"].add(drug)
        return info

    @staticmethod
    def _stay_to_visit(patient: Any) -> dict[int, int]:
        """Maps each ICU stay ID to its hospital visit ID."""
        stays = patient.get_events(event_type="patient", return_df=True)
        if (
            stays.height == 0
            or "patient/patienthealthsystemstayid" not in stays.columns
        ):
            return {}
        return {
            stay_id: visit_id
            for stay_id, visit_id in stays.select(
                pl.col("patient/patientunitstayid").cast(pl.Int64, strict=False),
                pl.col("patient/patienthealthsystemstayid").cast(
                    pl.Int64, strict=False
                ),
            )
            .drop_nulls()
            .iter_rows()
        }

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples = super().__call__(patient)
        if not samples:
            return []
        stay_info = self._stay_graph_info(patient)
        stay_to_visit = self._stay_to_visit(patient)
        out = []
        for sample in samples:
            stay_id = sample["stay_id"]
            info = stay_info.get(stay_id)
            if info is None or info["condition"] is None:
                continue
            values = _dynamic_values(sample["dynamic"], len(self.DYNAMIC_FEATURES))
            dynamic = _fill_both_ways(values[: self.observation_hours])
            out.append(
                {
                    **sample,
                    "patienthealthsystemstayid": stay_to_visit.get(stay_id),
                    "dynamic": dynamic.astype(np.float32),
                    "static": _static_values(sample["static"]),
                    "condition": info["condition"],
                    "diagnoses": sorted(info["diagnoses"]),
                    "drugs": sorted(info["drugs"]),
                }
            )
        return out
