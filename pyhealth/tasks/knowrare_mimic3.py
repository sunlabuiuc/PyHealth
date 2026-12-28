"""Rare-condition ICU prediction task for KnowRare on MIMIC-III.

KnowRare (Zhu et al., "Bridging data gaps of rare conditions in ICU: a
multi-disease adaptation approach for clinical prediction", npj Digital
Medicine 2025, https://arxiv.org/abs/2507.06432) predicts outcomes for ICU
patients whose primary condition is rare. Every sample carries, besides the
model inputs and the label, the patient's condition (the 3-character ICD-9
category of the admission's principal diagnosis) and the admission-level
diagnoses and drugs that the condition knowledge graph is built from
(:class:`~pyhealth.models.knowrare.ConditionKnowledgeGraph`).

The paper evaluates ICU mortality on eICU only; its MIMIC-III tasks are
30-day readmission and 90-day mortality from the final 48 hours of hospital
admission (because MIMIC-III ICD-9 codes are assigned at hospital
discharge). This module applies the paper's eICU ICU-mortality protocol
(first 24 hours of the ICU stay, hourly bins) to MIMIC-III, mirroring
:class:`~pyhealth.tasks.KnowRareICUMortalityMIMIC4`, reusing the YAIB
cohort and feature extraction of :mod:`pyhealth.tasks.yaib_mimic3` and the
ICD category helper of :mod:`pyhealth.tasks.knowrare_mimic4`.
"""

import re
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import polars as pl

from ..data.records import Code, Numeric, SeriesNode, StructNode
from .knowrare_mimic4 import icd_category
from .yaib_mimic3 import YAIBMortalityMIMIC3

__all__ = [
    "KnowRareICUMortalityMIMIC3",
]

# Basic ICD-9-CM syntax (numeric 3-5 digits, V-codes, E-codes with <=1 decimal).
_ICD9_RE = re.compile(
    r"^(?:[0-9]{3}(?:\.[0-9]{1,2})?|[0-9]{3,5}"
    r"|V[0-9]{2}(?:\.[0-9]{1,2})?|V[0-9]{2,4}"
    r"|E[0-9]{3}(?:\.[0-9])?|E[0-9]{3,4})$"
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


class KnowRareICUMortalityMIMIC3(YAIBMortalityMIMIC3):
    """ICU mortality from the first 24 hours, grouped by principal condition.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    The MIMIC-III counterpart of KnowRare's eICU ICU-mortality task,
    mirroring :class:`~pyhealth.tasks.KnowRareICUMortalityMIMIC4`. The
    cohort, label and dynamic features are those of
    :class:`~pyhealth.tasks.YAIBMortalityMIMIC3` (adults; ICU stays of at
    least 30 hours; death in the ICU), restricted to stays whose admission
    has a valid principal ICD-9 diagnosis (``seq_num == 1``). Each sample
    holds:

    - ``dynamic``: ``[observation_hours, 48]`` hourly YAIB variables (labs,
      vitals, urine output) for hours ``0 .. observation_hours - 1`` of the
      stay. As in the paper, each variable is forward-filled and then
      backward-filled within the stay here; the processor then fills
      variables never measured in the stay with the training mean and
      z-scores every variable with training statistics (use
      ``set_task(task, split=PatientSplit(...))`` so the statistics come
      from the training patients only).
    - ``static``: age, sex, height and weight, standardized, with
      missing-value indicators. Unlike the base YAIB median over the whole
      stay, height and weight measurements are filtered to
      ``0 <= hour < observation_hours`` so neither pre-ICU nor post-window
      measurements enter the first-``observation_hours`` prediction input.
    - ``mortality``: 1 if the patient died in the ICU (computed over the
      full stay follow-up).
    - ``hadm_id``: the hospital admission ID, used by
      :meth:`~pyhealth.models.knowrare.ConditionKnowledgeGraph.from_samples`
      (default ``visit_key="hadm_id"``) so multiple ICU stays within the
      same admission (which share the same admission-level
      ``diagnoses_icd`` set) are counted once for diagnosis co-occurrence.
    - ``condition``: the ICD-9 category (:func:`icd_category`) of the
      admission's principal diagnosis (``seq_num == 1``; ties among
      multiple ``seq_num == 1`` rows break lexicographically by
      ``icd9_code``). Admissions without a valid ``seq_num == 1`` diagnosis
      are excluded. In MIMIC-III, ``diagnoses_icd`` holds retrospective
      billing codes assigned at hospital discharge, so ``condition`` is a
      retrospective subgroup/domain tag rather than a feature available at
      ICU admission and must not be added to ``input_schema``.
    - ``diagnoses`` and ``drugs``: the admission's full-stay ICD-9
      diagnosis categories and prescribed drug names (from
      ``prescriptions``), used only to build the condition knowledge graph.
      Because they span the whole hospital admission rather than the first
      24 ICU hours, they must not be used as model inputs.

    Differences from the paper: the paper evaluates ICU mortality on eICU
    only (its MIMIC-III tasks are post-discharge 30-day readmission and
    90-day mortality from the final 48 hours of admission); YAIB's
    exclusions (ICU stays under 30 hours and deaths in the first 30 hours)
    instead of excluding hospital stays under 48 hours (MIMIC-III) or ICU
    stays under 24 hours (eICU); YAIB's hourly median aggregation (sum for
    urine output) instead of the paper's mean; the 48 YAIB variables
    instead of the paper's variable list; height and weight (restricted to
    ``0 <= hour < observation_hours``) instead of ethnicity among static
    variables; V and E ICD-9 codes are retained with version tags rather
    than dropped, matching
    :class:`~pyhealth.tasks.KnowRareICUMortalityMIMIC4`; principal
    diagnosis is assigned per admission rather than per patient (pass
    ``patient_ids`` to
    :func:`~pyhealth.tasks.knowrare_mimic4.select_rare_conditions` to
    compute patient-level prevalence).

    Requires the ``labevents``, ``chartevents``, ``outputevents``,
    ``transfers``, ``diagnoses_icd`` and ``prescriptions`` tables.

    Args:
        icu_wards: Care units counted as ICU wards, as in
            :class:`~pyhealth.tasks.YAIBMortalityMIMIC3`.
        observation_hours: Hourly bins in ``dynamic`` (24 in the paper; up
            to 25 is accepted because YAIB emits bins ``0..24``).

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset, PatientSplit
        >>> from pyhealth.tasks import KnowRareICUMortalityMIMIC3
        >>> dataset = MIMIC3Dataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["labevents", "chartevents", "outputevents",
        ...             "transfers", "diagnoses_icd", "prescriptions"],
        ... )
        >>> train, val, test = dataset.set_task(  # doctest: +SKIP
        ...     KnowRareICUMortalityMIMIC3(),
        ...     split=PatientSplit(ratios=(0.67, 0.16, 0.17), seed=0),
        ... )
    """

    task_name: str = "KnowRareICUMortalityMIMIC3"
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
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = (
        "transfers",
        "diagnoses_icd",
        "prescriptions",
    )

    def __init__(
        self,
        icu_wards: Sequence[str] | None = None,
        observation_hours: int = 24,
    ) -> None:
        super().__init__(icu_wards=icu_wards)
        if (
            isinstance(observation_hours, bool)
            or not isinstance(observation_hours, int)
            or not 1 <= observation_hours <= self.OBSERVATION_HOURS + 1
        ):
            raise ValueError(
                f"observation_hours must be an int in [1, {self.OBSERVATION_HOURS + 1}]"
            )
        self.observation_hours = observation_hours

    def _static(self, patient: Any, stays: pl.DataFrame) -> dict[int, list[float]]:
        """Computes static features using only measurements before observation end."""
        demographics = patient.get_events(event_type="patients")
        dob, sex = None, float("nan")
        if demographics:
            dob = self._parse_datetime(demographics[0].dob)
            sex = {"M": 1.0, "F": 0.0}.get(demographics[0].gender, float("nan"))

        chart = (
            self._measurements(patient, stays, self._STATIC_ITEMS)
            .filter(
                (pl.col("hour") >= 0) & (pl.col("hour") < self.observation_hours)
            )
            .group_by("stay_id", "feature")
            .agg(pl.col("value").median())
        )
        static = {
            stay_id: [self._age(dob, intime), sex, np.nan, np.nan]
            for stay_id, intime in stays.select("stay_id", "intime").iter_rows()
        }
        for stay_id, feature, value in chart.iter_rows():
            static[stay_id][2 + feature] = value
        return static

    @staticmethod
    def _admissions(patient: Any) -> dict[int, dict[str, Any]]:
        """Principal condition (seq_num == 1), diagnoses, and drugs per admission."""
        info: dict[int, dict[str, Any]] = {}
        diagnoses = patient.get_events(event_type="diagnoses_icd", return_df=True)
        if diagnoses.height:
            rows = (
                diagnoses.select(
                    pl.col("diagnoses_icd/hadm_id")
                    .cast(pl.Int64, strict=False)
                    .alias("hadm_id"),
                    pl.col("diagnoses_icd/icd9_code")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_uppercase()
                    .alias("code"),
                    pl.col("diagnoses_icd/seq_num")
                    .cast(pl.Int64, strict=False)
                    .alias("seq_num"),
                )
                .drop_nulls(["hadm_id", "code"])
                .filter(pl.col("code") != "")
                .sort(
                    "hadm_id",
                    "seq_num",
                    "code",
                    nulls_last=True,
                    maintain_order=True,
                )
            )
            for hadm_id, code, seq_num in rows.iter_rows():
                if not _ICD9_RE.fullmatch(code):
                    continue
                entry = info.setdefault(
                    hadm_id, {"condition": None, "diagnoses": set(), "drugs": set()}
                )
                category = icd_category(code, 9)
                if seq_num == 1 and entry["condition"] is None:
                    entry["condition"] = category
                entry["diagnoses"].add(category)

        drugs = patient.get_events(event_type="prescriptions", return_df=True)
        if drugs.height:
            for hadm_id, drug in (
                drugs.select(
                    pl.col("prescriptions/hadm_id")
                    .cast(pl.Int64, strict=False)
                    .alias("hadm_id"),
                    pl.col("prescriptions/drug")
                    .cast(pl.String)
                    .str.strip_chars()
                    .str.to_lowercase(),
                )
                .drop_nulls()
                .iter_rows()
            ):
                if hadm_id in info and drug:
                    info[hadm_id]["drugs"].add(drug)
        return info

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples = super().__call__(patient)
        if not samples:
            return []
        stay_to_hadm = {
            stay_id: hadm_id
            for stay_id, hadm_id in self._stays(patient)
            .select("stay_id", "hadm_id")
            .iter_rows()
            if hadm_id is not None
        }
        admissions = self._admissions(patient)
        out = []
        for sample in samples:
            hadm_id = stay_to_hadm.get(sample["stay_id"])
            info = admissions.get(hadm_id) if hadm_id is not None else None
            if info is None or info["condition"] is None:
                continue
            values = _dynamic_values(sample["dynamic"], len(self.DYNAMIC_FEATURES))
            dynamic = _fill_both_ways(values[: self.observation_hours])
            out.append(
                {
                    **sample,
                    "hadm_id": hadm_id,
                    "dynamic": dynamic.astype(np.float32),
                    "static": _static_values(sample["static"]),
                    "condition": info["condition"],
                    "diagnoses": sorted(info["diagnoses"]),
                    "drugs": sorted(info["drugs"]),
                }
            )
        return out
