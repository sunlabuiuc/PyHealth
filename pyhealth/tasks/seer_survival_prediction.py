"""Fixed-horizon cancer survival prediction on SEER.

Author: Howard Liu (NetID: yl140)
Paper: Hegselmann S, Greulich L, Varghese J, Dugas M. Reproducible Survival
    Prediction with SEER Cancer Data. MLHC 2018, PMLR 85:49-66.
Paper link: https://proceedings.mlr.press/v85/hegselmann18a.html
Description: Labels each SEER tumor record with whether the patient survived
    a fixed number of months after diagnosis (Algorithm 1 of the paper) and
    encodes the diagnosis-time attributes in the paper's two ways.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, ClassVar, Literal

from .base_task import BaseTask

#: Outcome columns, known only after diagnosis; never features.
SEER_OUTCOME_COLUMNS: frozenset[str] = frozenset(
    {
        "survival_months",
        "survival_days",
        "survival_months_flag",
        "seer_cause_specific_death_classification",
        "seer_other_cause_of_death_classification",
        "vital_status_recode_study_cutoff_used",
        "cod_to_site_recode",
        "cod_to_site_rec_km",
        "cod_to_site_recode_icd_o_3_2023_revision",
        "cod_to_site_recode_icd_o_3_2023_revision_expanded_1999",
        "age_at_death_with_single_ages_and_90",
        "age_at_death_with_1_yr_olds_and_90",
        "year_of_death_recode",
        "year_of_follow_up_recode",
    }
)

#: Default diagnosis-time predictors (2004-2015 cases).
#: Excludes treatment and multiple-primary fields (updated after diagnosis).
SEER_DEFAULT_FEATURES: tuple[str, ...] = (
    "age_recode_with_single_ages_and_85",
    "sex",
    "race_recode_w_b_ai_api",
    "origin_recode_nhia_hispanic_non_hisp",
    "marital_status_at_diagnosis",
    "year_of_diagnosis",
    "primary_site",
    "histologic_type_icd_o_3",
    "behavior_code_icd_o_3",
    "grade_recode_thru_2017",
    "laterality",
    "diagnostic_confirmation",
    "type_of_reporting_source",
    "derived_ajcc_stage_group_6th_ed_2004_2015",
    "derived_ajcc_t_6th_ed_2004_2015",
    "derived_ajcc_n_6th_ed_2004_2015",
    "derived_ajcc_m_6th_ed_2004_2015",
    "summary_stage_2000_1998_2017",
    "cs_tumor_size_2004_2015",
    "cs_extension_2004_2015",
    "cs_lymph_nodes_2004_2015",
    "cs_mets_at_dx_2004_2015",
    "cs_tumor_size_ext_eval_2004_2015",
    "cs_reg_node_eval_2004_2015",
    "cs_mets_eval_2004_2015",
    "regional_nodes_examined_1988",
    "regional_nodes_positive_1988",
    "cs_site_specific_factor_1_2004_2017_varying_by_schema",
    "cs_site_specific_factor_2_2004_2017_varying_by_schema",
    "cs_site_specific_factor_3_2004_2017_varying_by_schema",
    "cs_site_specific_factor_4_2004_2017_varying_by_schema",
    "cs_site_specific_factor_5_2004_2017_varying_by_schema",
    "cs_site_specific_factor_6_2004_2017_varying_by_schema",
    "er_status_recode_breast_cancer_1990",
    "pr_status_recode_breast_cancer_1990",
    "breast_adjusted_ajcc_6th_stage_1988_2015",
    "breast_adjusted_ajcc_6th_t_1988_2015",
    "breast_adjusted_ajcc_6th_n_1988_2015",
    "breast_adjusted_ajcc_6th_m_1988_2015",
)

#: Quantities; kept as numbers under ``encoding="onehot"``.
SEER_CONTINUOUS_FEATURES: tuple[str, ...] = (
    "age_recode_with_single_ages_and_85",
    "year_of_diagnosis",
    "cs_tumor_size_2004_2015",
    "regional_nodes_examined_1988",
    "regional_nodes_positive_1988",
)

#: Non-quantity codes of continuous features (CS/NAACCR rules).
#: Tumor size: 888, 990-999. Node counts: 95-99.
SEER_SPECIAL_CODES: dict[str, frozenset[int]] = {
    "cs_tumor_size_2004_2015": frozenset({888, *range(990, 1000)}),
    "regional_nodes_examined_1988": frozenset(range(95, 100)),
    "regional_nodes_positive_1988": frozenset(range(95, 100)),
}

Encoding = Literal["onehot", "numeric"]
CompetingRisk = Literal["drop", "negative"]

_AGE = re.compile(r"^(\d+)\+?\s*years?$", re.IGNORECASE)
_MISSING = "<missing>"


def _number(value: Any) -> float | None:
    """Parses a number or an age label such as ``85+ years``, else None."""
    if value is None:
        return None
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        match = _AGE.match(text)
        return float(match.group(1)) if match else None
    return number if math.isfinite(number) else None


def _survival_months(value: Any) -> int | None:
    """Parses survival months; None if unknown (blank or a label)."""
    number = _number(value)
    if number is None or number < 0:
        return None
    return int(number)


def _died_of_cancer(value: Any) -> bool:
    """Whether the cause-specific death classification is a cancer death."""
    if value is None:
        return False
    text = str(value).strip().casefold()
    return text.startswith("dead (attributable to this cancer")


def _vital_status(value: Any) -> bool | None:
    """True if dead, False if alive, None if the vital status is unknown."""
    if value is None:
        return None
    text = str(value).strip().casefold()
    return {"dead": True, "alive": False}.get(text)


class SEERSurvivalPrediction(BaseTask):
    """Predict whether a cancer patient survives a fixed time after diagnosis.

    The benchmark of Hegselmann et al., *Reproducible Survival Prediction
    with SEER Cancer Data* (MLHC 2018), on
    :class:`~pyhealth.datasets.SEERDataset`: binary classification from
    attributes known at diagnosis, one sample per tumor record.

    **Label.** ``survived`` follows Algorithm 1 of the paper for a horizon of
    *n* months:

    - 1 if the survival time is at least *n* months.
    - 0 if the patient died of this cancer before *n* months.
    - No label otherwise: lost to follow-up or died of another cause before
      *n* months, or unknown survival time. The record is left out.

    ``competing_risk="negative"`` labels deaths from other causes before *n*
    months 0 instead, an all-cause label. It needs the *Vital status recode*
    column.

    **Features.** ``encoding`` chooses the input representation:

    - ``"onehot"`` (the paper's 1-N-ENC): ``numeric`` holds the continuous
      features scaled to [0, 1], and ``categorical`` holds one
      ``column=value`` token per feature. A special code such as 999 is a
      missing number (0 after scaling) with its own token.
    - ``"numeric"`` (the paper's default): ``numeric`` holds every feature
      as a number scaled to [0, 1], special codes included. Text values need
      ``category_codes``.

    Scaling ranges and the token vocabulary are fitted on the training
    patients when ``set_task`` is given a ``split``.

    Args:
        horizon_months: The horizon *n* in months. The paper uses 12 and 60.
        encoding: ``"onehot"`` (default) or ``"numeric"``.
        competing_risk: ``"drop"`` (default, the paper's rule) or
            ``"negative"``.
        site: Keep only records whose ``site_column`` equals this value,
            ignoring case, for example ``"Lung and Bronchus"``. Defaults to
            all records.
        site_column: Column ``site`` is compared with.
        diagnosis_years: First and last year of diagnosis to keep,
            inclusive, for example ``(2004, 2009)``. Defaults to all years.
        feature_columns: Columns used as features. Defaults to those of
            ``SEER_DEFAULT_FEATURES`` that the export contains.
        continuous_columns: Features that measure a quantity. Defaults to
            ``SEER_CONTINUOUS_FEATURES``.
        category_codes: ``{column: {text value: code}}`` for
            ``encoding="numeric"``, from
            :meth:`~pyhealth.datasets.SEERDataset.category_codes`.

    Raises:
        TypeError: If ``horizon_months`` is not an integer.
        ValueError: If an option is out of range, a feature is an outcome
            column, or a continuous column is not a feature.

    Examples:
        >>> from pyhealth.datasets import SEERDataset
        >>> from pyhealth.tasks import SEERSurvivalPrediction
        >>> dataset = SEERDataset(root="/data/seer/lung")  # doctest: +SKIP
        >>> task = SEERSurvivalPrediction(horizon_months=60)
        >>> task.input_schema["categorical"]
        'sequence'
        >>> train, valid, test = dataset.set_task(  # doctest: +SKIP
        ...     task, split=dataset.temporal_split()
        ... )
        >>> numeric = SEERSurvivalPrediction(  # doctest: +SKIP
        ...     encoding="numeric", category_codes=dataset.category_codes()
        ... )
    """

    task_name: str = "SEERSurvivalPrediction"
    input_schema: dict[str, Any]
    output_schema: ClassVar[dict[str, Any]] = {"survived": "binary"}

    _EVENT_TYPE: ClassVar[str] = "seer"
    _NUMERIC_SCHEMA: ClassVar[tuple[str, dict[str, Any]]] = (
        "tensor",
        {"normalization": "minmax", "impute_strategy": "zero"},
    )

    def __init__(
        self,
        horizon_months: int = 12,
        encoding: Encoding = "onehot",
        competing_risk: CompetingRisk = "drop",
        site: str | None = None,
        site_column: str = "site_recode_icd_o_3_who_2008",
        diagnosis_years: tuple[int, int] | None = None,
        feature_columns: Sequence[str] | None = None,
        continuous_columns: Sequence[str] | None = None,
        category_codes: Mapping[str, Mapping[str, int]] | None = None,
    ) -> None:
        if isinstance(horizon_months, bool) or not isinstance(horizon_months, int):
            raise TypeError(f"horizon_months must be an integer, got {horizon_months}")
        if horizon_months <= 0:
            raise ValueError(f"horizon_months must be positive, got {horizon_months}")
        if encoding not in ("onehot", "numeric"):
            raise ValueError(f"encoding must be 'onehot' or 'numeric', got {encoding}")
        if competing_risk not in ("drop", "negative"):
            raise ValueError(
                f"competing_risk must be 'drop' or 'negative', got {competing_risk}"
            )
        if diagnosis_years is not None and diagnosis_years[0] > diagnosis_years[1]:
            raise ValueError(f"diagnosis_years {diagnosis_years} is not ordered")
        if feature_columns is not None:
            feature_columns = tuple(feature_columns)
            if not feature_columns:
                raise ValueError("feature_columns must not be empty")
            leaks = sorted(set(feature_columns) & SEER_OUTCOME_COLUMNS)
            if leaks:
                raise ValueError(
                    f"{leaks} are known only after diagnosis and cannot be features"
                )
        continuous = (
            tuple(continuous_columns)
            if continuous_columns is not None
            else SEER_CONTINUOUS_FEATURES
        )
        if feature_columns is not None and continuous_columns is not None:
            unknown = sorted(set(continuous) - set(feature_columns))
            if unknown:
                raise ValueError(f"continuous_columns {unknown} are not features")

        self.horizon_months = horizon_months
        self.encoding = encoding
        self.competing_risk = competing_risk
        self.site = site
        self.site_column = site_column
        self.diagnosis_years = (
            None
            if diagnosis_years is None
            else (int(diagnosis_years[0]), int(diagnosis_years[1]))
        )
        self.feature_columns = feature_columns
        self.continuous_columns = continuous
        self.category_codes = {
            column: dict(codes) for column, codes in (category_codes or {}).items()
        }
        self.input_schema = {"numeric": self._NUMERIC_SCHEMA}
        if encoding == "onehot":
            self.input_schema["categorical"] = "sequence"
        super().__init__()

    def label(self, record: Any) -> int | None:
        """Labels one tumor record.

        Args:
            record: A ``seer`` event, or any mapping with the outcome columns.

        Returns:
            1 if the patient survived ``horizon_months``, 0 if not, and None
            if the record has no label and is left out.

        Raises:
            KeyError: If ``competing_risk="negative"`` and the export has no
                ``vital_status_recode_study_cutoff_used`` column.

        Examples:
            >>> task = SEERSurvivalPrediction(horizon_months=12)
            >>> death = "Dead (attributable to this cancer dx)"
            >>> other = "Alive or dead of other cause"
            >>> column = "seer_cause_specific_death_classification"
            >>> task.label({"survival_months": "0012", column: death})
            1
            >>> task.label({"survival_months": "0011", column: death})
            0
            >>> task.label({"survival_months": "0011", column: other}) is None
            True
        """
        months = _survival_months(record["survival_months"])
        if months is None:
            return None
        if months >= self.horizon_months:
            return 1
        if _died_of_cancer(record["seer_cause_specific_death_classification"]):
            return 0
        if self.competing_risk == "negative":
            if "vital_status_recode_study_cutoff_used" not in record:
                raise KeyError(
                    "competing_risk='negative' needs the SEER*Stat variable "
                    "'Vital status recode (study cutoff used)' in the export"
                )
            if _vital_status(record["vital_status_recode_study_cutoff_used"]):
                return 0
        return None

    def _features(self, record: Any) -> tuple[str, ...]:
        """The feature columns for this export, in a fixed order."""
        if self.feature_columns is not None:
            missing = [name for name in self.feature_columns if name not in record]
            if missing:
                raise KeyError(f"Feature columns {missing} are not in the export")
            return self.feature_columns
        features = tuple(name for name in SEER_DEFAULT_FEATURES if name in record)
        if not features:
            raise KeyError(
                "The export has none of SEER_DEFAULT_FEATURES; pass feature_columns"
            )
        return features

    def _encode(self, record: Any) -> dict[str, list]:
        """Encodes the features of one record for ``self.encoding``."""
        numeric: list[float] = []
        tokens: list[str] = []
        for name in self._features(record):
            raw = record[name]
            text = _MISSING if raw is None else str(raw).strip()
            number = _number(raw)
            if self.encoding == "numeric":
                if number is None and raw is not None:
                    codes = self.category_codes.get(name, {})
                    if text not in codes:
                        raise ValueError(
                            f"{name} has the text value {text!r}; pass "
                            "category_codes=dataset.category_codes() to "
                            "encode it as a number"
                        )
                    number = float(codes[text])
                numeric.append(math.nan if number is None else number)
            elif name in self.continuous_columns:
                special = number is None or int(number) in SEER_SPECIAL_CODES.get(
                    name, ()
                )
                numeric.append(math.nan if special else number)
                tokens.append(f"{name}={text}" if special else f"{name}=<number>")
            else:
                tokens.append(f"{name}={text}")
        if not numeric:
            raise ValueError(
                "encoding='onehot' needs at least one continuous feature in the "
                f"export; continuous_columns is {list(self.continuous_columns)}"
            )
        sample: dict[str, list] = {"numeric": numeric}
        if self.encoding == "onehot":
            sample["categorical"] = tokens
        return sample

    def _in_cohort(self, record: Any) -> bool:
        """Whether a record passes the site and diagnosis-year filters."""
        if self.site is not None:
            value = record[self.site_column]
            if value is None or str(value).strip().casefold() != self.site.casefold():
                return False
        if self.diagnosis_years is not None:
            year = _number(record["year_of_diagnosis"])
            first, last = self.diagnosis_years
            if year is None or not first <= year <= last:
                return False
        return True

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the samples of one patient.

        Args:
            patient: A SEER patient with one ``seer`` event per tumor record.

        Returns:
            One sample per record that is in the cohort and has a label, with
            ``patient_id``, ``record_id``, the encoded features and
            ``survived``. The list is empty if no record qualifies.
        """
        samples = []
        for index, record in enumerate(patient.get_events(event_type=self._EVENT_TYPE)):
            if not self._in_cohort(record):
                continue
            survived = self.label(record)
            if survived is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "record_id": f"{patient.patient_id}_{index}",
                    **self._encode(record),
                    "survived": survived,
                }
            )
        return samples
