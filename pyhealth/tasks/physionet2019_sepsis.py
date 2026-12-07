"""Early sepsis prediction on the PhysioNet/CinC Challenge 2019 ICU data.

Follows the irregular ICU time-series classification setup of Raindrop
(Zhang et al., ICLR 2022), ViTST (Li et al., NeurIPS 2023), and
:class:`~pyhealth.models.JointSeqImage` (Chen et al., AAAI 2025), while making
the cohort filter, clinical unit harmonization, and Layer 2 missingness
representation explicit and configurable.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import polars as pl

from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

if TYPE_CHECKING:
    from ..datasets import BaseDataset, SampleDataset

logger = logging.getLogger(__name__)

DEFAULT_MAX_LENGTH = 60
"""Default sequence length in hours, matching Raindrop's 60-hour P19 cap."""

HOSPITALS: tuple[str, ...] = ("A", "B")
"""Hospital site identifiers in PhysioNet 2019."""

VITAL_VARIABLES: tuple[str, ...] = (
    "HR",
    "O2Sat",
    "Temp",
    "SBP",
    "MAP",
    "DBP",
    "Resp",
    "EtCO2",
)
"""Eight hourly vital-sign variables."""

LAB_VARIABLES: tuple[str, ...] = (
    "BaseExcess",
    "HCO3",
    "FiO2",
    "pH",
    "PaCO2",
    "SaO2",
    "AST",
    "BUN",
    "Alkalinephos",
    "Calcium",
    "Chloride",
    "Creatinine",
    "Bilirubin_direct",
    "Glucose",
    "Lactate",
    "Magnesium",
    "Phosphate",
    "Potassium",
    "Bilirubin_total",
    "TroponinI",
    "Hct",
    "Hgb",
    "PTT",
    "WBC",
    "Fibrinogen",
    "Platelets",
)
"""Twenty-six intermittently measured laboratory variables."""

DYNAMIC_VARIABLES: tuple[str, ...] = VITAL_VARIABLES + LAB_VARIABLES
"""All 34 dynamic ICU variables in canonical PhysioNet 2019 column order."""

MISSING_MODES: tuple[str, ...] = ("raw", "vital_ffill")
"""Supported Layer 2 missingness strategies for :class:`PhysioNet2019Sepsis`."""

_VITAL_SET: frozenset[str] = frozenset(VITAL_VARIABLES)

# Physical plausibility bounds for optional unit/range cleaning. Critical lab
# extremes (e.g., Lactate=15, pH=6.95, WBC=50) are intentionally untouched.
_PLAUSIBLE_BOUNDS: dict[str, tuple[float, float]] = {
    "HR": (0.0, 300.0),
    "O2Sat": (0.0, 100.0),
    "SaO2": (0.0, 100.0),
    "SBP": (0.0, 350.0),
    "MAP": (0.0, 300.0),
    "DBP": (0.0, 250.0),
    "Resp": (0.0, 150.0),
}
_STRICTLY_POSITIVE: frozenset[str] = frozenset(
    {"HR", "SBP", "MAP", "DBP", "Resp"}
)


_CLINICAL_DIRECTIONS: dict[str, tuple[str, str]] = {
    "HR": ("heart rate (bpm)", "+"),
    "O2Sat": ("pulse oximetry saturation (%)", "-"),
    "Temp": ("body temperature", "u"),
    "SBP": ("systolic blood pressure (mmHg)", "-"),
    "MAP": ("mean arterial pressure (mmHg)", "-"),
    "DBP": ("diastolic blood pressure (mmHg)", "-"),
    "Resp": ("respiration rate (breaths/min)", "+"),
    "EtCO2": ("end-tidal carbon dioxide (mmHg)", "u"),
    "Lactate": ("lactic acid (mg/dL)", "+"),
    "pH": ("arterial blood pH", "-"),
    "WBC": ("white blood cell count (10^3/uL)", "u"),
    "Platelets": ("platelet count (10^3/uL)", "-"),
    "Creatinine": ("serum creatinine (mg/dL)", "+"),
    "Bilirubin_total": ("total bilirubin (mg/dL)", "+"),
    "FiO2": ("fraction of inspired oxygen", "+"),
    "BUN": ("blood urea nitrogen (mg/dL)", "+"),
}


def _clean_clinical_expr() -> pl.Expr:
    """Polars expression harmonizing mixed units and dropping impossible vitals.

    Shared by :class:`PhysioNet2019Sepsis` and
    :func:`physionet2019_sepsis_statistics` so task extraction and
    normalization see identical cleaned values:

    - ``Temp`` in ``[50, 108]`` is converted from Fahrenheit to Celsius, and
      values outside ``[25, 45]`` C are dropped.
    - ``FiO2`` in ``(1, 100]`` is converted from percent to fraction, and
      values outside ``[0.20, 1.0]`` after conversion are dropped.
    - Vital-sign readings outside physical plausibility bounds are dropped,
      while critical lab abnormalities (e.g., high ``Lactate``, low ``pH``)
      are preserved untouched.
    """
    p = pl.col("parameter")
    v = pl.col("value")
    temp_c = (
        pl.when((v >= 50.0) & (v <= 108.0))
        .then((v - 32.0) * 5.0 / 9.0)
        .otherwise(v)
    )
    fio2_frac = pl.when((v > 1.0) & (v <= 100.0)).then(v / 100.0).otherwise(v)

    expr = (
        pl.when(p == "Temp")
        .then(
            pl.when((temp_c >= 25.0) & (temp_c <= 45.0))
            .then(temp_c)
            .otherwise(None)
        )
        .when(p == "FiO2")
        .then(
            pl.when((fio2_frac >= 0.20) & (fio2_frac <= 1.0))
            .then(fio2_frac)
            .otherwise(None)
        )
    )
    for name, (lo, hi) in _PLAUSIBLE_BOUNDS.items():
        cond = (v > lo) & (v <= hi) if name in _STRICTLY_POSITIVE else (
            (v >= lo) & (v <= hi)
        )
        expr = expr.when(p == name).then(pl.when(cond).then(v).otherwise(None))
    return expr.otherwise(v)


def _compute_missing_delta(
    x_time: np.ndarray, x_mask: np.ndarray, seq_len: int
) -> np.ndarray:
    """GRU-D time-since-last-observation matrix ``[L, V]`` (hours)."""
    delta = np.zeros_like(x_mask, dtype=np.float32)
    for step in range(1, seq_len):
        gap = max(float(x_time[step] - x_time[step - 1]), 0.0)
        carried = delta[step - 1] * (1.0 - x_mask[step - 1])
        delta[step] = gap + carried
    return delta


def _apply_vital_ffill(
    x: np.ndarray,
    x_time: np.ndarray,
    seq_len: int,
    variables: Sequence[str],
    window_hours: int,
) -> None:
    """In-place short-window forward-fill for continuous vital signs only."""
    for col_idx, name in enumerate(variables):
        if name not in _VITAL_SET:
            continue
        last_val: float | None = None
        last_time: float = 0.0
        for step in range(seq_len):
            val = float(x[step, col_idx])
            t = float(x_time[step])
            if np.isfinite(val):
                last_val = val
                last_time = t
            elif last_val is not None and (t - last_time) <= window_hours:
                x[step, col_idx] = last_val


class PhysioNet2019Sepsis(BaseTask):
    """Early sepsis prediction from hourly PhysioNet 2019 ICU time series.

    Works with :class:`~pyhealth.datasets.PhysioNet2019Dataset`.

    Each ICU stay produces at most one sample:

    - **Pre-onset truncation**: Because PhysioNet 2019 shifts ``SepsisLabel``
      to ``1`` starting 6 hours before clinical onset, septic stays are
      truncated strictly *before* the first ``SepsisLabel == 1`` hour. Stays
      that are already positive at their first recorded hour have no pre-onset
      history and are skipped.
    - **Cohort length filter**: Setting ``max_stay_hours=60`` (default) drops
      stays whose pre-onset window exceeds 60 hours, matching the Raindrop /
      ViTST / JointSeqImage P19 benchmark cohort. Stays with no observed
      dynamic measurements inside the pre-onset window (e.g., stays whose only
      pre-onset hour is all-``NaN``) are also skipped, yielding 38,739 stays
      (1,561 septic, 37,178 non-septic) on the full dataset. Set
      ``max_stay_hours=None`` to retain longer stays (keeping their most recent
      ``max_length`` hours).
    - **Two-layer missingness design**: Layer 1 (:class:`PhysioNet2019Dataset`)
      preserves raw ``NaN`` and all-``NaN`` hourly ticks losslessly. Layer 2
      (this task) supports ``missing_mode="raw"`` (leave ``NaN`` untouched for
      missingness-aware models such as :class:`~pyhealth.models.JointSeqImage`
      or GRU-D) and ``missing_mode="vital_ffill"`` (forward-fill continuous
      ``VITAL_VARIABLES`` within ``vital_ffill_window`` hours while keeping
      intermittent ``LAB_VARIABLES`` un-imputed). Setting
      ``include_missing_features=True`` additionally outputs ``x_mask`` and
      GRU-D ``x_delta`` computed from the true pre-imputation observations.

    Samples contain ``x`` (``[max_length, V]``), ``x_time`` (``[max_length]``),
    binary label ``sepsis``, metadata ``patient_id``, ``hospital``, and
    ``seq_length``, plus ``x_mask`` and ``x_delta`` when
    ``include_missing_features=True``.

    Args:
        mean: Per-variable mean for z-scoring. ``None`` keeps unscaled values.
        std: Per-variable standard deviation; required when ``mean`` is given.
        variables: Dynamic variables along the feature axis. Defaults to all
            34 variables (:data:`~pyhealth.datasets.physionet2019.DYNAMIC_VARIABLES`).
        max_length: Padded sequence length in hours (default ``60``).
        max_stay_hours: Maximum pre-onset hours for cohort inclusion (default
            ``60`` for Raindrop P19 parity). ``None`` keeps all stays and
            takes the last ``max_length`` hours when a stay is longer.
        outlier_sd: Drop z-scored values with ``|z| >= outlier_sd``. Only
            applies when ``mean`` and ``std`` are given.
        missing_mode: Layer 2 missingness strategy, ``"raw"`` or
            ``"vital_ffill"``.
        vital_ffill_window: Maximum elapsed hours to forward-fill continuous
            vital signs when ``missing_mode="vital_ffill"`` (default ``4``).
        include_missing_features: If ``True``, include ``x_mask`` (0/1
            observed indicator) and ``x_delta`` (hours since last observation)
            in ``input_schema`` and each sample.
        clean_clinical_units: If ``True``, harmonize mixed ``Temp`` (F to C)
            and ``FiO2`` (% to fraction) units and drop physically impossible
            vital-sign outliers while keeping critical lab values intact.

    Examples:
        >>> from pyhealth.datasets import PhysioNet2019Dataset
        >>> from pyhealth.tasks import (
        ...     PhysioNet2019Sepsis, physionet2019_sepsis_statistics
        ... )
        >>> dataset = PhysioNet2019Dataset(root="data/physionet2019")  # doctest: +SKIP
        >>> mean, std = physionet2019_sepsis_statistics(dataset)  # doctest: +SKIP
        >>> samples = dataset.set_task(
        ...     PhysioNet2019Sepsis(mean=mean, std=std)
        ... )  # doctest: +SKIP
    """

    task_name: str = "PhysioNet2019Sepsis"
    input_schema: ClassVar[dict[str, str]] = {"x": "tensor", "x_time": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"sepsis": "binary"}

    def __init__(
        self,
        mean: Mapping[str, float] | None = None,
        std: Mapping[str, float] | None = None,
        variables: Sequence[str] = DYNAMIC_VARIABLES,
        max_length: int = DEFAULT_MAX_LENGTH,
        max_stay_hours: int | None = DEFAULT_MAX_LENGTH,
        outlier_sd: float | None = None,
        missing_mode: Literal["raw", "vital_ffill"] = "raw",
        vital_ffill_window: int = 4,
        include_missing_features: bool = False,
        clean_clinical_units: bool = False,
    ) -> None:
        super().__init__()
        if (mean is None) != (std is None):
            raise ValueError("Give both mean and std, or neither.")
        if not variables:
            raise ValueError("variables must be non-empty.")
        if max_length < 1:
            raise ValueError(f"max_length must be >= 1, got {max_length}.")
        if max_stay_hours is not None and max_stay_hours < 1:
            raise ValueError(
                f"max_stay_hours must be >= 1 or None, got {max_stay_hours}."
            )
        if missing_mode not in MISSING_MODES:
            raise ValueError(
                f"missing_mode must be one of {MISSING_MODES}, got {missing_mode!r}."
            )
        if vital_ffill_window < 1:
            raise ValueError(
                f"vital_ffill_window must be >= 1, got {vital_ffill_window}."
            )
        if outlier_sd is not None and outlier_sd <= 0:
            raise ValueError(f"outlier_sd must be > 0, got {outlier_sd}.")

        self.variables = list(variables)
        self._var_index = {v: i for i, v in enumerate(self.variables)}
        self.mean = (
            None if mean is None else {v: float(mean[v]) for v in self.variables}
        )
        self.std = (
            None
            if std is None
            else {v: float(std[v]) or 1.0 for v in self.variables}
        )
        self._mean_arr = (
            None
            if self.mean is None
            else np.array([self.mean[v] for v in self.variables], dtype=np.float64)
        )
        self._std_arr = (
            None
            if self.std is None
            else np.array([self.std[v] for v in self.variables], dtype=np.float64)
        )
        self.max_length = int(max_length)
        self.max_stay_hours = (
            None if max_stay_hours is None else int(max_stay_hours)
        )
        self.outlier_sd = outlier_sd
        self.missing_mode = missing_mode
        self.vital_ffill_window = int(vital_ffill_window)
        self.include_missing_features = bool(include_missing_features)
        self.clean_clinical_units = bool(clean_clinical_units)

        if self.include_missing_features:
            self.input_schema = {
                "x": "tensor",
                "x_time": "tensor",
                "x_mask": "tensor",
                "x_delta": "tensor",
            }
        else:
            self.input_schema = {"x": "tensor", "x_time": "tensor"}

    def task_card(self) -> TaskCard:
        """Clinical metadata card describing cohort, cutoff, and features."""
        exclusions: list[tuple[str, str]] = [
            (
                "Stays with SepsisLabel == 1 at the first recorded hour",
                "no pre-onset clinical history is available for early prediction",
            ),
            (
                "Stays with zero observed dynamic measurements before cutoff",
                "avoids all-NaN feature tensors that only encode sequence length",
            ),
        ]
        if self.max_stay_hours is not None:
            exclusions.append(
                (
                    f"Stays with more than {self.max_stay_hours} pre-onset hours",
                    "matches the Raindrop / ViTST / JointSeqImage P19 cohort cap",
                )
            )
        features: dict[str, FeatureInfo] = {}
        for var in self.variables:
            group = "vital signs" if var in _VITAL_SET else "labs"
            meaning, direction = _CLINICAL_DIRECTIONS.get(
                var, (f"{var} hourly measurement", "")
            )
            features[var] = FeatureInfo(
                meaning=meaning, group=group, direction=direction
            )
        columns: dict[str, list[str]] = {"x": list(self.variables)}
        if self.include_missing_features:
            columns["x_mask"] = list(self.variables)
            columns["x_delta"] = list(self.variables)
        return TaskCard(
            population=(
                (
                    "Adult ICU stays from PhysioNet/CinC Challenge 2019 "
                    "(Hospitals A and B)"
                ),
                "open-access two-site ICU sepsis benchmark",
            ),
            prediction_time=(
                (
                    "Last hour strictly before the first SepsisLabel == 1 "
                    "(or end of stay for non-septic stays)"
                ),
                "prevents post-onset leakage while predicting 6 h ahead",
            ),
            outcome=(
                "Binary sepsis onset (SepsisLabel == 1)",
                "Sepsis-3 definition shifted 6 hours earlier by challenge design",
            ),
            horizon=(
                "6 hours before clinical sepsis onset",
                "matches PhysioNet 2019 early-warning target",
            ),
            exclusions=exclusions,
            features=features,
            columns=columns,
            notes=(
                f"Layer 2 missing_mode={self.missing_mode!r}, "
                f"clean_clinical_units={self.clean_clinical_units}. "
                "When max_stay_hours=60, septic stays are shorter than "
                "non-septic stays (median 20 h vs 38 h); set "
                "max_stay_hours=None to remove truncation-length bias and "
                "use split_by_hospital to evaluate cross-site shift "
                "(e.g., EtCO2 is unobserved in Hospital A)."
            ),
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        info = patient.get_events(event_type="patients")
        if not info:
            return []
        hospital = str(info[0].attr_dict.get("hospital", ""))

        labels_df = patient.get_events(event_type="labels", return_df=True)
        if labels_df.height == 0:
            return []
        labels_df = labels_df.select(
            pl.col("labels/hour").cast(pl.Int64).alias("hour"),
            pl.col("labels/sepsis_label").cast(pl.Int64).alias("sepsis_label"),
        ).sort("hour")

        hours = labels_df["hour"].to_numpy()
        sepsis_labels = labels_df["sepsis_label"].to_numpy()

        positive_positions = np.flatnonzero(sepsis_labels == 1)
        if len(positive_positions) > 0:
            onset_idx = int(positive_positions[0])
            if onset_idx == 0:
                return []
            window_hours = hours[:onset_idx]
            label = 1
        else:
            window_hours = hours
            label = 0

        if (
            self.max_stay_hours is not None
            and len(window_hours) > self.max_stay_hours
        ):
            return []

        if len(window_hours) > self.max_length:
            window_hours = window_hours[-self.max_length :]

        seq_len = len(window_hours)
        if seq_len == 0:
            return []

        events_df = patient.get_events(event_type="events", return_df=True)
        if events_df.height == 0:
            return []

        min_hour = int(window_hours[0])
        max_hour = int(window_hours[-1])
        observed = (
            events_df.select(
                pl.col("events/hour").cast(pl.Int64).alias("hour"),
                pl.col("events/parameter").alias("parameter"),
                pl.col("events/value").cast(pl.Float64).alias("value"),
            )
            .filter(
                pl.col("parameter").is_in(self.variables)
                & (pl.col("hour") >= min_hour)
                & (pl.col("hour") <= max_hour)
            )
            .group_by(["hour", "parameter"])
            .agg(pl.col("value").mean())
        )
        if self.clean_clinical_units:
            observed = observed.with_columns(
                _clean_clinical_expr().alias("value")
            ).filter(
                pl.col("value").is_not_null() & pl.col("value").is_finite()
            )
        if observed.height == 0:
            return []

        obs_hours = observed["hour"].to_numpy()
        obs_cols = np.fromiter(
            (self._var_index[p] for p in observed["parameter"].to_list()),
            dtype=np.int64,
            count=observed.height,
        )
        obs_values = observed["value"].to_numpy().astype(np.float64)

        if self._mean_arr is not None and self._std_arr is not None:
            obs_values = (
                obs_values - self._mean_arr[obs_cols]
            ) / self._std_arr[obs_cols]
            if self.outlier_sd is not None:
                obs_values = np.where(
                    np.abs(obs_values) < self.outlier_sd, obs_values, np.nan
                )

        # Map each observation hour to its row index in sorted window_hours.
        row_pos = np.searchsorted(window_hours, obs_hours)
        valid = (
            (row_pos < seq_len)
            & (window_hours[np.minimum(row_pos, seq_len - 1)] == obs_hours)
            & np.isfinite(obs_values)
        )
        if not np.any(valid):
            return []

        x = np.full(
            (self.max_length, len(self.variables)), np.nan, dtype=np.float32
        )
        x[row_pos[valid], obs_cols[valid]] = obs_values[valid].astype(
            np.float32
        )

        x_time = np.full(self.max_length, np.nan, dtype=np.float32)
        x_time[:seq_len] = window_hours.astype(np.float32)

        sample: dict[str, Any] = {
            "patient_id": patient.patient_id,
            "hospital": hospital,
            "seq_length": int(seq_len),
            "x": x,
            "x_time": x_time,
            "sepsis": label,
        }

        if self.include_missing_features:
            x_mask = np.isfinite(x).astype(np.float32)
            x_delta = _compute_missing_delta(x_time, x_mask, seq_len)
            sample["x_mask"] = x_mask
            sample["x_delta"] = x_delta

        if self.missing_mode == "vital_ffill":
            _apply_vital_ffill(
                x, x_time, seq_len, self.variables, self.vital_ffill_window
            )

        return [sample]


def physionet2019_sepsis_statistics(
    dataset: BaseDataset,
    patient_ids: Sequence[str] | None = None,
    variables: Sequence[str] = DYNAMIC_VARIABLES,
    max_length: int = DEFAULT_MAX_LENGTH,
    max_stay_hours: int | None = DEFAULT_MAX_LENGTH,
    clean_clinical_units: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Per-variable mean and standard deviation over pre-onset observations.

    Only observations strictly before each septic stay's ``first_sepsis_hour``
    within the task's most recent ``max_length`` pre-onset hours are included,
    matching :class:`PhysioNet2019Sepsis` and preventing post-onset temporal
    leakage into normalization statistics. Pass training ``patient_ids`` so
    validation and test stays do not inform scaling.

    If a variable is completely absent in the selected subset (for example,
    ``EtCO2`` is 100% missing in Hospital A), its mean defaults to ``0.0`` and
    standard deviation to ``1.0`` with a warning.

    Args:
        dataset: A :class:`~pyhealth.datasets.PhysioNet2019Dataset`.
        patient_ids: Optional subset of patient IDs (e.g., training stays).
        variables: Dynamic variables to describe.
        max_length: Keep only the most recent ``max_length`` pre-onset hours
            per stay when a stay is longer (matching
            :class:`PhysioNet2019Sepsis`, default ``60``).
        max_stay_hours: Exclude stays with more than this many pre-onset
            hours (matching :class:`PhysioNet2019Sepsis`), or ``None`` for
            no upper limit.
        clean_clinical_units: Apply the same clinical unit harmonization as
            :class:`PhysioNet2019Sepsis`.

    Returns:
        ``(mean, std)`` dictionaries keyed by variable name (population
        standard deviation ``ddof=0``; ``1.0`` when zero or unobserved),
        rounded to 6 decimal places.

    Examples:
        >>> mean, std = physionet2019_sepsis_statistics(dataset)  # doctest: +SKIP
        >>> round(mean["HR"], 1)  # doctest: +SKIP
        84.6
    """
    var_list = list(variables)
    if not var_list:
        raise ValueError("variables must be non-empty.")
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}.")

    df = dataset.global_event_df
    if patient_ids is not None:
        id_list = [str(pid) for pid in patient_ids]
        df = df.filter(pl.col("patient_id").is_in(id_list))

    labels = df.filter(pl.col("event_type") == "labels").select(
        pl.col("patient_id"),
        pl.col("labels/hour").cast(pl.Int64).alias("hour"),
        pl.col("labels/sepsis_label").cast(pl.Int64).alias("sepsis_label"),
    )

    # Determine each eligible stay's pre-onset cutoff and recent window.
    cutoff = (
        labels.group_by("patient_id")
        .agg(
            pl.col("hour")
            .filter(pl.col("sepsis_label") == 1)
            .min()
            .alias("first_sepsis_hour"),
            pl.len().alias("total_hours"),
        )
    )
    pre_labels = labels.join(cutoff, on="patient_id", how="inner").filter(
        pl.col("first_sepsis_hour").is_null()
        | (pl.col("hour") < pl.col("first_sepsis_hour"))
    )
    eligible = pre_labels.group_by("patient_id").agg(
        pl.len().alias("pre_hours"),
        pl.col("hour").sort().tail(int(max_length)).min().alias("min_pre_hour"),
        pl.col("hour").max().alias("max_pre_hour"),
    )
    if max_stay_hours is not None:
        eligible = eligible.filter(pl.col("pre_hours") <= int(max_stay_hours))

    events = (
        df.filter(pl.col("event_type") == "events")
        .select(
            pl.col("patient_id"),
            pl.col("events/hour").cast(pl.Int64).alias("hour"),
            pl.col("events/parameter").alias("parameter"),
            pl.col("events/value").cast(pl.Float64).alias("value"),
        )
        .filter(pl.col("parameter").is_in(var_list))
        .join(
            eligible.select(["patient_id", "min_pre_hour", "max_pre_hour"]),
            on="patient_id",
        )
        .filter(
            (pl.col("hour") >= pl.col("min_pre_hour"))
            & (pl.col("hour") <= pl.col("max_pre_hour"))
        )
        .group_by(["patient_id", "hour", "parameter"])
        .agg(pl.col("value").mean())
    )
    if clean_clinical_units:
        events = events.with_columns(_clean_clinical_expr().alias("value")).filter(
            pl.col("value").is_not_null() & pl.col("value").is_finite()
        )

    stats_df = (
        events.group_by("parameter")
        .agg(
            pl.col("value").mean().alias("mean"),
            pl.col("value").std(ddof=0).alias("std"),
        )
        .collect()
    )
    stats = {row["parameter"]: row for row in stats_df.iter_rows(named=True)}

    missing = [v for v in var_list if v not in stats or stats[v]["mean"] is None]
    if len(missing) == len(var_list):
        raise ValueError("No eligible pre-onset observations found.")
    if missing:
        logger.warning(
            "Variables unobserved in selected stays (using mean=0, std=1): %s",
            missing,
        )

    mean: dict[str, float] = {}
    std: dict[str, float] = {}
    for v in var_list:
        row = stats.get(v)
        if row is None or row["mean"] is None or not np.isfinite(row["mean"]):
            mean[v] = 0.0
            std[v] = 1.0
        else:
            mean[v] = round(float(row["mean"]), 6)
            raw_std = row["std"]
            if raw_std is None or not np.isfinite(raw_std):
                std[v] = 1.0
            else:
                std[v] = round(float(raw_std), 6) or 1.0
    return mean, std


def split_by_hospital(
    dataset: SampleDataset,
    train_hospital: str = "A",
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
    """Cross-hospital split for PhysioNet 2019 (train/val on one, test on other).

    Hospital A and Hospital B in PhysioNet 2019 differ markedly in sepsis
    prevalence and variable availability (e.g., ``EtCO2`` is unobserved in
    Hospital A while ``HCO3``/``BaseExcess`` are mostly absent in Hospital B).
    This splitter evaluates cross-site generalization by holding out the
    entire unseen hospital as the test set.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` whose samples
            carry ``"hospital"`` (``"A"`` or ``"B"``) and ``"patient_id"``.
        train_hospital: Hospital used for training and validation (``"A"`` or
            ``"B"``). The other hospital becomes the test set.
        val_ratio: Fraction of ``train_hospital`` patients held out for
            validation, in ``[0, 1)``.
        seed: Random seed for deterministic patient-level train/val splitting.

    Returns:
        ``(train, val, test)`` :class:`~pyhealth.datasets.SampleDataset` views
        with zero patient overlap.

    Raises:
        ValueError: If ``train_hospital`` or ``val_ratio`` is invalid, or if
            either the training or held-out hospital has no samples.

    Examples:
        >>> train, val, test = split_by_hospital(
        ...     samples, train_hospital="A", val_ratio=0.1, seed=42
        ... )  # doctest: +SKIP
    """
    train_hosp = train_hospital.upper()
    if train_hosp not in HOSPITALS:
        raise ValueError(
            f"train_hospital must be one of {HOSPITALS}, "
            f"got {train_hospital!r}."
        )
    if not (0.0 <= val_ratio < 1.0):
        raise ValueError(f"val_ratio must be in [0, 1), got {val_ratio}.")
    test_hosp = "B" if train_hosp == "A" else "A"

    hosp_patients: dict[str, dict[str, list[int]]] = {
        train_hosp: {},
        test_hosp: {},
    }
    for idx in range(len(dataset)):
        sample = dataset[idx]
        hosp = str(sample.get("hospital", "")).upper()
        pid = str(sample["patient_id"])
        if hosp in hosp_patients:
            hosp_patients[hosp].setdefault(pid, []).append(idx)

    train_pool = sorted(hosp_patients[train_hosp])
    test_pool = sorted(hosp_patients[test_hosp])
    if not train_pool:
        raise ValueError(f"No samples found for train_hospital={train_hosp!r}.")
    if not test_pool:
        raise ValueError(f"No samples found for test hospital={test_hosp!r}.")

    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_pool))
    n_val = round(len(train_pool) * val_ratio)
    if val_ratio > 0 and n_val == 0 and len(train_pool) > 1:
        n_val = 1
    if n_val >= len(train_pool):
        n_val = len(train_pool) - 1

    val_pids = [train_pool[i] for i in perm[:n_val]]
    train_pids = [train_pool[i] for i in perm[n_val:]]

    train_idx = sorted(
        i for pid in train_pids for i in hosp_patients[train_hosp][pid]
    )
    val_idx = sorted(
        i for pid in val_pids for i in hosp_patients[train_hosp][pid]
    )
    test_idx = sorted(
        i for pid in test_pool for i in hosp_patients[test_hosp][pid]
    )
    return (
        dataset.subset(train_idx),
        dataset.subset(val_idx),
        dataset.subset(test_idx),
    )


def summarize_physionet2019_cohort(
    dataset: SampleDataset,
) -> dict[str, Any]:
    """Summarize class balance, hospital shift, and sequence lengths.

    Useful for inspecting the built cohort before training—especially the
    difference in pre-onset sequence length between septic and non-septic
    stays (a known source of length-shortcut leakage under pre-onset
    truncation) and the prevalence gap across Hospital A and Hospital B.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` produced by
            :class:`PhysioNet2019Sepsis`.

    Returns:
        Dictionary with ``total``, ``positives``, ``negatives``,
        ``prevalence``, ``by_hospital``, and ``length_stats``.

    Examples:
        >>> summary = summarize_physionet2019_cohort(samples)  # doctest: +SKIP
        >>> summary["total"]  # doctest: +SKIP
        38739
    """
    n_total = len(dataset)
    pos_lengths: list[int] = []
    neg_lengths: list[int] = []
    by_hosp: dict[str, dict[str, int]] = {}

    for idx in range(n_total):
        sample = dataset[idx]
        y = int(sample["sepsis"].item()) if hasattr(
            sample["sepsis"], "item"
        ) else int(sample["sepsis"])
        seq_len = int(sample["seq_length"])
        hosp = str(sample.get("hospital", "unknown"))

        entry = by_hosp.setdefault(hosp, {"total": 0, "positives": 0})
        entry["total"] += 1
        if y == 1:
            entry["positives"] += 1
            pos_lengths.append(seq_len)
        else:
            neg_lengths.append(seq_len)

    by_hospital_out = {
        hosp: {
            "total": counts["total"],
            "positives": counts["positives"],
            "prevalence": (
                counts["positives"] / counts["total"]
                if counts["total"]
                else 0.0
            ),
        }
        for hosp, counts in sorted(by_hosp.items())
    }

    def _len_summary(vals: list[int]) -> dict[str, float]:
        if not vals:
            return {"mean": 0.0, "median": 0.0, "min": 0.0, "max": 0.0}
        arr = np.asarray(vals, dtype=np.float64)
        return {
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "min": float(arr.min()),
            "max": float(arr.max()),
        }

    n_pos = len(pos_lengths)
    return {
        "total": n_total,
        "positives": n_pos,
        "negatives": len(neg_lengths),
        "prevalence": n_pos / n_total if n_total else 0.0,
        "by_hospital": by_hospital_out,
        "length_stats": {
            "septic": _len_summary(pos_lengths),
            "non_septic": _len_summary(neg_lengths),
        },
    }
