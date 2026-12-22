"""
Contributors: Manling Tan, Yining Jin, Xiao Luo
NetIDs: manling4, yining34, xiaoluo6

Paper Title:
Temporal Pointwise Convolutional Networks for
Length of Stay Prediction in the Intensive Care Unit

Paper Authors:
Emma Rocheteau, Pietro Liò, and Stephanie Hyland (2021)

Paper URL:
https://arxiv.org/abs/2007.09483

Hourly remaining ICU length-of-stay task with missingness experiments.
"""

import hashlib
import math
from collections.abc import Collection, Sequence
from copy import deepcopy
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .yaib_eicu import _DYNAMIC_FEATURES, _STATIC_FEATURES, YAIBLengthOfStayEICU, _lab

_NON_LAB_ONLY_FEATURES = {
    name: (lower, upper, [item for item in items if item.table != "lab"])
    for name, (lower, upper, items) in _DYNAMIC_FEATURES.items()
    if any(item.table != "lab" for item in items)
}

_PHYSICAL_EXAM_GCS_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("gcs_eyes", "Eyes Score", 1.0, 4.0),
    ("gcs_motor", "Motor Score", 1.0, 6.0),
    ("gcs_verbal", "Verbal Score", 1.0, 5.0),
)
_PHYSICAL_EXAM_STATIC_FEATURES: tuple[str, ...] = tuple(
    name for name, _, _, _ in _PHYSICAL_EXAM_GCS_SPECS
)
_PHYSICAL_EXAM_LOOKBACK_MINUTES: float = 24.0 * 60.0


def _parse_exam_float(value: Any) -> float | None:
    """Parses a finite float from a physicalExam cell, or returns None."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value or value.lower() == "none":
            return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def select_tpc_eicu_labs(
    dataset: Any,
    train_patient_ids: Collection[str] | None = None,
    min_prevalence: float = 0.25,
    min_avg_obs: float = 3.0,
    max_labs: int = 45,
    min_stay_hours: float = 5.0,
    max_stay_hours: int = 336,
    min_age: float = 18.0,
) -> list[str]:
    """Selects eICU lab names by training-cohort prevalence and frequency.

    Implements the inclusion rule from Rocheteau et al. (Section 4.1) over an
    :class:`~pyhealth.datasets.eICUDataset`: keeps lab tests observed at least
    once in at least ``min_prevalence`` of eligible training stays and with
    strictly more than ``min_avg_obs`` observations per stay on average, ranked
    by descending prevalence and observation frequency up to ``max_labs``.

    Args:
        dataset: Loaded dataset object exposing ``global_event_df`` with
            ``patient`` and ``lab`` event columns.
        train_patient_ids: Optional collection of training ``patient_id``
            values. Pass the training split patient IDs to avoid leaking
            validation/test distributions.
        min_prevalence: Minimum fraction of eligible stays with at least one
            valid measurement in ``[0, stay_end)``. Default: ``0.25``.
        min_avg_obs: Strict lower bound on mean observations per eligible stay.
            Default: ``3.0``.
        max_labs: Maximum number of lab names to return. Default: ``45``.
        min_stay_hours: Minimum ICU stay duration in hours. Default: ``5.0``.
        max_stay_hours: Maximum stay horizon in hours for counting lab
            observations. Default: ``336``.
        min_age: Minimum patient age in years. Default: ``18.0``.

    Returns:
        Ordered list of selected ``labname`` strings.

    Raises:
        ValueError: If thresholds are invalid, ``dataset.global_event_df`` is
            missing, or required ``patient``/``lab`` columns are absent.

    Examples:
        >>> import polars as pl
        >>> from types import SimpleNamespace
        >>> rows = []
        >>> for i in range(2):
        ...     rows.append({
        ...         "patient_id": f"p{i}", "event_type": "patient",
        ...         "patient/patientunitstayid": str(i + 1),
        ...         "patient/unitdischargeoffset": "600",
        ...         "patient/age": "60",
        ...         "lab/patientunitstayid": None, "lab/labresultoffset": None,
        ...         "lab/labname": None, "lab/labresult": None,
        ...     })
        ...     for j in range(4):
        ...         rows.append({
        ...             "patient_id": f"p{i}", "event_type": "lab",
        ...             "patient/patientunitstayid": None,
        ...             "patient/unitdischargeoffset": None,
        ...             "patient/age": None,
        ...             "lab/patientunitstayid": str(i + 1),
        ...             "lab/labresultoffset": str(j * 60),
        ...             "lab/labname": "creatinine", "lab/labresult": "1.1",
        ...         })
        >>> ds = SimpleNamespace(global_event_df=pl.DataFrame(rows).lazy())
        >>> select_tpc_eicu_labs(ds)
        ['creatinine']
    """
    if not (math.isfinite(min_prevalence) and 0.0 <= min_prevalence <= 1.0):
        raise ValueError("min_prevalence must be between 0 and 1.")
    if not (math.isfinite(min_avg_obs) and min_avg_obs >= 0.0):
        raise ValueError("min_avg_obs must be non-negative.")
    if max_labs < 1:
        raise ValueError("max_labs must be at least 1.")
    if not (math.isfinite(min_stay_hours) and min_stay_hours >= 0.0):
        raise ValueError("min_stay_hours must be non-negative.")
    if max_stay_hours < min_stay_hours:
        raise ValueError("max_stay_hours must be at least min_stay_hours.")

    global_df = getattr(dataset, "global_event_df", None)
    if global_df is None:
        raise ValueError(
            "dataset must expose a non-None `global_event_df` attribute."
        )
    lf = global_df.lazy() if isinstance(global_df, pl.DataFrame) else global_df
    required = {
        "patient_id",
        "event_type",
        "patient/patientunitstayid",
        "patient/unitdischargeoffset",
        "patient/age",
        "lab/patientunitstayid",
        "lab/labresultoffset",
        "lab/labname",
        "lab/labresult",
    }
    schema_cols = set(lf.collect_schema().names())
    missing_cols = sorted(required - schema_cols)
    if missing_cols:
        raise ValueError(
            f"dataset.global_event_df is missing required columns: {missing_cols}"
        )

    min_stay_offset = float(min_stay_hours * 60.0)

    patient_lf = lf.filter(pl.col("event_type") == "patient")
    if train_patient_ids is not None:
        train_ids = [str(pid) for pid in train_patient_ids]
        if not train_ids:
            return []
        patient_lf = patient_lf.filter(
            pl.col("patient_id").cast(pl.String).is_in(train_ids)
        )

    age_str = pl.col("patient/age").cast(pl.String).str.strip_chars()
    age_num = (
        pl.when(age_str == "> 89")
        .then(pl.lit(90.0))
        .otherwise(age_str.cast(pl.Float64, strict=False))
    )
    stays_df = (
        patient_lf.select(
            pl.col("patient/patientunitstayid")
            .cast(pl.Int64, strict=False)
            .alias("stay_id"),
            pl.col("patient/unitdischargeoffset")
            .cast(pl.Float64, strict=False)
            .alias("offset"),
            age_num.alias("age"),
        )
        .filter(
            pl.col("stay_id").is_not_null()
            & pl.col("offset").is_not_null()
            & pl.col("offset").is_finite()
            & (pl.col("offset") >= min_stay_offset)
            & pl.col("age").is_not_null()
            & pl.col("age").is_finite()
            & (pl.col("age") >= min_age)
            & (pl.col("age") <= 100.0)
        )
        .with_columns(
            (
                pl.min_horizontal(
                    (pl.col("offset") / 60.0).floor(),
                    pl.lit(float(max_stay_hours)),
                )
                * 60.0
            ).alias("stay_end")
        )
        .select("stay_id", "stay_end")
        .unique(subset=["stay_id"], keep="first")
        .collect()
    )

    total_stays = stays_df.height
    if total_stays == 0:
        return []

    lab_name_expr = pl.col("lab/labname").cast(pl.String)
    lab_lf = (
        lf.filter(pl.col("event_type") == "lab")
        .select(
            pl.col("lab/patientunitstayid")
            .cast(pl.Int64, strict=False)
            .alias("stay_id"),
            pl.col("lab/labresultoffset")
            .cast(pl.Float64, strict=False)
            .alias("offset"),
            lab_name_expr.alias("lab_name"),
            pl.col("lab/labresult")
            .cast(pl.Float64, strict=False)
            .alias("value"),
        )
        .filter(
            pl.col("stay_id").is_not_null()
            & pl.col("offset").is_not_null()
            & pl.col("offset").is_finite()
            & (pl.col("offset") >= 0.0)
            & pl.col("lab_name").is_not_null()
            & (pl.col("lab_name").str.strip_chars() != "")
            & (pl.col("lab_name").str.strip_chars().str.to_lowercase() != "none")
            & pl.col("value").is_not_null()
            & pl.col("value").is_finite()
        )
    )

    lab_agg = (
        lab_lf.join(stays_df.lazy(), on="stay_id", how="inner")
        .filter(pl.col("offset") < pl.col("stay_end"))
        .group_by("lab_name")
        .agg(
            pl.len().alias("obs_count"),
            pl.col("stay_id").n_unique().alias("stay_count"),
        )
        .collect()
    )

    qualifying: list[tuple[float, float, str]] = []
    for row in lab_agg.iter_rows(named=True):
        prevalence = row["stay_count"] / float(total_stays)
        avg_obs = row["obs_count"] / float(total_stays)
        if prevalence >= min_prevalence and avg_obs > min_avg_obs:
            qualifying.append((prevalence, avg_obs, row["lab_name"]))

    qualifying.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [lab_name for _, _, lab_name in qualifying[:max_labs]]


class TPCLengthOfStayEICU(YAIBLengthOfStayEICU):
    """Generate hourly remaining-LOS labels for eICU stays.

    This is a standalone task, not a TPC model implementation.

    Static features are inherited from YAIB. Labels are in hours,
    starting at hour 5 and continuing through min(floor(LOS), 336).
    Remaining LOS labels are clamped to a minimum of 0.5 hours.

    Dynamic timestamps represent completed hourly bins:
    bin [h-1, h) is available at hour h.

    Dynamic measurements remain raw with NaNs at task creation.
    Inherited sequence_v2 processors handle normalization and
    forward-fill downstream.

    Missingness is applied to observed values before processing using one
    deterministic mask per stay (derived from ``seed`` and ``stay_id``),
    so every training epoch sees the same masked matrix for a given stay.
    Decay is computed from the post-masking, pre-forward-fill
    observation matrix.

    Args:
        missing_rate: Fraction of observed feature cells to mask,
            between 0 and 1.
        seed: Seed combined with stay ID for reproducible masking.
        include_decay: Whether to add per-feature decay sequences.
        normalize_labels: Whether to apply min-max normalization to LOS
            labels during processing. Defaults to True. Set to False
            to preserve raw LOS labels in hours.
        selected_labs: Optional sequence of eICU ``labname`` values (for
            example from :func:`select_tpc_eicu_labs`) replacing YAIB's
            default lab features (including lab items in mixed features) while
            keeping non-lab bedside vitals and urine output. Defaults to None
            (use the 48 YAIB dynamic features).
        include_physical_exam_statics: Whether to append admission-window GCS
            static features (``gcs_eyes``, ``gcs_motor``, ``gcs_verbal``) read
            from ``eICUDataset``'s ``physicalexam`` table within
            ``[-1440, 300)`` minutes of ICU admission (strictly before hour 5,
            avoiding the 24-hour APACHE future leakage noted by Rocheteau
            et al.). When True, ``eICUDataset`` must load ``"physicalexam"``
            in ``tables``. Defaults to False.

    Examples:
        >>> from pyhealth.datasets import eICUDataset
        >>> from pyhealth.tasks import TPCLengthOfStayEICU
        >>> task = TPCLengthOfStayEICU(missing_rate=0.1, include_decay=True)
        >>> task.task_name
        'TPCLengthOfStayEICU'
        >>> dataset = eICUDataset(  # doctest: +SKIP
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=[
        ...         "lab",
        ...         "vitalperiodic",
        ...         "vitalaperiodic",
        ...         "intakeoutput",
        ...         "respiratorycharting",
        ...         "nursecharting",
        ...     ],
        ... )
        >>> from pyhealth.datasets import PatientSplit
        >>> # The processors learn statistics, so fit them on training patients.
        >>> train, val, test = dataset.set_task(  # doctest: +SKIP
        ...     task, split=PatientSplit((0.7, 0.15, 0.15), seed=42)
        ... )
    """

    task_name: str = "TPCLengthOfStayEICU"
    field_metadata: ClassVar[dict[str, Any]] = {}
    input_fields: ClassVar[tuple[str, ...]] = ()
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "series",
                        "values": [len(_DYNAMIC_FEATURES)],
                        "impute": [
                            {"method": "forward_fill"},
                            {"method": "mean", "by_dims": ()},  # per feature
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
        "static": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "single",
                        "values": [len(_STATIC_FEATURES)],
                        "impute": [
                            {"method": "mean", "by_dims": ()},  # per feature
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
    }

    MAX_HOURS: ClassVar[int] = 14 * 24
    START_HOUR: ClassVar[int] = 5

    def __init__(
        self,
        missing_rate: float = 0.0,
        seed: int = 42,
        include_decay: bool = False,
        normalize_labels: bool = True,
        selected_labs: Sequence[str] | None = None,
        include_physical_exam_statics: bool = False,
    ) -> None:
        """Configure masking, decay, labs, statics, and label options."""

        if not 0.0 <= missing_rate <= 1.0:
            raise ValueError("missing_rate must be between 0 and 1.")

        self.missing_rate = missing_rate
        self.seed = seed
        self.include_decay = include_decay
        self.include_physical_exam_statics = include_physical_exam_statics
        self.input_schema = deepcopy(type(self).input_schema)
        self.output_schema = deepcopy(type(self).output_schema)

        if selected_labs is not None:
            deduped: list[str] = []
            seen: set[str] = set()
            for lab_name in selected_labs:
                if not isinstance(lab_name, str) or not lab_name.strip():
                    raise ValueError(
                        "selected_labs entries must be non-empty strings."
                    )
                if lab_name not in seen:
                    seen.add(lab_name)
                    deduped.append(lab_name)
            if not deduped:
                raise ValueError(
                    "selected_labs must contain at least one lab name."
                )
            self.selected_labs: tuple[str, ...] | None = tuple(deduped)
            self.DYNAMIC_FEATURES = list(self._active_dynamic_features())
            self.input_schema["dynamic"][1]["levels"][0]["values"] = [
                len(self.DYNAMIC_FEATURES)
            ]
        else:
            self.selected_labs = None

        if include_physical_exam_statics:
            self._EXTRA_TABLES = ("physicalexam",)
            self.STATIC_FEATURES = list(type(self).STATIC_FEATURES) + list(
                _PHYSICAL_EXAM_STATIC_FEATURES
            )
            self.input_schema["static"][1]["levels"][0]["values"] = [
                len(self.STATIC_FEATURES)
            ]

        if not normalize_labels:
            self.output_schema["los"][1]["normalization"] = None

        if include_decay:
            self.input_schema["decay"] = (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "series",
                            "values": [len(self.DYNAMIC_FEATURES)],
                        }
                    ]
                },
            )
            self.output_schema["los"][1]["timeline"].append("decay")

    def _active_dynamic_features(self) -> dict[str, Any]:
        """Builds the active dynamic feature spec dict from selected_labs."""
        if self.selected_labs is None:
            return _DYNAMIC_FEATURES
        specs = dict(_NON_LAB_ONLY_FEATURES)
        for lab_name in self.selected_labs:
            specs[f"lab:{lab_name}"] = (None, None, [_lab(lab_name)])
        return specs

    def _features_read(self) -> list[dict[str, Any]]:
        """Returns the active dynamic feature specs for pre_filter."""
        return [self._active_dynamic_features()]

    def _extra_rows(self) -> dict[str, pl.Expr]:
        """Filters physicalexam to admission-window GCS paths when enabled."""
        if not self.include_physical_exam_statics:
            return {}
        return {
            "physicalexam": pl.any_horizontal(
                [
                    pl.col("physicalexam/physicalexampath")
                    .str.contains(substr, literal=True)
                    .fill_null(False)
                    for _, substr, _, _ in _PHYSICAL_EXAM_GCS_SPECS
                ]
            )
        }

    def _static(
        self, patient: Any, stays: pl.DataFrame
    ) -> dict[int, list[float]]:
        """Extracts YAIB statics and optional admission physicalExam GCS."""
        static = super()._static(patient, stays)
        if not self.include_physical_exam_statics:
            return static

        max_offset = float(self.START_HOUR * 60)
        best_gcs: dict[int, list[tuple[float, float, float] | None]] = {
            stay_id: [None] * len(_PHYSICAL_EXAM_GCS_SPECS)
            for stay_id in static
        }
        events = patient.get_events(event_type="physicalexam", return_df=True)
        if events.height > 0:
            for sid_raw, off_raw, path_raw, text_raw, val_raw in events.select(
                pl.col("physicalexam/patientunitstayid").cast(
                    pl.Int64, strict=False
                ),
                pl.col("physicalexam/physicalexamoffset").cast(
                    pl.Float64, strict=False
                ),
                pl.col("physicalexam/physicalexampath").cast(pl.String),
                pl.col("physicalexam/physicalexamtext").cast(pl.String),
                pl.col("physicalexam/physicalexamvalue").cast(pl.String),
            ).iter_rows():
                if sid_raw not in best_gcs or off_raw is None:
                    continue
                if not math.isfinite(off_raw) or not (
                    -_PHYSICAL_EXAM_LOOKBACK_MINUTES <= off_raw < max_offset
                ):
                    continue
                path = path_raw or ""
                num_val = _parse_exam_float(text_raw)
                if num_val is None:
                    num_val = _parse_exam_float(val_raw)
                if num_val is None:
                    continue
                abs_off = abs(off_raw)
                for idx, (_, substr, low, high) in enumerate(
                    _PHYSICAL_EXAM_GCS_SPECS
                ):
                    if substr in path and low <= num_val <= high:
                        prev = best_gcs[sid_raw][idx]
                        if prev is None or (abs_off, off_raw) < (
                            prev[0],
                            prev[1],
                        ):
                            best_gcs[sid_raw][idx] = (
                                abs_off,
                                off_raw,
                                num_val,
                            )
                        break

        for stay_id, base_vals in static.items():
            gcs_vals = [
                entry[2] if entry is not None else np.nan
                for entry in best_gcs[stay_id]
            ]
            static[stay_id] = base_vals + gcs_vals
        return static

    def _base_cohort(
        self,
        patient: Any,
        stays: pl.DataFrame,
    ) -> tuple[pl.DataFrame, pl.DataFrame, dict[int, list[float]]]:
        """Select eligible adult ICU stays.

        Args:
            patient: PyHealth patient with eICU events.
            stays: Parsed ICU stay records.

        Returns:
            Eligible stays, hourly measurements, and static features.
        """

        static = self._static(patient, stays)

        keep = [
            stay_id
            for stay_id, hours in stays.select("stay_id", "los_hours").iter_rows()
            if np.isfinite(hours)
            and hours >= self.START_HOUR
            and np.isfinite(static[stay_id][0])
            and static[stay_id][0] >= 18
        ]

        stays = stays.filter(pl.col("stay_id").is_in(keep))

        # Extract hourly dynamic features for eligible adult stays.
        hourly = self._hourly(
            self._measurements(
                patient,
                stays,
                self._active_dynamic_features(),
            )
        )

        return stays, hourly, {key: static[key] for key in keep}

    @staticmethod
    def _decay(values: np.ndarray) -> np.ndarray:
        """Compute exponentially decaying observation indicators.

        An observed value resets its decay indicator to 1.
        Each subsequent missing hour multiplies the previous
        indicator by 0.75.

        Features with no previous observations remain at 0.

        Decay is computed before forward-fill so that artificially
        imputed values do not count as new observations.

        Args:
            values: Two-dimensional hourly feature matrix
                containing NaNs for missing observations.

        Returns:
            Float array of the same shape with decay indicators.
        """

        if values.ndim != 2:
            raise ValueError("values must be a 2D (hours, features) array")

        n_hours, n_features = values.shape

        decay = np.zeros(
            (n_hours, n_features),
            dtype=float,
        )

        for hour in range(n_hours):
            observed = ~np.isnan(values[hour])

            if hour > 0:
                decay[hour] = 0.75 * decay[hour - 1]

            decay[hour, observed] = 1.0

        return decay

    def _apply_missingness(
        self,
        values: np.ndarray,
        stay_id: Any,
    ) -> np.ndarray:
        """Randomly mask observed cells reproducibly for each stay.

        Args:
            values: Hourly dynamic feature matrix.
            stay_id: ICU stay identifier for deterministic masking.

        Returns:
            Copy of values with selected cells replaced by NaN.
        """

        values = values.copy()

        if self.missing_rate == 0.0:
            return values

        observed = np.argwhere(~np.isnan(values))

        n_hide = round(len(observed) * self.missing_rate)

        if n_hide == 0:
            return values

        key = f"{self.seed}:{stay_id}".encode()

        stay_seed = int.from_bytes(
            hashlib.sha256(key).digest()[:8],
            "little",
        )

        rng = np.random.default_rng(stay_seed)

        selected = rng.choice(
            len(observed),
            size=n_hide,
            replace=False,
        )

        rows, cols = observed[selected].T

        values[rows, cols] = np.nan

        return values

    def __call__(
        self,
        patient: Any,
    ) -> list[dict[str, Any]]:
        """Create hourly remaining-LOS samples for eligible stays.

        Args:
            patient: PyHealth patient with eICU records.

        Returns:
            Per-stay samples containing patient_id, stay_id,
            dynamic, static, los, and optionally decay.
        """

        all_stays = self._stays(patient)

        if all_stays.height == 0:
            return []

        stays, hourly, static = self._base_cohort(
            patient,
            all_stays,
        )

        samples = []

        for stay_id, los_hours, end in stays.select(
            "stay_id",
            "los_hours",
            "end",
        ).iter_rows():
            if end < self.START_HOUR:
                continue

            last_hour = min(
                end,
                self.MAX_HOURS,
            )

            # Each hourly bin becomes available only after
            # the bin is complete, preventing future leakage.
            dynamic = self._dynamic(
                hourly,
                stay_id,
                last_hour - 1,
            )

            dynamic["time"] = [float(h) for h in range(1, last_hour + 1)]

            dynamic["values"] = self._apply_missingness(
                dynamic["values"],
                stay_id,
            )

            prediction_hours = [
                float(hour)
                for hour in range(
                    self.START_HOUR,
                    last_hour + 1,
                )
            ]

            # Clamp remaining LOS to 0.5 hours for MSLE compatibility.
            remaining = [
                max(
                    0.5,
                    float(los_hours) - hour,
                )
                for hour in prediction_hours
            ]

            sample = {
                "patient_id": patient.patient_id,
                "stay_id": stay_id,
                "dynamic": dynamic,
                "static": self._static_record(static[stay_id]),
                "los": self._labels(
                    prediction_hours,
                    remaining,
                ),
            }

            if self.include_decay:
                sample["decay"] = {
                    "time": list(dynamic["time"]),
                    "values": self._decay(dynamic["values"]),
                }

            samples.append(sample)

        return samples
