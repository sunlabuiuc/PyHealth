"""Daily stress prediction and contrastive pretraining on PMData Fitbit days.

Defines two :class:`~pyhealth.tasks.BaseTask` subclasses that turn one
PMData patient's events into samples for supervised stress classification
(:class:`StressPredictionPMData`) or unlabeled contrastive pretraining
(:class:`PMDataPretraining`).
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from .base_task import BaseTask

HOURLY_FEATURES = ("heart_rate", "steps", "calories", "distance")
DAILY_FEATURES = (
    "fatigue",
    "mood",
    "readiness",
    "sleep_duration_h",
    "sleep_quality",
    "soreness",
)
STATIC_FEATURES = ("age", "height", "gender")

# Encoded into the static tensor; unknown / missing stays NaN.
_GENDER_TO_FLOAT = {"male": 0.0, "female": 1.0}


def _as_float(value: Any) -> float:
    """Convert an event attribute to float, or NaN if missing.

    Args:
        value: Raw attribute value from a patient event.

    Returns:
        Finite float, or ``nan`` when missing or non-numeric.
    """
    if value is None:
        return float("nan")
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _static_value(name: str, value: Any) -> float:
    """Convert a static attribute for the ``static`` tensor.

    Args:
        name: Static feature name (``age``, ``height``, or ``gender``).
        value: Raw attribute value from ``pmdata_static``.

    Returns:
        Encoded float. Gender is ``0`` male / ``1`` female; unknown or
        missing values are ``nan``.
    """
    if name == "gender":
        if value is None:
            return float("nan")
        return _GENDER_TO_FLOAT.get(
            str(value).strip().lower(), float("nan")
        )
    return _as_float(value)


class StressPredictionPMData(BaseTask):
    """Predict daily stress from that day's Fitbit series and wellness fields.

    Works with :class:`~pyhealth.datasets.PMDataDataset`.

    For each ``pmdata_daily`` wellness report this task:

    1. collects ``pmdata_hourly`` events on the same calendar day
    2. builds one float vector per hourly channel (heart rate, steps,
       calories, distance), sorted by time
    3. packs the other daily wellness fields (fatigue, mood, readiness,
       sleep duration/quality, soreness) into a ``wellness`` vector;
       ``stress`` is not included there
    4. packs patient ``static`` features (age, height, gender) from
       ``pmdata_static``; gender is ``0`` male / ``1`` female
    5. binarizes ``stress`` with ``stress >= stress_threshold`` as the
       positive class (PMSys stress is typically 1-5)
    6. builds a ``texts`` prompt from static, wellness, and time-series
       summary statistics

    Days with no hourly Fitbit rows, or with a missing stress value, are
    skipped. Hours present for the day keep NaN in channels that were not
    recorded that hour.

    Attributes:
        task_name: Task identifier string.
        input_schema: Maps feature keys to processor types:

            - ``heart_rate``, ``steps``, ``calories``, ``distance``:
              hourly float tensors
            - ``wellness``: length-6 daily wellness tensor
            - ``static``: length-3 patient static tensor
            - ``texts``: contrastive prompt string
        output_schema: ``{"stress": "binary"}`` daily stress label.

    Args:
        stress_threshold: Stress at or above this value is labeled 1.
            Default is 4.

    Examples:
        >>> from pyhealth.datasets import PMDataDataset
        >>> from pyhealth.tasks import StressPredictionPMData
        >>> dataset = PMDataDataset(
        ...     root="/path/to/pmdata"
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(
        ...     StressPredictionPMData()
        ... )  # doctest: +SKIP
        >>> samples[0]["heart_rate"].shape  # doctest: +SKIP
        >>> samples[0]["wellness"].shape  # doctest: +SKIP
        >>> samples[0]["static"].shape  # doctest: +SKIP
        >>> samples[0]["stress"]  # doctest: +SKIP
    """

    task_name: str = "StressPredictionPMData"
    input_schema: ClassVar[dict[str, str]] = {
        "heart_rate": "tensor",
        "steps": "tensor",
        "calories": "tensor",
        "distance": "tensor",
        "wellness": "tensor",
        "static": "tensor",
        "texts": "text",
    }
    output_schema: ClassVar[dict[str, str]] = {"stress": "binary"}

    def __init__(self, stress_threshold: float = 4.0) -> None:
        """Initialize the stress prediction task.

        Args:
            stress_threshold: Minimum stress score labeled positive.
        """
        super().__init__()
        self.stress_threshold = float(stress_threshold)

    def get_time_series_stats(
        self,
        sample: dict[str, Any],
        time_series_columns: Sequence[str],
    ) -> str:
        """Summarize hourly channels for the text prompt.

        Args:
            sample: Partial sample with hourly feature arrays.
            time_series_columns: Hourly feature keys to summarize.

        Returns:
            Multi-line string of per-channel summary statistics. Empty
            channels (all non-finite) are omitted.
        """
        from scipy import stats

        time_series_descriptions = ""
        for column in time_series_columns:
            values = np.asarray(sample[column], dtype=np.float64)
            values = values[np.isfinite(values)]
            if values.size == 0:
                continue
            time_series_descriptions += f"{column}"
            time_series_descriptions += f"mean is {np.mean(values)},"
            time_series_descriptions += f"std is {np.std(values)},"
            time_series_descriptions += f"min is {np.min(values)},"
            time_series_descriptions += f"max is {np.max(values)},"
            time_series_descriptions += (
                f"25th percentile is {np.percentile(values, 25)},"
            )
            time_series_descriptions += f"median is {np.median(values)},"
            time_series_descriptions += (
                f"75th percentile is {np.percentile(values, 75)},"
            )
            time_series_descriptions += (
                f"root mean square is "
                f"{np.sqrt(np.mean(values ** 2))},"
            )
            time_series_descriptions += (
                f"kurtosis is {stats.kurtosis(values)},"
            )
            time_series_descriptions += f"skew is {stats.skew(values)},"
            time_series_descriptions += (
                f"interquartile range is {stats.iqr(values)}\n"
            )
        return time_series_descriptions

    def prompt_generation(
        self, sample: dict[str, Any]
    ) -> dict[str, Any]:
        """Attach a text prompt built from static, wellness, and series.

        Args:
            sample: Sample with ``static``, ``wellness``, and hourly
                feature arrays.

        Returns:
            The same sample dict with a ``texts`` field set.
        """
        description = ""
        for i, feature in enumerate(STATIC_FEATURES):
            if not np.isnan(sample["static"][i]):
                description += (
                    f"{feature}: {sample['static'][i]}\n".lower()
                )
        for i, feature in enumerate(DAILY_FEATURES):
            if not np.isnan(sample["wellness"][i]):
                description += (
                    f"{feature}: {sample['wellness'][i]}\n".lower()
                )

        description += self.get_time_series_stats(
            sample, HOURLY_FEATURES
        )
        sample["texts"] = description
        return sample

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build one labeled sample per daily wellness report.

        Args:
            patient: A PMData patient with ``pmdata_hourly``,
                ``pmdata_daily``, and optional ``pmdata_static`` events.

        Returns:
            List of sample dicts with hourly tensors, ``wellness``,
            ``static``, ``texts``, and binary ``stress``. Days without
            hourly Fitbit rows or with missing stress are omitted.
        """
        hourly_by_day: dict[str, dict[str, list[float]]] = defaultdict(
            lambda: {name: [] for name in HOURLY_FEATURES}
        )

        for event in patient.get_events(event_type="pmdata_hourly"):
            if event.timestamp is None:
                continue
            day = event.timestamp.strftime("%Y-%m-%d")
            day_series = hourly_by_day[day]
            for name in HOURLY_FEATURES:
                day_series[name].append(
                    _as_float(getattr(event, name, None))
                )

        static_events = patient.get_events(event_type="pmdata_static")
        static_event = static_events[0] if static_events else None
        static = np.asarray(
            [
                _static_value(
                    name,
                    None
                    if static_event is None
                    else getattr(static_event, name, None),
                )
                for name in STATIC_FEATURES
            ],
            dtype=np.float32,
        )

        samples: list[dict[str, Any]] = []
        for report in patient.get_events(event_type="pmdata_daily"):
            if report.timestamp is None:
                continue
            day = report.timestamp.strftime("%Y-%m-%d")
            stress = _as_float(getattr(report, "stress", None))
            if not math.isfinite(stress):
                continue

            day_series = hourly_by_day.get(day)
            if day_series is None or len(day_series["heart_rate"]) == 0:
                continue

            sample: dict[str, Any] = {
                "patient_id": patient.patient_id,
                "record_id": day,
                "stress": int(stress >= self.stress_threshold),
                "wellness": np.asarray(
                    [
                        _as_float(getattr(report, name, None))
                        for name in DAILY_FEATURES
                    ],
                    dtype=np.float32,
                ),
                "static": static.copy(),
            }
            for name in HOURLY_FEATURES:
                sample[name] = np.asarray(
                    day_series[name], dtype=np.float32
                )

            # prompt generation
            sample = self.prompt_generation(sample)
            samples.append(sample)

        return samples


class PMDataPretraining(StressPredictionPMData):
    """One unlabeled sample per Fitbit day, with 24 clock-hour slots.

    Index 0 is midnight. Unobserved hours and missing channel values are
    NaN. The wellness vector and the text prompt use the available
    observations. Unlike :class:`StressPredictionPMData`, days without a
    stress score are kept, and ``output_schema`` is empty.

    Attributes:
        task_name: Task identifier string.
        input_schema: Inherited from :class:`StressPredictionPMData`
            (hourly tensors, ``wellness``, ``static``, ``texts``).
        output_schema: Empty; pretraining does not emit a label.
        cache_version: Cache key segment for the 24-hour layout.

    Args:
        stress_threshold: Unused for labeling here; accepted for
            compatibility with the parent constructor. Default is 4.

    Examples:
        >>> from pyhealth.datasets import PMDataDataset
        >>> from pyhealth.tasks import PMDataPretraining
        >>> dataset = PMDataDataset(
        ...     root="/path/to/pmdata"
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(
        ...     PMDataPretraining()
        ... )  # doctest: +SKIP
        >>> samples[0]["heart_rate"].shape  # doctest: +SKIP
        (24,)
        >>> "stress" in samples[0]  # doctest: +SKIP
        False
    """

    task_name: str = "PMDataPretraining"
    output_schema: ClassVar[dict[str, str]] = {}

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the pretraining task.

        Args:
            *args: Forwarded to :class:`StressPredictionPMData`.
            **kwargs: Forwarded to :class:`StressPredictionPMData`.
        """
        super().__init__(*args, **kwargs)
        # BaseDataset includes instance attributes in the set_task cache key.
        self.cache_version = "clock_hours_24_v1"

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build one unlabeled sample per day with hourly Fitbit data.

        Args:
            patient: A PMData patient with ``pmdata_hourly`` and optional
                ``pmdata_daily`` / ``pmdata_static`` events.

        Returns:
            List of sample dicts with length-24 hourly tensors,
            ``wellness``, ``static``, and ``texts``. No ``stress`` key.
        """
        hourly_by_day = defaultdict(dict)
        for event in patient.get_events(event_type="pmdata_hourly"):
            if event.timestamp is None:
                continue
            day = event.timestamp.strftime("%Y-%m-%d")
            hour = event.timestamp.hour
            hours = hourly_by_day[day]
            if hour in hours:
                raise ValueError(
                    f"Duplicate Fitbit hour for "
                    f"{patient.patient_id} on {day}."
                )
            hours[hour] = event

        reports_by_day = {}
        for report in patient.get_events(event_type="pmdata_daily"):
            if report.timestamp is None:
                continue
            day = report.timestamp.strftime("%Y-%m-%d")
            reports_by_day[day] = report

        static_events = patient.get_events(event_type="pmdata_static")
        static_event = static_events[0] if static_events else None
        static = np.asarray(
            [
                _static_value(name, getattr(static_event, name, None))
                for name in STATIC_FEATURES
            ],
            dtype=np.float32,
        )

        samples = []
        for day, hourly_events in sorted(hourly_by_day.items()):
            report = reports_by_day.get(day)
            wellness = np.asarray(
                [
                    _as_float(getattr(report, name, None))
                    for name in DAILY_FEATURES
                ],
                dtype=np.float32,
            )

            sample = {
                "patient_id": patient.patient_id,
                "record_id": day,
                "wellness": wellness,
                "static": static.copy(),
            }
            for name in HOURLY_FEATURES:
                values = np.full(24, np.nan, dtype=np.float32)
                for hour, event in hourly_events.items():
                    values[hour] = _as_float(
                        getattr(event, name, None)
                    )
                sample[name] = values

            samples.append(self.prompt_generation(sample))

        return samples
