# Authors: Shahmeerdv
# Paper: TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
#   Health Record Time Series Generation (Deng et al., KDD 2025)
# Paper link: https://arxiv.org/abs/2504.17613
# Description: First-24-hour vital-sign series of MIMIC-III ICU stays, labelled
#   with in-hospital mortality or an ICU stay longer than three days.

"""MIMIC-III tasks of the TarDiff paper (Deng et al., 2025).

TarDiff evaluates its generator on MIMIC-III ICU stays. Each sample is the
first 24 hours of a stay as 24 hourly steps of 7 vital signs (heart rate,
systolic, diastolic and mean blood pressure, respiratory rate, temperature
and oxygen saturation), and the two prediction targets are in-hospital
mortality and an ICU stay longer than three days (Appendix A.1).

The paper does not say how its 20,920 samples were chosen or how missing
readings were handled, so the rules below are labelled assumptions, set out
on :class:`TarDiffMortalityMIMIC3`. The series come out in physical units
(beats per minute, mmHg, breaths per minute, degrees Celsius, per cent).
Scale them yourself, for example per channel with training-set statistics:
the ``"tensor"`` processor normalizes along the last axis, which here is time.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .base_task import BaseTask

#: The 7 channels, in the paper's order (Appendix A.1).
VITALS: tuple[str, ...] = (
    "heart_rate",
    "systolic_bp",
    "diastolic_bp",
    "mean_bp",
    "respiratory_rate",
    "temperature",
    "spo2",
)

#: Hourly steps in a sample.
TIME_LEN = 24

# Item ids per vital, as ``(preferred, fallback)``. Both MIMIC-III charting
# systems are read (CareVue ids, then MetaVision ids). For blood pressure the
# preferred items are the non-invasive cuff, the fallback the arterial line:
# an hour with a cuff reading uses only cuff readings, and an hour without
# one uses the arterial readings. The ids follow MIMIC-Extract's
# ``itemid_to_variable_map`` (https://github.com/MLforHealth/MIMIC_Extract).
# This is an assumption: the paper does not list its items.
DEFAULT_ITEMIDS: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = {
    "heart_rate": ((211, 220045), ()),
    "systolic_bp": ((455, 220179), (51, 220050)),
    "diastolic_bp": ((8441, 220180), (8368, 220051)),
    "mean_bp": ((456, 220181), (52, 220052)),
    "respiratory_rate": ((618, 615, 220210, 224690), ()),
    "temperature": ((676, 677, 678, 679, 223761, 223762), ()),
    "spo2": ((646, 220277), ()),
}

# Temperatures charted in Fahrenheit, converted to Celsius.
FAHRENHEIT_ITEMIDS: frozenset[int] = frozenset({678, 679, 223761})

# Readings outside ``(low, high]`` are charting errors and are dropped. The
# bounds are an assumption: loose physiological limits, not the paper's.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "heart_rate": (0.0, 300.0),
    "systolic_bp": (0.0, 400.0),
    "diastolic_bp": (0.0, 300.0),
    "mean_bp": (0.0, 300.0),
    "respiratory_rate": (0.0, 100.0),
    "temperature": (25.0, 45.0),
    "spo2": (0.0, 100.0),
}


def _to_float(value: Any) -> float | None:
    """Returns ``value`` as a finite float, or None if it is not one.

    Examples:
        >>> _to_float("80.5")
        80.5
        >>> _to_float("abc") is None
        True
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _to_datetime(value: Any) -> datetime | None:
    """Returns ``value`` as a datetime (parsing MIMIC strings), or None.

    Examples:
        >>> _to_datetime("2101-10-20 19:08:00").hour
        19
        >>> _to_datetime(None) is None
        True
    """
    if isinstance(value, datetime):
        return value
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def fill_gaps(values: np.ndarray) -> np.ndarray | None:
    """Fills the empty steps of one series.

    Each NaN takes the last earlier measured value, and the NaNs before the
    first measurement take the first measured value.

    Args:
        values: a 1-D series with NaN where nothing was measured.

    Returns:
        A filled copy, or None when nothing was measured.

    Examples:
        >>> import numpy as np
        >>> nan = float("nan")
        >>> fill_gaps(np.array([nan, 2.0, nan, 5.0, nan])).tolist()
        [2.0, 2.0, 2.0, 5.0, 5.0]
        >>> fill_gaps(np.array([nan, nan])) is None
        True
    """
    measured = ~np.isnan(values)
    if not measured.any():
        return None
    first = int(np.argmax(measured))
    # Index of the last measured step at or before each step (0 before the
    # first one, overwritten just below).
    last = np.maximum.accumulate(np.where(measured, np.arange(len(values)), 0))
    filled = values[last]
    filled[:first] = filled[first]
    return filled


def hourly_vitals(
    readings: Sequence[tuple[datetime, int, float]],
    start: datetime,
    itemids: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] = DEFAULT_ITEMIDS,
    time_len: int = TIME_LEN,
) -> np.ndarray | None:
    """Bins charted readings into hourly vital-sign series.

    A reading falls in hour ``h`` when ``h <= (time - start) < h + 1`` hours.
    Readings are cleaned first: temperatures in Fahrenheit become Celsius,
    then readings outside the vital's :data:`VALID_RANGES` are dropped. An
    hour's value is the mean of its readings from the preferred items of the
    vital, or, when it has none, from the fallback items. Hours without a
    value take the last earlier one, and hours before the first measurement
    take the first one.

    Args:
        readings: ``(time, itemid, value)`` triples.
        start: time of hour 0.
        itemids: for each vital, its ``(preferred, fallback)`` item ids.
        time_len: number of hourly steps.

    Returns:
        An array of shape ``(len(itemids), time_len)``, or None when a
        vital has no reading in the window.

    Examples:
        >>> from datetime import datetime, timedelta
        >>> start = datetime(2100, 1, 1)
        >>> ids = {"heart_rate": ((211,), ())}
        >>> readings = [(start + timedelta(hours=1, minutes=5), 211, 80.0)]
        >>> hourly_vitals(readings, start, ids, time_len=3).tolist()
        [[80.0, 80.0, 80.0]]
        >>> hourly_vitals([], start, ids, time_len=3) is None
        True
    """
    names = list(itemids)
    tier_of = {
        itemid: (name, tier)
        for name, tiers in itemids.items()
        for tier, tier_ids in enumerate(tiers)
        for itemid in tier_ids
    }
    # sums[name][tier] and counts[name][tier] hold one entry per hour.
    sums = {n: np.zeros((2, time_len)) for n in names}
    counts = {n: np.zeros((2, time_len)) for n in names}
    for time, itemid, value in readings:
        if itemid not in tier_of:
            continue
        name, tier = tier_of[itemid]
        if name == "temperature" and itemid in FAHRENHEIT_ITEMIDS:
            value = (value - 32.0) * 5.0 / 9.0
        low, high = VALID_RANGES.get(name, (-np.inf, np.inf))
        if not low < value <= high:
            continue
        hour = int((time - start).total_seconds() // 3600)
        if 0 <= hour < time_len:
            sums[name][tier, hour] += value
            counts[name][tier, hour] += 1.0
    series = np.full((len(names), time_len), np.nan)
    for row, name in enumerate(names):
        for tier in (1, 0):  # fallback first, so preferred readings overwrite
            seen = counts[name][tier] > 0
            series[row, seen] = sums[name][tier, seen] / counts[name][tier, seen]
        filled = fill_gaps(series[row])
        if filled is None:
            return None
        series[row] = filled
    return series


class _TarDiffMIMIC3(BaseTask):
    """Shared cohort and series extraction of the TarDiff MIMIC-III tasks.

    Subclasses set ``task_name``, ``output_schema`` and ``_label``.
    """

    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}

    def __init__(
        self,
        min_age: float = 18.0,
        min_los_hours: float = 24.0,
        time_len: int = TIME_LEN,
        itemids: dict[str, tuple[Sequence[int], Sequence[int]]] | None = None,
    ) -> None:
        super().__init__()
        if time_len < 1:
            raise ValueError("time_len must be at least 1")
        self.min_age = min_age
        self.min_los_hours = min_los_hours
        self.time_len = time_len
        self.itemids = {
            name: (tuple(int(i) for i in tiers[0]), tuple(int(i) for i in tiers[1]))
            for name, tiers in (itemids or DEFAULT_ITEMIDS).items()
        }
        self._wanted = {
            itemid for tiers in self.itemids.values() for ids in tiers for itemid in ids
        }

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Drops chart rows of items the task does not read.

        ``chartevents`` has hundreds of millions of rows on full MIMIC-III,
        so this keeps the per-patient frames small.

        Args:
            df: the dataset's global event frame.

        Returns:
            The frame without the unused chart rows.
        """
        if "chartevents/itemid" not in set(df.collect_schema().names()):
            return df
        used = (
            pl.col("chartevents/itemid")
            .cast(pl.Float64, strict=False)
            .is_in([float(i) for i in sorted(self._wanted)])
        )
        return df.filter((pl.col("event_type") != "chartevents") | used)

    def _label(self, patient: Any, stay: Any) -> int | None:
        """Returns the 0/1 label of an ICU stay, or None to skip the stay."""
        raise NotImplementedError

    def _age_at(self, patient: Any, stay: Any) -> float | None:
        """Age in years at ICU admission (None when the birth date is missing).

        MIMIC-III shifts the birth date of patients over 89 by about three
        centuries, so they come out far above any ``min_age``.
        """
        for event in patient.get_events(event_type="patients"):
            dob = _to_datetime(getattr(event, "dob", None))
            if dob is not None:
                return (stay.timestamp - dob).days / 365.25
        return None

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Turns one patient into one sample per eligible ICU stay.

        A stay is eligible when the patient is an adult at admission
        (``min_age``), the stay lasts at least ``min_los_hours``, and every
        vital has a reading in the first ``time_len`` hours.

        Args:
            patient: a :class:`~pyhealth.data.Patient` with ``patients``,
                ``admissions``, ``icustays`` and ``chartevents`` events.

        Returns:
            A list of sample dicts. ``signal`` is the ``(7, time_len)``
            series in physical units, in the order of :data:`VITALS`, and
            ``label`` is 0 or 1.
        """
        samples = []
        for stay in patient.get_events(event_type="icustays"):
            outtime = _to_datetime(getattr(stay, "outtime", None))
            if stay.timestamp is None or outtime is None:
                continue
            los_hours = (outtime - stay.timestamp).total_seconds() / 3600.0
            if los_hours < max(self.min_los_hours, self.time_len):
                continue
            age = self._age_at(patient, stay)
            if age is None or age < self.min_age:
                continue
            label = self._label(patient, stay)
            if label is None:
                continue
            # Chart times have no seconds, so the window starts at the
            # admission minute.
            start = stay.timestamp.replace(second=0, microsecond=0)
            stay_id = _to_float(getattr(stay, "icustay_id", None))
            readings = []
            for event in patient.get_events(
                event_type="chartevents",
                start=start,
                end=start + timedelta(hours=self.time_len),
            ):
                event_stay = _to_float(getattr(event, "icustay_id", None))
                if None not in (event_stay, stay_id) and event_stay != stay_id:
                    continue
                itemid = _to_float(getattr(event, "itemid", None))
                value = _to_float(getattr(event, "valuenum", None))
                if itemid is None or value is None:
                    continue
                readings.append((event.timestamp, int(itemid), value))
            series = hourly_vitals(readings, start, self.itemids, self.time_len)
            if series is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "icustay_id": str(getattr(stay, "icustay_id", "")),
                    "signal": series.tolist(),
                    "label": label,
                }
            )
        return samples


class TarDiffMortalityMIMIC3(_TarDiffMIMIC3):
    """In-hospital mortality from the first 24 hours of vitals (TarDiff).

    One sample per eligible ICU stay of
    :class:`~pyhealth.datasets.MIMIC3Dataset`, as in Deng et al. (2025),
    "TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
    Health Record Time Series Generation" (https://arxiv.org/abs/2504.17613),
    Appendix A.1. The label is 1 when the patient died during the hospital
    admission of the stay (``hospital_expire_flag``).

    What the paper fixes: 24 hourly steps of heart rate, systolic,
    diastolic and mean blood pressure, respiratory rate, temperature and
    oxygen saturation, from the first 24 hours of the stay.

    What the paper leaves open, so assumed here (each can be changed):

    * Cohort: adults (``min_age``) whose stay lasts at least 24 hours
      (``min_los_hours``), so the window lies inside the stay, and only
      stays in which every vital has a reading in the window. The paper's
      20,920 samples cannot be reproduced exactly from this description.
    * Items: both MIMIC-III charting systems, with the non-invasive blood
      pressure preferred over the arterial line (``itemids``).
    * Cleaning: Fahrenheit converted to Celsius, implausible readings
      dropped (:data:`VALID_RANGES`), several readings in an hour averaged,
      empty hours forward filled and the leading ones back filled.

    A patient can have several stays, so split by patient, not by sample
    (for example with
    :func:`~pyhealth.datasets.split_by_patient`), to keep one patient's
    stays out of both the training and the test set.

    Args:
        min_age: smallest age in years at ICU admission.
        min_los_hours: shortest ICU stay in hours.
        time_len: number of hourly steps.
        itemids: for each vital, its ``(preferred, fallback)`` item ids;
            defaults to :data:`DEFAULT_ITEMIDS`.

    Examples:
        >>> from pyhealth.tasks import TarDiffMortalityMIMIC3
        >>> task = TarDiffMortalityMIMIC3()
        >>> task.input_schema, task.output_schema
        ({'signal': 'tensor'}, {'label': 'binary'})
    """

    task_name: ClassVar[str] = "TarDiffMortalityMIMIC3"
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def _label(self, patient: Any, stay: Any) -> int | None:
        hadm_id = getattr(stay, "hadm_id", None)
        for admission in patient.get_events(event_type="admissions"):
            if str(getattr(admission, "hadm_id", "")) == str(hadm_id):
                flag = _to_float(getattr(admission, "hospital_expire_flag", None))
                return None if flag is None else int(flag > 0)
        return None


class TarDiffICUStayMIMIC3(_TarDiffMIMIC3):
    """ICU stay longer than three days from the first 24 hours of vitals.

    The same samples as :class:`TarDiffMortalityMIMIC3` (see there for the
    cohort and the assumptions), labelled 1 when the ICU stay lasts more
    than three days (72 hours from ICU admission to discharge), the paper's
    second task.

    Args:
        min_age: smallest age in years at ICU admission.
        min_los_hours: shortest ICU stay in hours.
        time_len: number of hourly steps.
        itemids: for each vital, its ``(preferred, fallback)`` item ids;
            defaults to :data:`DEFAULT_ITEMIDS`.

    Examples:
        >>> from pyhealth.tasks import TarDiffICUStayMIMIC3
        >>> TarDiffICUStayMIMIC3().task_name
        'TarDiffICUStayMIMIC3'
    """

    task_name: ClassVar[str] = "TarDiffICUStayMIMIC3"
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def _label(self, patient: Any, stay: Any) -> int | None:
        outtime = _to_datetime(getattr(stay, "outtime", None))
        if outtime is None:
            return None
        return int(outtime - stay.timestamp > timedelta(days=3))
