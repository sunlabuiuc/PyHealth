# Authors: Shahmeerdv
# Paper: TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
#   Health Record Time Series Generation (Deng et al., KDD 2025)
# Paper link: https://arxiv.org/abs/2504.17613
# Description: First-24-hour vital-sign series of eICU ICU stays at 5-minute
#   steps, labelled with in-hospital mortality or an ICU stay longer than
#   three days.

"""eICU tasks of the TarDiff paper (Deng et al., 2025).

TarDiff evaluates its generator on eICU ICU stays. Each sample is the first
24 hours of a stay as 288 steps of 5 minutes of 3 vital signs (heart rate,
respiratory rate and oxygen saturation), and the two prediction targets are
in-hospital mortality and an ICU stay longer than three days (Appendix A.1).

The paper does not say how its 31,065 samples were chosen or how missing
readings were handled, so the rules below are labelled assumptions, set out
on :class:`TarDiffMortalityEICU`. They mirror
:class:`~pyhealth.tasks.TarDiffMortalityMIMIC3`. The series come out in
physical units (beats or breaths per minute, per cent); scale them per
channel yourself, since the ``"tensor"`` processor normalizes along the last
axis, which here is time.
"""

from typing import Any, ClassVar

import numpy as np
import polars as pl

from .base_task import BaseTask
from .tardiff_mimic3 import fill_gaps

#: The 3 channels, in the paper's order (Appendix A.1), with the
#: ``vitalperiodic`` column each is read from.
VITAL_COLUMNS: dict[str, str] = {
    "heart_rate": "heartrate",
    "respiratory_rate": "respiration",
    "spo2": "sao2",
}

#: Steps in a sample, and minutes per step: 24 hours at 5 minutes.
TIME_LEN = 288
STEP_MINUTES = 5

# Readings outside ``(low, high]`` are charting errors and are dropped. The
# bounds are an assumption: loose physiological limits, not the paper's.
VALID_RANGES: dict[str, tuple[float, float]] = {
    "heart_rate": (0.0, 300.0),
    "respiratory_rate": (0.0, 100.0),
    "spo2": (0.0, 100.0),
}


def _eicu_age(value: Any) -> float | None:
    """Age in years from eICU's text column (``"> 89"`` becomes 90).

    Examples:
        >>> _eicu_age("63")
        63.0
        >>> _eicu_age("> 89")
        90.0
        >>> _eicu_age(None) is None
        True
    """
    text = str(value).strip()
    if text.startswith(">"):
        return 90.0
    try:
        return float(text)
    except ValueError:
        return None


def binned_vitals(
    offsets: np.ndarray,
    columns: dict[str, np.ndarray],
    step_minutes: int = STEP_MINUTES,
    time_len: int = TIME_LEN,
) -> np.ndarray | None:
    """Bins charted vital signs into fixed-step series.

    A reading falls in step ``k`` when ``k * step <= offset < (k + 1) * step``
    minutes after ICU admission. Readings outside the vital's
    :data:`VALID_RANGES` are dropped, several readings in a step are
    averaged, steps without a reading take the last earlier value, and steps
    before the first reading take the first one.

    Args:
        offsets: minutes after ICU admission of each row.
        columns: for each vital name in :data:`VALID_RANGES`, one value per
            row (NaN where it was not charted).
        step_minutes: minutes per step.
        time_len: number of steps.

    Returns:
        An array of shape ``(len(columns), time_len)``, or None when a vital
        has no reading in the window.

    Examples:
        >>> import numpy as np
        >>> out = binned_vitals(
        ...     np.array([0.0, 5.0, 10.0]),
        ...     {"heart_rate": np.array([60.0, 70.0, 90.0])},
        ...     step_minutes=5,
        ...     time_len=3,
        ... )
        >>> out.tolist()
        [[60.0, 70.0, 90.0]]
    """
    in_window = (offsets >= 0) & (offsets < step_minutes * time_len)
    steps = (offsets[in_window] // step_minutes).astype(int)
    series = np.full((len(columns), time_len), np.nan)
    for row, (name, values) in enumerate(columns.items()):
        values = values[in_window]
        low, high = VALID_RANGES[name]
        keep = ~np.isnan(values) & (values > low) & (values <= high)
        counts = np.bincount(steps[keep], minlength=time_len)
        sums = np.bincount(steps[keep], weights=values[keep], minlength=time_len)
        seen = counts > 0
        series[row, seen] = sums[seen] / counts[seen]
        filled = fill_gaps(series[row])
        if filled is None:
            return None
        series[row] = filled
    return series


class _TarDiffEICU(BaseTask):
    """Shared cohort and series extraction of the TarDiff eICU tasks.

    Subclasses set ``task_name`` and implement :meth:`_label`.
    """

    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        min_age: float = 18.0,
        min_los_hours: float = 24.0,
        time_len: int = TIME_LEN,
        step_minutes: int = STEP_MINUTES,
    ) -> None:
        super().__init__()
        if time_len < 1 or step_minutes < 1:
            raise ValueError("time_len and step_minutes must be at least 1")
        self.min_age = min_age
        self.min_los_hours = min_los_hours
        self.time_len = time_len
        self.step_minutes = step_minutes

    def _label(self, stay: dict[str, Any]) -> int | None:
        """Returns the 0/1 label of an ICU stay row, or None to skip it."""
        raise NotImplementedError

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Turns one patient into one sample per eligible ICU stay.

        A stay is eligible when the patient is an adult (``min_age``), the
        stay lasts at least ``min_los_hours`` and covers the whole window,
        and every vital has a reading in the window.

        Args:
            patient: a :class:`~pyhealth.data.Patient` with ``patient`` and
                ``vitalperiodic`` events (``tables=["vitalperiodic"]``).

        Returns:
            A list of sample dicts. ``signal`` is the ``(3, time_len)``
            series in physical units, in the order of
            :data:`VITAL_COLUMNS`, and ``label`` is 0 or 1.
        """
        stays = patient.get_events(event_type="patient", return_df=True)
        vitals = patient.get_events(event_type="vitalperiodic", return_df=True)
        if stays.height == 0 or vitals.height == 0:
            return []
        vitals = vitals.select(
            pl.col("vitalperiodic/patientunitstayid").cast(pl.Int64).alias("stay_id"),
            pl.col("vitalperiodic/observationoffset")
            .cast(pl.Float64, strict=False)
            .alias("offset"),
            *(
                pl.col(f"vitalperiodic/{column}")
                .cast(pl.Float64, strict=False)
                .alias(name)
                for name, column in VITAL_COLUMNS.items()
            ),
        )
        window_minutes = self.step_minutes * self.time_len
        samples = []
        for row in stays.iter_rows(named=True):
            stay_id = _to_int(row.get("patient/patientunitstayid"))
            discharge = _to_float(row.get("patient/unitdischargeoffset"))
            age = _eicu_age(row.get("patient/age"))
            if stay_id is None or discharge is None or age is None:
                continue
            if age < self.min_age:
                continue
            if discharge < max(self.min_los_hours * 60.0, window_minutes):
                continue
            label = self._label(
                {
                    "unit_minutes": discharge,
                    "hospital_status": str(
                        row.get("patient/hospitaldischargestatus") or ""
                    ).strip(),
                }
            )
            if label is None:
                continue
            mine = vitals.filter(pl.col("stay_id") == stay_id)
            series = binned_vitals(
                mine["offset"].to_numpy(),
                {name: mine[name].to_numpy() for name in VITAL_COLUMNS},
                self.step_minutes,
                self.time_len,
            )
            if series is None:
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "icustay_id": str(stay_id),
                    "signal": series.tolist(),
                    "label": label,
                }
            )
        return samples


def _to_float(value: Any) -> float | None:
    """Returns ``value`` as a finite float, or None if it is not one."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _to_int(value: Any) -> int | None:
    """Returns ``value`` as an int, or None if it is not a number."""
    number = _to_float(value)
    return None if number is None else int(number)


class TarDiffMortalityEICU(_TarDiffEICU):
    """In-hospital mortality from the first 24 hours of vitals (TarDiff).

    One sample per eligible ICU stay of :class:`~pyhealth.datasets.eICUDataset`
    (load it with ``tables=["vitalperiodic"]``), as in Deng et al. (2025),
    "TarDiff: Target-Oriented Diffusion Guidance for Synthetic Electronic
    Health Record Time Series Generation" (https://arxiv.org/abs/2504.17613),
    Appendix A.1. The label is 1 when the patient died during the hospital
    stay (``hospitaldischargestatus`` is ``"Expired"``) and 0 when alive; stays
    with an unknown status are skipped.

    What the paper fixes: 288 steps of 5 minutes of heart rate, respiratory
    rate and oxygen saturation, from the first 24 hours of the stay.

    What the paper leaves open, so assumed here (each can be changed):

    * Cohort: adults (``min_age``) whose stay lasts at least 24 hours
      (``min_los_hours``), so the window lies inside the stay, and only
      stays in which every vital has a reading in the window. The paper's
      31,065 samples cannot be reproduced exactly from this description.
    * Cleaning: implausible readings dropped (:data:`VALID_RANGES`), several
      readings in a step averaged, empty steps forward filled and the leading
      ones back filled.

    A patient can have several stays, so split by patient, not by sample
    (for example with :func:`~pyhealth.datasets.split_by_patient`).

    Args:
        min_age: smallest age in years (``"> 89"`` counts as 90).
        min_los_hours: shortest ICU stay in hours.
        time_len: number of steps.
        step_minutes: minutes per step.

    Examples:
        >>> from pyhealth.tasks import TarDiffMortalityEICU
        >>> task = TarDiffMortalityEICU()
        >>> task.input_schema, task.output_schema
        ({'signal': 'tensor'}, {'label': 'binary'})
    """

    task_name: ClassVar[str] = "TarDiffMortalityEICU"

    def _label(self, stay: dict[str, Any]) -> int | None:
        status = stay["hospital_status"]
        if status not in ("Alive", "Expired"):
            return None
        return int(status == "Expired")


class TarDiffICUStayEICU(_TarDiffEICU):
    """ICU stay longer than three days from the first 24 hours of vitals.

    The same samples as :class:`TarDiffMortalityEICU` (see there for the
    cohort and the assumptions), labelled 1 when the ICU stay lasts more than
    three days (``unitdischargeoffset`` above 4,320 minutes), the paper's
    second task.

    Args:
        min_age: smallest age in years (``"> 89"`` counts as 90).
        min_los_hours: shortest ICU stay in hours.
        time_len: number of steps.
        step_minutes: minutes per step.

    Examples:
        >>> from pyhealth.tasks import TarDiffICUStayEICU
        >>> TarDiffICUStayEICU().task_name
        'TarDiffICUStayEICU'
    """

    task_name: ClassVar[str] = "TarDiffICUStayEICU"

    def _label(self, stay: dict[str, Any]) -> int | None:
        return int(stay["unit_minutes"] > 3 * 24 * 60)
