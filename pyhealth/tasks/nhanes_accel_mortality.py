"""Mortality prediction from NHANES 2003-2006 accelerometer epochs.

Paper: Song, Yin, et al., "MotionAge: A Deep Learning Framework for
Biological Age Prediction from Wearable Activity", MLHC 2026.
https://openreview.net/pdf?id=xGw1o9acWa

Built on :class:`~pyhealth.datasets.NHANESAccelDataset`.

Contributors:
    Srihas Rao (NetID: srao57)
    Deepak Salian (NetID: dsali5)
    Arjit Bose (NetID: arjit2)
"""

import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import polars as pl

from pyhealth.data import Patient

from .base_task import BaseTask


class NHANESAccelMortalityPrediction(BaseTask):
    """All-cause mortality within a follow-up horizon, per activity window.

    Each participant's 5-minute epochs from
    :class:`~pyhealth.datasets.NHANESAccelDataset` are laid on a regular
    grid (epochs missing from the recording count as not worn) and cut
    into windows of ``seq_len`` epochs. A window is kept when at least
    ``min_coverage`` of its epochs were worn, and every kept window becomes
    one sample carrying the participant's label.

    ``signal`` holds one row per epoch, with these channels in order:

    * ``log1p`` of the epoch's mean activity count (0 when not worn);
    * the worn flag (1 or 0), only when ``use_wear_mask`` is True;
    * sine and cosine of the time of day, and a weekend flag, only when
      ``time_features`` is True.

    Dropping the worn flag is the ablation: the model then sees non-wear
    only as zero activity, which looks the same as sitting still.

    The label is 1 when the participant died within ``followup_months``,
    0 when they were followed for at least that long without dying within
    it, and the participant is skipped when follow-up ended earlier or the
    mortality record is missing. Follow-up is counted from the
    accelerometer exam (``permth_exm``) by default, falling back to the
    interview (``permth_int``) when the exam value is missing.

    All windows of a participant share one label, so split the samples by
    participant, never by window.

    Args:
        seq_len: Epochs per window. 288 is one day; the default 1008 is
            3.5 days, the window length in the paper.
        stride: Epochs between window starts. None (default) means
            ``seq_len``, so windows do not overlap.
        min_coverage: Smallest fraction of worn epochs a window needs.
            Default is 0.3.
        min_epoch_wear: Smallest fraction of an epoch's minutes that must
            be worn for the epoch to count as worn. Default is 0.6 (3 of
            5 minutes).
        followup_months: Horizon of the label in months. Default is 60.
        min_age: Skip participants younger than this, or None (default)
            to keep everyone the dataset kept.
        use_wear_mask: Add the worn flag as a channel. Default is True.
        time_features: Add time-of-day and weekend channels. Default is
            True.
        include_demographics: Add a ``demographics`` input with age and a
            female flag. Default is False.
        from_exam: Count follow-up from the exam (True, default) or from
            the interview (False).

    Examples:
        >>> from pyhealth.datasets import NHANESAccelDataset
        >>> from pyhealth.tasks import NHANESAccelMortalityPrediction
        >>> dataset = NHANESAccelDataset(root="/data/nhanes")  # doctest: +SKIP
        >>> task = NHANESAccelMortalityPrediction(seq_len=288)
        >>> sorted(task.input_schema)
        ['signal']
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([288, 5])
    """

    task_name: str = "NHANESAccelMortalityPrediction"
    input_schema: dict[str, Any]
    output_schema: dict[str, Any]

    def __init__(
        self,
        seq_len: int = 1008,
        stride: int | None = None,
        min_coverage: float = 0.3,
        min_epoch_wear: float = 0.6,
        followup_months: int = 60,
        min_age: float | None = None,
        use_wear_mask: bool = True,
        time_features: bool = True,
        include_demographics: bool = False,
        from_exam: bool = True,
    ) -> None:
        """Sets the task options; see the class docstring for each one.

        Raises:
            ValueError: If a length is not positive or a fraction is
                outside [0, 1].

        Examples:
            >>> task = NHANESAccelMortalityPrediction(use_wear_mask=False)
            >>> task.n_channels
            4
        """
        if seq_len < 1:
            raise ValueError(f"seq_len must be positive, got {seq_len}")
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be positive, got {stride}")
        if followup_months < 1:
            raise ValueError(f"followup_months must be positive, got {followup_months}")
        for name, value in (
            ("min_coverage", min_coverage),
            ("min_epoch_wear", min_epoch_wear),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {value}")
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride
        self.min_coverage = min_coverage
        self.min_epoch_wear = min_epoch_wear
        self.followup_months = followup_months
        self.min_age = min_age
        self.use_wear_mask = use_wear_mask
        self.time_features = time_features
        self.include_demographics = include_demographics
        self.from_exam = from_exam
        super().__init__()
        # The schemas depend on the options, so each instance builds its own.
        self.input_schema = {"signal": ("tensor", {"normalization": "zscore"})}
        self.output_schema = {"mortality": "binary"}
        if include_demographics:
            # A missing age or sex is NaN, which becomes 0 (the training
            # mean) after normalization.
            self.input_schema["demographics"] = (
                "tensor",
                {"normalization": "zscore", "impute_strategy": "zero"},
            )

    @property
    def n_channels(self) -> int:
        """Number of columns in each ``signal`` row.

        Examples:
            >>> NHANESAccelMortalityPrediction().n_channels
            5
        """
        return 1 + int(self.use_wear_mask) + 3 * int(self.time_features)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Builds this participant's window samples.

        Args:
            patient: One participant of ``NHANESAccelDataset``.

        Returns:
            One dict per kept window with ``patient_id``, ``window_start``
            (first epoch of the window), ``signal`` (``seq_len`` rows of
            ``n_channels`` floats), ``mortality`` (0 or 1) and, when
            ``include_demographics`` is True, ``demographics``. Empty when
            the participant has no label, is too young or has no window
            with enough wear.

        Examples:
            >>> task = NHANESAccelMortalityPrediction(seq_len=288)
            >>> samples = task(patient)  # doctest: +SKIP
            >>> samples[0]["mortality"] in (0, 1)  # doctest: +SKIP
            True
        """
        person = _first_attributes(patient, "demographics")
        if person is None:
            return []
        age = _to_float(person.get("age"))
        if self.min_age is not None and (age is None or age < self.min_age):
            return []

        label = mortality_label(
            _first_attributes(patient, "mortality") or {},
            self.followup_months,
            self.from_exam,
        )
        if label is None:
            return []

        epochs = patient.get_events("activity", return_df=True)
        if epochs.height == 0:
            return []
        grid, worn = self._epoch_grid(epochs)

        extra: dict[str, Any] = {}
        if self.include_demographics:
            sex = _to_float(person.get("sex"))
            female = math.nan if sex is None else float(sex == 2)
            extra["demographics"] = [
                math.nan if age is None else age,
                female,
            ]

        samples = []
        for start, rows in self._windows(grid, worn):
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "window_start": start,
                    "signal": rows,
                    "mortality": label,
                    **extra,
                }
            )
        return samples

    def _epoch_grid(self, epochs: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Places the epochs on a regular grid of ``n_channels`` columns.

        Row ``i`` is epoch ``i`` counted from the participant's first
        epoch. Epochs absent from the recording get zero activity and are
        marked not worn; their time features follow from the grid position.

        Returns:
            The grid, and a boolean array of which rows were worn. Wear is
            returned on its own because the ablation leaves the worn
            column out, while coverage is still judged on real wear.
        """
        epochs = epochs.sort("activity/epoch")
        index = epochs["activity/epoch"].to_numpy().astype(np.int64)
        index -= index[0]
        length = int(index[-1]) + 1

        wear_fraction = np.zeros(length)
        wear_fraction[index] = epochs["activity/wear_fraction"].to_numpy()
        worn = wear_fraction >= self.min_epoch_wear
        worn &= wear_fraction > 0  # An epoch with no worn minute never counts.

        counts = np.zeros(length)
        counts[index] = epochs["activity/activity"].fill_null(0).to_numpy()
        counts = np.where(worn, np.log1p(np.clip(counts, 0.0, None)), 0.0)

        columns = [counts]
        if self.use_wear_mask:
            columns.append(worn.astype(float))
        if self.time_features:
            first = epochs.row(0, named=True)
            start_minute = (
                int(first["activity/day_of_week"]) * 1440
                + first["timestamp"].hour * 60
                + first["timestamp"].minute
            )
            minute_of_week = (start_minute + 5 * np.arange(length)) % (7 * 1440)
            angle = 2.0 * np.pi * (minute_of_week % 1440) / 1440.0
            day = minute_of_week // 1440  # 0 = Sunday ... 6 = Saturday.
            columns += [
                np.sin(angle),
                np.cos(angle),
                np.isin(day, (0, 6)).astype(float),
            ]
        return np.stack(columns, axis=1), worn

    def _windows(
        self, grid: np.ndarray, worn: np.ndarray
    ) -> Iterator[tuple[int, list[list[float]]]]:
        """Yields ``(start, rows)`` for each window with enough wear."""
        last_start = len(grid) - self.seq_len
        for start in range(0, last_start + 1, self.stride):
            stop = start + self.seq_len
            if worn[start:stop].mean() >= self.min_coverage:
                yield start, grid[start:stop].tolist()


def mortality_label(
    record: dict[str, Any], followup_months: int, from_exam: bool = True
) -> int | None:
    """Labels one participant from their linked mortality attributes.

    Args:
        record: The ``mortality`` event's attributes (``mortstat``,
            ``permth_exm``, ``permth_int``), as strings or numbers.
        followup_months: Horizon of the label in months.
        from_exam: Prefer months since the exam (True) or the interview.

    Returns:
        1 if death came within the horizon, 0 if the participant was
        followed for the whole horizon without dying within it, and None
        if follow-up was too short or a value is missing.

    Examples:
        >>> mortality_label({"mortstat": "1", "permth_exm": "30"}, 60)
        1
        >>> mortality_label({"mortstat": "0", "permth_exm": "75"}, 60)
        0
        >>> mortality_label({"mortstat": "0", "permth_exm": "40"}, 60) is None
        True
    """
    status = _to_float(record.get("mortstat"))
    order = ("permth_exm", "permth_int") if from_exam else ("permth_int",)
    months = None
    for key in order:
        months = _to_float(record.get(key))
        if months is not None:
            break
    if status is None or months is None:
        return None
    if status == 1 and months <= followup_months:
        return 1
    if months >= followup_months:
        return 0
    return None  # Alive, but not followed for the whole horizon.


def _first_attributes(patient: Patient, event_type: str) -> dict | None:
    """Attributes of the participant's first event of a type, or None."""
    events = patient.get_events(event_type)
    if not events:
        return None
    return dict(events[0].attr_dict)


def _to_float(value: Any) -> float | None:
    """Reads a number stored as text or a number; None when missing."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else number
