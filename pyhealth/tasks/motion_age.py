"""NHANES task for predicting 60-month mortality from accelerometer data.

Paper: MotionAge: A Deep Learning Framework for Biological Age Prediction
from Wearable Activity (https://openreview.net/pdf?id=xGw1o9acWa).
Reference code: https://github.com/jackie-jiaqi-yin/MotionAge
"""

from collections.abc import Iterable
from itertools import pairwise
from math import isfinite
from numbers import Real
from typing import Any, Literal, NamedTuple, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import torch

from pyhealth.data import Event, Patient
from pyhealth.processors import TensorProcessor
from pyhealth.processors.utils import fit_normalization

from .base_task import BaseTask

_DEFAULT_MIN_AGE = 18


class _ActivityEpochs(NamedTuple):
    intensity: npt.NDArray[np.float64]
    hour: npt.NDArray[np.intp]
    day: npt.NDArray[np.intp]
    wear_mask: npt.NDArray[np.bool_]


class _WearIntensityProcessor(TensorProcessor):
    """Fit one intensity scale on worn NHANES epochs, then transform the full grid."""

    def __init__(self) -> None:
        super().__init__()
        self.learns_statistics = True

    def fit(self, samples: Iterable[dict[str, Any]], field: str) -> None:
        """Fit from re-iterable task samples, each with a ``wear_mask`` field."""

        super().fit(samples, field)
        center, scale = fit_normalization(
            (
                np.asarray(sample[field], dtype=np.float64)[mask].reshape(-1, 1)
                for sample in samples
                if (mask := np.asarray(sample["wear_mask"], dtype=bool)).any()
            ),
            "zscore",
        )
        if not center:
            raise ValueError("Intensity normalization requires worn training epochs")
        self.mean = center[0]
        self.std = scale[0]

    def process(self, value: Any) -> torch.Tensor:
        return (super().process(value) - self.mean) / self.std

    def __repr__(self) -> str:
        return f"_WearIntensityProcessor(dtype={self.dtype})"


class NHANES60MonthMortality(BaseTask):
    """Task for predicting 60-month (5 year) mortality from accelerometer data.

    Works with :class:`~pyhealth.datasets.NHANESDataset`.

    Each sample is a fixed-length window of a participant's activity recording.
    All windows from the same participant share a binary label indicating
    whether the participant died within 60 months of the NHANES interview.
    Participants whose follow-up does not establish this outcome are excluded.

    Each five-minute epoch contains the mean activity during wear minutes,
    hour of day, day of week, and a binary wear mask. Windows with insufficient
    wear coverage are dropped. Within retained windows, epochs that do not
    meet the wear threshold are masked rather than removed, preserving the
    regular five-minute spacing.

    Baseline covariates come from the participant record and are shared across
    that participant's windows. Numeric covariates are standardized, missing
    values are filled with the fitted mean, and a missing-value indicator is
    appended for each field.

    Args:
        features: ``"wearable"`` (F), ``"age"`` (FA), or ``"routine"`` (FRC).
            Routine features include age, sex, income, BMI, waist circumference,
            and systolic and diastolic blood pressure.
        seq_len: Window length in five-minute epochs.
        stride: Window step in epochs. Defaults to non-overlapping windows.
        window_coverage: Minimum fraction of valid epochs for a retained window.
        epoch_coverage: Minimum fraction of worn minutes for a valid epoch.
        min_age: Minimum age at interview. The original implementation uses 18.
        require_calibration: Exclude minutes from monitors not in calibration.
        normalize_intensity: Standardize intensity using the mean and population
            standard deviation of worn epochs in the fitted windows. The same
            transform applies to every epoch, including masked positions.
            By default, intensity is left unscaled.
        pos_weight: A finite, strictly positive loss weight for the positive class,
            ``"balanced"`` for the ratio of negative to positive fitted windows,
            or ``None`` (default) for unweighted loss.

    Examples:
        >>> from pyhealth.data import Event
        >>> from pyhealth.tasks import NHANES60MonthMortality
        >>> NHANES60MonthMortality.label(
        ...     Event("participants", ridageyr=65, eligstat=1, mortstat=1, permth_int=60)
        ... )
        1
    """

    task_name: str = "NHANES60MonthMortality"

    def __init__(
        self,
        *,
        features: Literal["wearable", "age", "routine"] = "wearable",
        seq_len: int = 1008,
        stride: int | None = None,
        window_coverage: float = 0.3,
        epoch_coverage: float = 0.2,
        min_age: int = _DEFAULT_MIN_AGE,
        require_calibration: bool = True,
        normalize_intensity: bool = False,
        pos_weight: float | Literal["balanced"] | None = None,
    ) -> None:
        super().__init__()

        if min_age < 0:
            raise ValueError("min_age must be nonnegative")
        if seq_len < 1:
            raise ValueError("seq_len must be positive")
        if stride is not None and stride < 1:
            raise ValueError("stride must be positive")
        if not (0 < epoch_coverage <= 1 and 0 < window_coverage <= 1):
            raise ValueError("Coverage thresholds must be in (0, 1]")
        if features not in ("wearable", "age", "routine"):
            raise ValueError("features must be wearable, age, or routine")

        if pos_weight is None:
            valid_pos_weight = True
        elif isinstance(pos_weight, str):
            valid_pos_weight = pos_weight == "balanced"
        elif isinstance(pos_weight, Real) and not isinstance(pos_weight, bool):
            valid_pos_weight = isfinite(pos_weight) and pos_weight > 0
        else:
            valid_pos_weight = False
        if not valid_pos_weight:
            raise ValueError(
                "pos_weight must be None, 'balanced', or a finite positive number"
            )

        self.features = features
        self.seq_len = seq_len
        self.stride = seq_len if stride is None else stride
        self.window_coverage = window_coverage
        self.epoch_coverage = epoch_coverage
        self.min_age = min_age
        self.require_calibration = require_calibration
        self.normalize_intensity = normalize_intensity
        self.pos_weight = pos_weight
        self.output_schema: dict[str, Any] = {
            "mortality_60m": "binary"
            if pos_weight is None
            else ("binary", {"pos_weight": pos_weight})
        }
        self.input_schema: dict[str, Any] = {
            "intensity": _WearIntensityProcessor if normalize_intensity else "tensor",
            "hour": ("tensor", {"dtype": torch.long}),
            "day": ("tensor", {"dtype": torch.long}),
            "wear_mask": ("tensor", {"dtype": torch.bool}),
        }
        if features != "wearable":
            self.input_schema["baseline_numeric"] = (
                "tensor",
                {
                    "normalization": "zscore",
                    "missing_indicators": True,
                    "impute_strategy": "zero",
                },
            )
        if features == "routine":
            self.input_schema["baseline_categorical"] = ("tensor", {"dtype": torch.long})

    @staticmethod
    def label(event: Event, *, min_age: int = _DEFAULT_MIN_AGE) -> int | None:
        """Assign a 60-month mortality label from the NHANES interview date.

        Args:
            event: Participant metadata with age and public mortality fields.
            min_age: Minimum age at interview.

        Returns:
            1 if the participant died within 60 months of the interview,
            0 if they are known to have survived through month 60, or
            None if they are ineligible or if there is not enough information
            to assign a label.
        """

        age, months = event.ridageyr, event.permth_int
        if (
            age is None
            or not isfinite(age)
            or age < min_age
            or event.eligstat != 1
            or months is None
            or not isfinite(months)
            or months < 0
        ):
            return None
        if event.mortstat == 1:
            return int(months <= 60)
        if event.mortstat == 0 and months >= 60:
            return 0
        return None

    @staticmethod
    def not_worn_mask(
        counts: npt.NDArray[np.float64], valid: npt.NDArray[np.bool_]
    ) -> npt.NDArray[np.bool_]:
        """Flag the minutes when the accelerometer was likely not worn.

        Uses a Choi-style rule to identify sustained periods of little or no
        activity. Invalid minutes are not flagged and break these periods.

        Args:
            counts: Activity counts in chronological order, one entry per minute.
            valid: Boolean mask of observed usable minutes.

        Returns:
            Boolean non-wear mask with one entry per input minute.
        """

        not_worn = np.zeros(counts.size, dtype=bool)
        breaks = np.concatenate(
            ([-1], np.flatnonzero(~valid | (counts > 100)), [counts.size]),
            dtype=np.intp,
        )

        for left, right in pairwise(map(int, breaks)):
            start = left + 1
            if right - start < 90:
                continue

            spikes = np.flatnonzero(counts[start:right]) + start
            while right - start >= 90:
                first = int(spikes.searchsorted(start))
                # End the candidate window just before the third spike, or before the
                # second if it immediately follows the first.
                limit = min(first + 2, len(spikes))
                if first + 1 < len(spikes) and spikes[first + 1] == spikes[first] + 1:
                    limit = first + 1

                stop = int(spikes[limit]) if limit < len(spikes) else right
                included = spikes[first:limit]
                qualifies = stop - start >= 90

                if qualifies and included.size > 0:
                    quiet_before = included[0] - start
                    quiet_after = stop - included[-1] - 1
                    spikes_separated = (
                        included.size == 1 or included[1] - included[0] > 30
                    )
                    qualifies = (
                        quiet_before >= 30 and quiet_after >= 30 and spikes_separated
                    )

                if qualifies:
                    not_worn[start:stop] = True
                    start = stop
                else:
                    # Moving the start closer to the first spike only shortens the
                    # window, so retry after that spike.
                    start = int(spikes[first]) + 1
        return not_worn

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Build the fixed-length samples consumed by ``dataset.set_task``.

        Args:
            patient: Participant with one metadata event and a recording path.

        Returns:
            Fixed-length activity windows in which at least ``window_coverage``
            of the five-minute epochs meet the wear threshold. Returns an empty
            list if no window qualifies or no mortality label can be assigned.

        Raises:
            ValueError: When the number of participant metadata events does not equal 1.
        """
        events = cast(list[Event], patient.get_events("participants", return_df=False))
        if len(events) != 1:
            raise ValueError(
                f"NHANES participant {patient.patient_id} must have one "
                "participant event"
            )

        event = events[0]
        target = self.label(event, min_age=self.min_age)
        if target is None:
            return []

        minutes = pd.read_parquet(
            event.activity_file,
            columns=[
                "PAXN",
                "PAXDAY",
                "PAXHOUR",
                "PAXMINUT",
                "PAXINTEN",
                "PAXSTAT",
                "PAXCAL",
            ],
        )
        epochs = self.build_epochs(minutes, patient.patient_id)
        if epochs is None:
            return []

        metadata = {
            "patient_id": patient.patient_id,
            "mortality_60m": target,
            **self.baseline_features(event),
        }
        samples = []
        for start in range(0, len(epochs.wear_mask) - self.seq_len + 1, self.stride):
            window = slice(start, start + self.seq_len)
            if epochs.wear_mask[window].mean() >= self.window_coverage:
                samples.append(
                    {
                        **metadata,
                        "window_start": start,
                        "intensity": epochs.intensity[window]
                        .astype(np.float32)
                        .tolist(),
                        "hour": epochs.hour[window].tolist(),
                        "day": epochs.day[window].tolist(),
                        "wear_mask": epochs.wear_mask[window].tolist(),
                    }
                )
        return samples

    def build_epochs(
        self, df_minutes: pd.DataFrame, patient_id: str
    ) -> _ActivityEpochs | None:
        """Summarize minute-by-minute accelerometer readings into five-minute blocks.

        Args:
            df_minutes: Readings ordered by minute index (PAXN).
            patient_id: Participant identifier for validation errors.

        Returns:
            Activity, clock indices, and wear mask. Returns None if there
            are no readings or if the recording spans fewer than ``seq_len``
            five-minute epochs.

        Raises:
            ValueError: If an observed time field is not a valid integer index.
        """

        if df_minutes.empty:
            return None

        first = df_minutes.iloc[0]
        time_bounds = (("PAXDAY", 1, 7), ("PAXHOUR", 0, 23), ("PAXMINUT", 0, 59))
        for field, lower, upper in time_bounds:
            values = cast(pd.Series, df_minutes[field])
            if not values.between(lower, upper).all() or values.mod(1).ne(0).any():
                raise ValueError(f"NHANES participant {patient_id} has invalid {field}")

        # The NHANES loader writes PAXN as int32 in ascending order.
        last_minute = int(cast(np.int32, df_minutes["PAXN"].iat[-1]))
        # Keep missing PAXN entries in the grid, including the unobserved positions
        # in a partial final epoch.
        epoch_count = (last_minute + 4) // 5
        if epoch_count < self.seq_len:
            return None

        grid = df_minutes.set_index("PAXN").reindex(range(1, 5 * epoch_count + 1))
        counts = grid["PAXINTEN"].to_numpy(dtype=float, na_value=np.nan)
        valid = (grid["PAXSTAT"].eq(1) & grid["PAXINTEN"].between(0, 32767)).to_numpy(
            dtype=bool
        )
        if self.require_calibration:
            valid &= grid["PAXCAL"].eq(1).to_numpy(dtype=bool)

        worn = valid & ~self.not_worn_mask(counts, valid)
        wear_minutes = worn.reshape(-1, 5).sum(axis=1)
        intensity = np.where(worn, counts, 0).reshape(-1, 5).sum(axis=1) / np.maximum(
            wear_minutes, 1
        )
        wear_mask = wear_minutes / 5 >= self.epoch_coverage

        # Anchor the clock to the first observed timestamp, then use PAXN to locate each
        # epoch, including any gaps before the first observation.
        recording_start_minute = (
            int(first.PAXHOUR) * 60 + int(first.PAXMINUT) - (int(first.PAXN) - 1)
        )
        epoch_minutes = recording_start_minute + 5 * np.arange(
            epoch_count, dtype=np.intp
        )
        hour = epoch_minutes // 60 % 24
        day = (int(first.PAXDAY) - 1 + epoch_minutes // 1440) % 7
        return _ActivityEpochs(intensity, hour, day, wear_mask)

    def baseline_features(self, event: Event) -> dict[str, list[float] | list[int]]:
        """Extract baseline covariates shared across a participant's windows.

        Args:
            event: Participant metadata event. Missing numeric covariates stay NaN.

        Returns:
            The numeric and categorical inputs configured for this task.
        """

        if self.features == "wearable":
            return {}

        numeric: list[float] = [event.ridageyr]
        if self.features == "routine":
            # Missing values stay missing until the training partition fits its
            # processors. Zero is reserved for missing category codes.
            numeric.extend(
                x if x is not None and isfinite(x) else float("nan")
                for x in (event.bmxbmi, event.bmxwaist)
            )

            for field in ("bpxsy", "bpxdi"):
                readings = [
                    cast(float | None, event.attr_dict[f"{field}{i}"])
                    for i in range(1, 5)
                ]
                values = [
                    value for value in readings if value is not None and isfinite(value)
                ]
                numeric.append(float(np.mean(values)) if values else float("nan"))

            sex = event.riagendr if event.riagendr in (1, 2) else 0
            income = event.indhhinc
            return {
                "baseline_numeric": numeric,
                "baseline_categorical": [
                    int(sex),
                    int(income) if income is not None and 1 <= income <= 13 else 0,
                ],
            }

        return {"baseline_numeric": numeric}
