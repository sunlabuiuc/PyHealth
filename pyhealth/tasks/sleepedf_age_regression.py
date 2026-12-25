"""Age regression on Sleep-EDF: predict a subject's age from a 30-second two-channel EEG window.

Sleep EEG changes with age (less slow-wave sleep and spindle activity in older sleepers), so age is a label every night has. The task cuts
``num_windows`` windows evenly spaced between the first and last sleep epochs of each night; all windows of a subject carry the same age, so
patient-level splits keep a subject's nights and windows together.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np

from pyhealth.data import Patient

from .base_task import BaseTask

# Shared with SleepEDFForecasting on purpose, so both tasks read the same channels and agree on which epochs count as sleep.
from .signal_forecasting import _SLEEP_STAGES, SLEEPEDF_CHANNELS

__all__ = ["SleepEDFAgeRegression"]


def _sex_code(value: Any) -> int:
    """1 female, 2 male, 0 unknown, from the cassette sheet's numbers or the telemetry table's "F"/"M"."""
    text = str(value).strip().upper()
    if text in ("F", "M"):
        return 1 if text == "F" else 2
    try:
        return int(float(text))
    except ValueError:
        return 0


class SleepEDFAgeRegression(BaseTask):
    """Regress age in years from a 30-second Sleep-EDF EEG window.

    Works with :class:`~pyhealth.datasets.SleepEDFDataset`. Each sample has ``signal`` (``[channels, window * sampling rate]``, every channel
    z-scored with the mean and standard deviation of the night's sleep period), ``age`` (a z-scored regression label, in years before the
    processor's normalisation), ``sex`` (1 female, 2 male, 0 unknown) and ``record_id`` (subject and night).

    Args:
        channels: EEG channels to use.
        window_seconds: Window length in seconds.
        num_windows: Windows per night, evenly spaced over the sleep period.

    Examples:
        >>> SleepEDFAgeRegression.output_schema["age"][0]
        'regression'
    """

    task_name: str = "SleepEDFAgeRegression"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, Any]] = {"age": ("regression", {"normalization": "zscore"})}

    def __init__(self, channels: Sequence[str] = SLEEPEDF_CHANNELS, window_seconds: float = 30.0, num_windows: int = 20) -> None:
        super().__init__()
        if not channels:
            raise ValueError("channels must not be empty.")
        if window_seconds <= 0 or num_windows < 1:
            raise ValueError("window_seconds must be positive and num_windows at least 1.")
        self.channels = list(channels)
        self.window_seconds = float(window_seconds)
        self.num_windows = int(num_windows)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        import mne

        samples = []
        for event in patient.get_events():
            try:
                age = float(event.age)
            except (TypeError, ValueError):
                continue
            if not 0.0 < age < 120.0:
                continue
            raw = mne.io.read_raw_edf(event.signal_file, preload=False, verbose="error")
            missing = [c for c in self.channels if c not in raw.ch_names]
            if missing:
                raise ValueError(f"{event.signal_file} has no channel {missing}.")
            sfreq = float(raw.info["sfreq"])
            first, last = 0, raw.n_times
            if event.label_file:
                raw.set_annotations(mne.read_annotations(event.label_file), emit_warning=False)
                ann = raw.annotations
                sleep = [(o, o + d) for o, d, label in zip(ann.onset, ann.duration, ann.description) if label in _SLEEP_STAGES]
                if not sleep:
                    continue
                first = round((sleep[0][0] - raw.first_time) * sfreq)
                last = round((max(end for _, end in sleep) - raw.first_time) * sfreq)
            signal = np.asarray(raw.get_data(picks=self.channels, start=first, stop=last), dtype=np.float64)
            length = round(self.window_seconds * sfreq)
            if signal.shape[1] < length:
                continue
            mean = signal.mean(axis=1, keepdims=True)
            std = signal.std(axis=1, keepdims=True)
            std = np.where(std > 0, std, 1.0)
            starts = sorted({int(s) for s in np.linspace(0, signal.shape[1] - length, self.num_windows)})
            night = str(event.night)
            for start in starts:
                window = ((signal[:, start:start + length] - mean) / std).astype(np.float32)
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "record_id": f"{patient.patient_id}-{night}",
                        "night": night,
                        "signal": window,
                        "age": age,
                        "sex": _sex_code(event.sex),
                    }
                )
        return samples
