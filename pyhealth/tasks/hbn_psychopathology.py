"""Regression of psychopathology factors from HBN-EEG recordings.

Author: Axel Coiffard-Donaty
Paper: S. Y. Shirazi et al. "HBN-EEG: The FAIR implementation of the
    Healthy Brain Network (HBN) electroencephalography dataset". bioRxiv,
    2024. https://doi.org/10.1101/2024.10.03.615261
Description: Implements ``HBNPsychopathologyRegression``: fixed-length EEG
    windows of one BIDS task as input, one of the four psychopathology
    factors of the participant (p-factor, attention, internalizing,
    externalizing) as a continuous target, as in challenge 2 of the EEG
    Foundation Challenge 2025 (https://eeg2025.github.io/).
"""

import logging
import math
from typing import Any, ClassVar

import mne
import numpy as np

from .base_task import BaseTask

logger = logging.getLogger(__name__)

#: Targets the task accepts, the factor columns of ``participants.tsv``.
HBN_FACTORS: tuple[str, ...] = (
    "p_factor",
    "attention",
    "internalizing",
    "externalizing",
)


def read_hbn_recording(signal_file: str) -> tuple[np.ndarray, list[str], float]:
    """Read one HBN-EEG recording in microvolts.

    Args:
        signal_file: Path to a BDF or EDF recording.

    Returns:
        ``(data, ch_names, sfreq)``: data shaped ``(n_channels, n_samples)``
        in uV, the channel names and the sampling rate in Hz.

    Raises:
        ValueError: If the file is neither BDF nor EDF.

    Examples:
        >>> from pyhealth.tasks.hbn_psychopathology import read_hbn_recording
        >>> data, names, sfreq = read_hbn_recording("rest_eeg.bdf")  # doctest: +SKIP
        >>> data.shape, sfreq  # doctest: +SKIP
        ((129, 40347), 100.0)
    """
    suffix = str(signal_file).lower().rsplit(".", 1)[-1]
    readers = {"bdf": mne.io.read_raw_bdf, "edf": mne.io.read_raw_edf}
    if suffix not in readers:
        raise ValueError(f"Expected a .bdf or .edf file, got {signal_file}.")
    raw = readers[suffix](signal_file, preload=True, verbose="error")
    data = raw.get_data(units="uV")
    names = list(raw.ch_names)
    sfreq = float(raw.info["sfreq"])
    raw.close()
    return data, names, sfreq


def _parse_factor(value: Any) -> float | None:
    """Read a factor as written in ``participants.tsv``.

    Returns:
        The value as a float, or None when it is missing (``n/a``, empty)
        or not finite.
    """
    if value is None:
        return None
    try:
        number = float(str(value).strip())
    except ValueError:
        return None
    return number if math.isfinite(number) else None


class HBNPsychopathologyRegression(BaseTask):
    """Predict a psychopathology factor from windows of HBN-EEG.

    Works with :class:`~pyhealth.datasets.HBNEEGDataset`.

    For each recording of ``bids_task`` (all runs), the task reads the
    signal in microvolts, cuts it into consecutive non-overlapping windows
    of ``window_sec`` seconds from its start (the incomplete last window is
    dropped), and gives each window the participant's ``target`` factor.
    No filtering or re-referencing is applied: the 100 Hz releases are
    already filtered to 0.5-50 Hz. Every window of a participant shares the
    same target, so split by patient (for example with
    :class:`~pyhealth.datasets.PatientSplit`) to avoid leakage between
    training and test.

    Skipped, with a count logged once per patient:

    - recordings of a participant whose ``target`` is missing (``n/a``);
    - recordings whose ``availability`` is not in ``allowed_availability``,
      when it is given;
    - recordings shorter than one window, or that cannot be read (with a
      warning naming the file).

    Each sample contains:

    - ``"signal"``: float32 array ``(n_channels, window_sec * sfreq)``,
      129 channels for the 100 Hz releases;
    - ``"score"``: the factor, float;
    - ``"patient_id"``, ``"release"``, ``"record_id"`` (the file name),
      ``"window_index"``, ``"age"`` (float, NaN when unknown) and
      ``"sex"``, as context; they are not model inputs.

    Args:
        target: Factor to predict, one of ``p_factor``, ``attention``,
            ``internalizing`` or ``externalizing``. Default is
            ``"p_factor"``.
        bids_task: BIDS task to use, for example ``"RestingState"`` (the
            default), ``"DespicableMe"`` or ``"contrastChangeDetection"``.
        window_sec: Window length in seconds. Default is 2.
        max_windows_per_recording: Keep at most this many windows of each
            recording, the first ones. Default is None (all).
        allowed_availability: Keep only recordings whose ``availability``
            in ``participants.tsv`` is in this collection, for example
            ``("available",)``. Default is None (every recording on disk).

    Raises:
        ValueError: If ``target`` is not a known factor, ``window_sec`` is
            not positive or ``max_windows_per_recording`` is below 1.

    Examples:
        >>> from pyhealth.tasks import HBNPsychopathologyRegression
        >>> task = HBNPsychopathologyRegression(target="externalizing")
        >>> task.output_schema
        {'score': 'regression'}
        >>> from pyhealth.datasets import HBNEEGDataset
        >>> dataset = HBNEEGDataset(root="/data/hbn")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "HBNPsychopathologyRegression"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"score": "regression"}

    def __init__(
        self,
        target: str = "p_factor",
        bids_task: str = "RestingState",
        window_sec: float = 2.0,
        max_windows_per_recording: int | None = None,
        allowed_availability: tuple[str, ...] | None = None,
    ) -> None:
        if target not in HBN_FACTORS:
            raise ValueError(f"target must be one of {HBN_FACTORS}, got {target!r}.")
        if window_sec <= 0:
            raise ValueError(f"window_sec must be positive, got {window_sec}.")
        if max_windows_per_recording is not None and max_windows_per_recording < 1:
            raise ValueError(
                "max_windows_per_recording must be at least 1, got "
                f"{max_windows_per_recording}."
            )
        self.target = target
        self.bids_task = bids_task
        self.window_sec = float(window_sec)
        self.max_windows_per_recording = max_windows_per_recording
        self.allowed_availability = (
            None if allowed_availability is None else tuple(allowed_availability)
        )
        # The cache key of set_task includes these attributes, so each setting
        # gets its own cached samples.
        super().__init__()

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build the windows of one participant.

        Args:
            patient: A patient of :class:`~pyhealth.datasets.HBNEEGDataset`.

        Returns:
            One sample per window, in recording then time order.
        """
        samples: list[dict[str, Any]] = []
        skipped = {"no target": 0, "availability": 0, "too short": 0}
        events = [
            e
            for e in patient.get_events(event_type="recordings")
            if str(e.bids_task) == self.bids_task
        ]
        for event in sorted(events, key=lambda e: str(e.signal_file)):
            score = _parse_factor(getattr(event, self.target, None))
            if score is None:
                skipped["no target"] += 1
                continue
            if (
                self.allowed_availability is not None
                and str(event.availability) not in self.allowed_availability
            ):
                skipped["availability"] += 1
                continue
            try:
                data, _, sfreq = read_hbn_recording(str(event.signal_file))
            except (OSError, ValueError) as error:
                logger.warning("Skipping %s: %s", event.signal_file, error)
                continue
            # At least one sample, so that a very short window cannot divide by 0.
            window = max(1, round(self.window_sec * sfreq))
            n_windows = data.shape[1] // window
            if self.max_windows_per_recording is not None:
                n_windows = min(n_windows, self.max_windows_per_recording)
            if n_windows == 0:
                skipped["too short"] += 1
                continue
            age = _parse_factor(getattr(event, "age", None))
            for index in range(n_windows):
                segment = data[:, index * window : (index + 1) * window]
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "release": str(event.release),
                        "record_id": str(event.signal_file)
                        .replace("\\", "/")
                        .rsplit("/", 1)[-1],
                        "window_index": index,
                        "age": float("nan") if age is None else age,
                        "sex": str(event.sex),
                        "signal": segment.astype(np.float32),
                        "score": score,
                    }
                )
        if any(skipped.values()):
            logger.info(
                "%s: skipped %s %s recordings.",
                patient.patient_id,
                {k: v for k, v in skipped.items() if v},
                self.bids_task,
            )
        return samples
