"""Regression of the response time in the HBN-EEG contrast change detection task.

Author: Axel Coiffard-Donaty
Paper: S. Y. Shirazi et al. "HBN-EEG: The FAIR implementation of the
    Healthy Brain Network (HBN) electroencephalography dataset". bioRxiv,
    2024. https://doi.org/10.1101/2024.10.03.615261
Description: Implements ``HBNResponseTimeRegression``: one EEG window per
    trial of the contrast change detection task, anchored on the target
    stimulus, as input, and the response time of that trial (button press
    minus target onset, in seconds) as a continuous target, as in challenge 1
    of the EEG Foundation Challenge 2025 (https://eeg2025.github.io/).
"""

import csv
import logging
import math
from itertools import pairwise
from pathlib import Path
from typing import Any, ClassVar

import numpy as np

from .base_task import BaseTask

# The public HBN-EEG reader, documented with HBNPsychopathologyRegression, is
# reused so that both HBN tasks read recordings the same way (microvolts).
from .hbn_psychopathology import read_hbn_recording

logger = logging.getLogger(__name__)

#: BIDS task name of the contrast change detection paradigm.
CCD_BIDS_TASK = "contrastChangeDetection"

_TRIAL_START = "contrastTrial_start"
_TARGETS = ("left_target", "right_target")
_PRESSES = ("left_buttonPress", "right_buttonPress")
_END = "end_experiment"


def _parse_number(value: Any) -> float | None:
    """Read a number as written in ``participants.tsv``.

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


def events_file_for(signal_file: str | Path) -> Path:
    """Path of the BIDS ``*_events.tsv`` that sits next to a recording.

    Args:
        signal_file: Path to a ``*_eeg.bdf`` or ``*_eeg.edf`` recording.

    Returns:
        The same path with ``_eeg.<ext>`` replaced by ``_events.tsv``.

    Raises:
        ValueError: If the name does not end with ``_eeg.bdf`` or
            ``_eeg.edf``.

    Examples:
        >>> from pyhealth.tasks.hbn_response_time import events_file_for
        >>> events_file_for("sub-X_task-contrastChangeDetection_run-1_eeg.bdf").name
        'sub-X_task-contrastChangeDetection_run-1_events.tsv'
    """
    path = Path(signal_file)
    for suffix in ("_eeg.bdf", "_eeg.edf"):
        if path.name.lower().endswith(suffix):
            return path.with_name(path.name[: -len(suffix)] + "_events.tsv")
    raise ValueError(f"Expected a *_eeg.bdf or *_eeg.edf file, got {signal_file}.")


def read_ccd_trials(events_file: str | Path) -> list[dict[str, Any]]:
    """Build the trial table of one contrast change detection recording.

    The rule is the one of ``build_trial_table`` in EEGDash
    (``eegdash/hbn/windows.py``), which the challenge 1 starter kit uses, so
    that the targets match the challenge:

    - the rows are sorted by ``onset`` (stable sort);
    - a trial runs from one ``contrastTrial_start`` to the next one. The
      last trial ends at ``end_experiment`` when that event comes after it;
      otherwise it has no end and is dropped;
    - the stimulus is the first ``left_target`` or ``right_target`` of the
      trial;
    - the response is the first ``left_buttonPress`` or
      ``right_buttonPress`` at or after the stimulus and before the next
      trial (from the trial start when there is no stimulus). A press that
      comes after the next ``contrastTrial_start`` belongs to that next
      trial, where it precedes the stimulus and is ignored;
    - ``correct`` is True for ``feedback == "smiley_face"``, False for
      ``"sad_face"`` (the other hand), None otherwise.

    Args:
        events_file: Path to a BIDS ``*_events.tsv`` with at least the
            ``onset`` and ``value`` columns.

    Returns:
        One dict per trial, in time order, with ``trial_start``,
        ``trial_stop``, ``stimulus_onset`` and ``response_onset`` (seconds,
        None when absent), ``response_time`` (response minus stimulus, None
        unless both exist), ``response_type`` (the button value or None) and
        ``correct``.

    Raises:
        ValueError: If the file lacks the ``onset`` or ``value`` column, or
            an onset is not a number.

    Examples:
        >>> from pyhealth.tasks.hbn_response_time import read_ccd_trials
        >>> trials = read_ccd_trials("run-1_events.tsv")  # doctest: +SKIP
        >>> trials[0]["response_time"]  # doctest: +SKIP
        2.13
    """
    with open(events_file, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if rows and not {"onset", "value"} <= set(rows[0]):
        raise ValueError(
            f"{events_file} needs onset and value columns; it has {list(rows[0])}."
        )
    events = []
    for row in rows:
        try:
            onset = float(row["onset"])
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{events_file}: onset {row['onset']!r} is not a number."
            ) from error
        if not math.isfinite(onset):
            raise ValueError(f"{events_file}: onset {row['onset']!r} is not finite.")
        events.append((onset, str(row["value"]).strip(), row.get("feedback")))
    # Python's sort is stable, as the mergesort used by EEGDash.
    events.sort(key=lambda event: event[0])

    starts = [onset for onset, value, _ in events if value == _TRIAL_START]
    ends = [onset for onset, value, _ in events if value == _END]
    bounds = list(pairwise(starts))
    if starts and ends and ends[-1] > starts[-1]:
        bounds.append((starts[-1], ends[-1]))

    trials = []
    for start, stop in bounds:
        stimulus = next(
            (o for o, v, _ in events if v in _TARGETS and start <= o < stop), None
        )
        since = start if stimulus is None else stimulus
        response = next(
            ((o, v, f) for o, v, f in events if v in _PRESSES and since <= o < stop),
            None,
        )
        feedback = None if response is None else response[2]
        trials.append(
            {
                "trial_start": start,
                "trial_stop": stop,
                "stimulus_onset": stimulus,
                "response_onset": None if response is None else response[0],
                "response_time": (
                    None
                    if stimulus is None or response is None
                    else response[0] - stimulus
                ),
                "response_type": None if response is None else response[1],
                "correct": {"smiley_face": True, "sad_face": False}.get(
                    str(feedback).strip()
                ),
            }
        )
    return trials


class HBNResponseTimeRegression(BaseTask):
    """Predict the response time of a contrast change detection trial.

    Works with :class:`~pyhealth.datasets.HBNEEGDataset`; download the
    recordings with ``download_tasks=("contrastChangeDetection",)``, which
    also fetches the ``*_events.tsv`` files this task reads.

    For each ``contrastChangeDetection`` recording (all runs), the task
    builds the trial table with :func:`read_ccd_trials`, keeps the trials
    that have both a target stimulus and a button press, and cuts one window
    per trial: from ``window_offset_sec`` after the stimulus, ``window_sec``
    long, rounded to the nearest sample. The defaults (0.5 s after the
    stimulus, 2 s long, no other filter) are those of the challenge 1 starter
    kit, so with them the targets and windows follow the challenge. The
    signal is read in microvolts, without filtering or re-referencing: the
    100 Hz releases are already filtered to 0.5-50 Hz.

    Observed in the 60 ``events.tsv`` files of mini release 1 (20
    participants, 3 runs): 1,513 trials with a stimulus and a response,
    median response time 1.62 s, maximum 2.40 s, and 17 responses under
    0.2 s, 12 of them with ``smiley_face`` feedback; the feedback does not
    flag anticipations, hence ``min_response_time``. With the default window,
    a response under 0.5 s falls before the window starts.

    Skipped, with counts logged once per patient:

    - recordings whose ``availability`` is not in ``allowed_availability``,
      when it is given;
    - recordings without an events file, or whose events file or signal
      cannot be read (with a warning naming the file);
    - trials without a stimulus, without a response, without
      ``smiley_face`` feedback when ``correct_only`` is True, faster than
      ``min_response_time``, or whose window does not fit in the recording.

    Each sample contains:

    - ``"signal"``: float32 array ``(n_channels, window_sec * sfreq)``,
      129 channels and 200 samples for the 100 Hz releases with the
      defaults;
    - ``"response_time"``: seconds from the stimulus to the press, float;
    - ``"patient_id"``, ``"release"``, ``"record_id"`` (the file name),
      ``"trial_index"`` (position in the trial table),
      ``"stimulus_onset"`` (seconds), ``"correct"`` (1.0, 0.0, or NaN when
      the feedback is neither ``smiley_face`` nor ``sad_face``), ``"age"``
      (float, NaN when unknown) and ``"sex"``, as context; they are not
      model inputs.

    Trials of one participant are correlated, so split by patient (for
    example with :class:`~pyhealth.datasets.PatientSplit`).

    Args:
        window_offset_sec: Start of the window, in seconds after the
            stimulus; may be negative. Default is 0.5.
        window_sec: Window length in seconds. Default is 2.
        min_response_time: Drop trials whose response time is below this
            many seconds. Default is None (keep all, as the challenge).
        correct_only: Keep only trials whose feedback is ``smiley_face``
            (answered with the correct hand). Trials with ``sad_face`` and
            trials whose feedback is neither of the two are dropped. Default
            is False (keep all, as the challenge).
        allowed_availability: Keep only recordings whose ``availability``
            in ``participants.tsv`` is in this collection, for example
            ``("available",)``. Default is None (every recording on disk).

    Raises:
        ValueError: If ``window_sec`` is not positive, ``window_offset_sec``
            is not finite or ``min_response_time`` is negative.

    Examples:
        >>> from pyhealth.tasks import HBNResponseTimeRegression
        >>> task = HBNResponseTimeRegression()
        >>> task.output_schema
        {'response_time': 'regression'}
        >>> from pyhealth.datasets import HBNEEGDataset
        >>> dataset = HBNEEGDataset(  # doctest: +SKIP
        ...     root="/data/hbn",
        ...     download=True,
        ...     download_tasks=("contrastChangeDetection",),
        ... )
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "HBNResponseTimeRegression"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"response_time": "regression"}

    def __init__(
        self,
        window_offset_sec: float = 0.5,
        window_sec: float = 2.0,
        min_response_time: float | None = None,
        correct_only: bool = False,
        allowed_availability: tuple[str, ...] | None = None,
    ) -> None:
        if not window_sec > 0:
            raise ValueError(f"window_sec must be positive, got {window_sec}.")
        if not math.isfinite(window_offset_sec):
            raise ValueError(
                f"window_offset_sec must be finite, got {window_offset_sec}."
            )
        if min_response_time is not None and not min_response_time >= 0:
            raise ValueError(
                "min_response_time must be None or at least 0, got "
                f"{min_response_time}."
            )
        self.window_offset_sec = float(window_offset_sec)
        self.window_sec = float(window_sec)
        self.min_response_time = (
            None if min_response_time is None else float(min_response_time)
        )
        self.correct_only = bool(correct_only)
        self.allowed_availability = (
            None if allowed_availability is None else tuple(allowed_availability)
        )
        # The cache key of set_task includes these attributes, so each setting
        # gets its own cached samples.
        super().__init__()

    def _keep(self, trial: dict[str, Any], skipped: dict[str, int]) -> bool:
        """Apply the trial filters, counting each reason in ``skipped``."""
        if trial["stimulus_onset"] is None:
            skipped["no stimulus"] += 1
            return False
        if trial["response_onset"] is None:
            skipped["no response"] += 1
            return False
        if self.correct_only and trial["correct"] is not True:
            skipped["not correct"] += 1
            return False
        if (
            self.min_response_time is not None
            and trial["response_time"] < self.min_response_time
        ):
            skipped["too fast"] += 1
            return False
        return True

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build the trial windows of one participant.

        Args:
            patient: A patient of :class:`~pyhealth.datasets.HBNEEGDataset`.

        Returns:
            One sample per kept trial, in recording then time order.
        """
        samples: list[dict[str, Any]] = []
        skipped = {
            "availability": 0,
            "no events file": 0,
            "unreadable": 0,
            "no stimulus": 0,
            "no response": 0,
            "not correct": 0,
            "too fast": 0,
            "outside recording": 0,
        }
        events = [
            e
            for e in patient.get_events(event_type="recordings")
            if str(e.bids_task) == CCD_BIDS_TASK
        ]
        for event in sorted(events, key=lambda e: str(e.signal_file)):
            if (
                self.allowed_availability is not None
                and str(event.availability) not in self.allowed_availability
            ):
                skipped["availability"] += 1
                continue
            signal_file = str(event.signal_file)
            try:
                events_file = events_file_for(signal_file)
            except ValueError as error:
                logger.warning("Skipping %s: %s", signal_file, error)
                skipped["unreadable"] += 1
                continue
            if not events_file.is_file():
                skipped["no events file"] += 1
                continue
            try:
                trials = read_ccd_trials(events_file)
            except (OSError, ValueError, csv.Error) as error:
                logger.warning("Skipping %s: %s", events_file, error)
                skipped["unreadable"] += 1
                continue
            kept = [(i, t) for i, t in enumerate(trials) if self._keep(t, skipped)]
            if not kept:
                continue
            try:
                data, _, sfreq = read_hbn_recording(signal_file)
            except (OSError, ValueError) as error:
                logger.warning("Skipping %s: %s", signal_file, error)
                skipped["unreadable"] += 1
                continue
            # At least one sample, so that a very short window is never empty.
            length = max(1, round(self.window_sec * sfreq))
            age = _parse_number(getattr(event, "age", None))
            record_id = signal_file.replace("\\", "/").rsplit("/", 1)[-1]
            for index, trial in kept:
                start = round(
                    (trial["stimulus_onset"] + self.window_offset_sec) * sfreq
                )
                if start < 0 or start + length > data.shape[1]:
                    skipped["outside recording"] += 1
                    continue
                correct = trial["correct"]
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "release": str(event.release),
                        "record_id": record_id,
                        "trial_index": index,
                        "stimulus_onset": float(trial["stimulus_onset"]),
                        "correct": float("nan") if correct is None else float(correct),
                        "age": float("nan") if age is None else age,
                        "sex": str(event.sex),
                        "signal": data[:, start : start + length].astype(np.float32),
                        "response_time": float(trial["response_time"]),
                    }
                )
        if any(skipped.values()):
            logger.info(
                "%s: skipped %s.",
                patient.patient_id,
                {k: v for k, v in skipped.items() if v},
            )
        return samples
