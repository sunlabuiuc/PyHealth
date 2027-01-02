"""Prediction of intraoperative hypotension from VitalDB waveforms.

Contributor: Md Ahsan Karim.
Reference: Lee et al., "Deep learning models for the prediction of
intraoperative hypotension", British Journal of Anaesthesia 126(4):808-817
(2021), https://doi.org/10.1016/j.bja.2020.12.035.
Data: https://physionet.org/content/vitaldb/1.0.0/.

The hypotension threshold (MAP < 65 mmHg) follows the paper. The sampling of
windows deliberately does not: see ``IntraoperativeHypotensionPrediction``.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from fractions import Fraction
from typing import Any, ClassVar

import numpy as np

from pyhealth.data import Patient

from .base_task import BaseTask

logger = logging.getLogger(__name__)

# The release de-identifies its recording times by moving every case to
# 2100-01-01 00:00 UTC, so the absolute times in a .vital file carry no date.
# This is an assumption about the data, not something the format records: a
# wrong origin shifts the MAP times away from ``opstart`` and ``opend``, which
# come from the clinical table, and the case then yields no usable window.
CASE_START = 4102444800.0


def find_hypotensive_events(
    times: np.ndarray,
    map_values: np.ndarray,
    threshold: float = 65.0,
    min_duration: float = 60.0,
    max_gap: float = 10.0,
) -> list[tuple[float, float]]:
    """Finds sustained periods of low mean arterial pressure (MAP).

    An event is a run of consecutive readings below ``threshold`` whose first
    and last readings are at least ``min_duration`` seconds apart. A reading at
    or above the threshold, or more than ``max_gap`` seconds without a reading,
    ends the run.

    Args:
        times: Increasing times of the MAP readings, in seconds.
        map_values: MAP readings in mmHg, without missing values.
        threshold: MAP below this value counts as low.
        min_duration: Shortest event, in seconds.
        max_gap: Longest time between two readings of one event, in seconds.

    Returns:
        list[tuple[float, float]]: Start and end time of each event.

    Examples:
        >>> t = np.arange(0, 100, 10.0)
        >>> mbp = np.array([80, 80, 60, 60, 60, 60, 80, 60, 80, 80])
        >>> [(float(a), float(b))
        ...  for a, b in find_hypotensive_events(t, mbp, min_duration=30)]
        [(20.0, 50.0)]
    """
    if len(times) == 0:
        return []
    low = map_values < threshold
    breaks = np.flatnonzero((np.diff(times) > max_gap) | (low[1:] != low[:-1])) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [len(times)]]) - 1
    return [
        (times[s], times[e])
        for s, e in zip(starts, ends)
        if low[s] and times[e] - times[s] >= min_duration
    ]


def _seconds(value: Any) -> float | None:
    """Returns ``value`` as a number of seconds, or None if it is unusable.

    A missing cell of the clinical table arrives as None, and a few cases carry
    a non-finite operation time, so a caller cannot assume a usable number.
    """
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if np.isfinite(out) else None


class IntraoperativeHypotensionPrediction(BaseTask):
    """Predicts whether hypotension starts within the next few minutes.

    A window of one or more waveforms ending at time ``t`` is labeled 1 if a
    hypotensive event (MAP below ``threshold`` for at least ``min_duration``
    seconds) starts in ``(t, t + horizon]``, and 0 otherwise. By default the
    input is the photoplethysmogram, which is recorded non-invasively, while
    the label comes from the invasive arterial pressure. Cases without an
    arterial line have no label and give no samples.

    Windows end before ``opend``, but the horizon may pass it: an event that
    starts up to ``horizon`` seconds after the operation still counts.

    Windows are taken every ``stride`` seconds between the start and end of
    surgery, whatever happens next. Earlier work often leaves out the
    windows followed by a MAP between 65 and 75 mmHg, or takes negatives only
    from stable periods. That makes the current MAP look more predictive than
    it is (Enevoldsen and Vistisen, Anesthesiology 2022,
    https://doi.org/10.1097/ALN.0000000000004320). Here a window is skipped only
    for these reasons:

    - the last MAP reading is already below ``threshold``, or is older than
      ``max_gap`` seconds;
    - more than ``1 - min_coverage`` of a waveform in the window is missing;
    - a waveform is constant (disconnected sensor);
    - more than ``1 - min_map_coverage`` of the horizon's time is not covered by
      MAP readings. Gaps of up to ``max_gap`` seconds between readings count as
      covered; longer gaps do not.

    The first three use only what is known at ``t``. The last one does not: it
    reads the MAP after ``t``, which is what the label is made from. Readings
    go missing when the arterial line is flushed or disturbed, which can happen
    during an event, so this rule may drop positive windows more often than
    negative ones. Set ``min_map_coverage`` to 0 to turn it off. Every window
    with a usable input is then kept, but an event hidden by missing MAP is
    labeled 0.

    Each sample also has ``current_map``, the last MAP reading at ``t``. It is
    not a model input. Use it to score the baseline that a model has to beat:
    predicting hypotension from the current MAP alone.

    Each sample contains:

    - ``signal``: ``float32`` array of shape
      ``(window * target_fs, len(signal_tracks))``, in the tracks' own units
    - ``label``: 1 if hypotension starts within the horizon, else 0
    - ``current_map``: last MAP reading before the end of the window, in mmHg
    - ``patient_id`` / ``case_id``: subject and case
    - ``prediction_time``: end of the window, in seconds from the case start

    Args:
        signal_tracks: Waveform tracks used as input. Defaults to the
            photoplethysmogram, ``("SNUADC/PLETH",)``.
        map_track: Numeric MAP track that defines the label.
        window: Length of the input window, in seconds.
        stride: Time between consecutive windows, in seconds.
        horizon: How far ahead to look for an event, in seconds.
        target_fs: Sampling frequency of the input after resampling, in Hz.
        threshold: MAP below this value (mmHg) counts as hypotension.
        min_duration: Shortest hypotensive event, in seconds.
        map_range: Plausible MAP values in mmHg. Readings outside are treated
            as missing; flushing the arterial line, for example, gives values
            near 300, and zeroing it gives negative ones.
        max_gap: Longest time a MAP reading stays valid, in seconds.
        min_coverage: Fraction of each waveform window that must be present.
        min_map_coverage: Fraction of the horizon's time that MAP readings
            must cover, where gaps of up to ``max_gap`` seconds count as
            covered. This looks after ``t``; 0 turns it off. See above.

    Raises:
        ValueError: If a duration or frequency is not positive, no signal track
            is given, ``min_coverage`` is not in ``(0, 1]``, or
            ``min_map_coverage`` is not in ``[0, 1]``.

    Examples:
        >>> from pyhealth.datasets import VitalDBDataset  # doctest: +SKIP
        >>> from pyhealth.tasks import (  # doctest: +SKIP
        ...     IntraoperativeHypotensionPrediction,
        ... )
        >>> ds = VitalDBDataset(root="/data/vitaldb/1.0.0")  # doctest: +SKIP
        >>> task = IntraoperativeHypotensionPrediction(horizon=600)
        >>> samples = ds.set_task(task)  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([3000, 1])
    """

    task_name: str = "IntraoperativeHypotensionPrediction"
    input_schema: ClassVar[dict[str, str]] = {"signal": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        signal_tracks: Sequence[str] = ("SNUADC/PLETH",),
        map_track: str = "Solar8000/ART_MBP",
        window: float = 30.0,
        stride: float = 60.0,
        horizon: float = 300.0,
        target_fs: float = 100.0,
        threshold: float = 65.0,
        min_duration: float = 60.0,
        map_range: tuple[float, float] = (20.0, 200.0),
        max_gap: float = 10.0,
        min_coverage: float = 0.9,
        min_map_coverage: float = 0.9,
    ) -> None:
        if isinstance(signal_tracks, str) or not signal_tracks:
            raise ValueError("signal_tracks must be a non-empty list of track names.")
        if min(window, stride, horizon, target_fs, min_duration, max_gap) <= 0:
            raise ValueError("Durations and target_fs must be positive.")
        if not 0 < min_coverage <= 1:
            raise ValueError("min_coverage must be in (0, 1].")
        if not 0 <= min_map_coverage <= 1:
            raise ValueError("min_map_coverage must be in [0, 1].")
        super().__init__()
        self.signal_tracks = list(signal_tracks)
        self.map_track = map_track
        self.window = float(window)
        self.stride = float(stride)
        self.horizon = float(horizon)
        self.target_fs = float(target_fs)
        self.threshold = float(threshold)
        self.min_duration = float(min_duration)
        self.map_range = tuple(map_range)
        self.max_gap = float(max_gap)
        self.min_coverage = float(min_coverage)
        self.min_map_coverage = float(min_map_coverage)

    def _read_map(self, recording: Any) -> tuple[np.ndarray, np.ndarray]:
        """Returns the times and values of the plausible MAP readings."""
        records = recording.trks[self.map_track].recs
        times = np.array([r["dt"] for r in records], dtype=float) - recording.dtstart
        values = np.array([r["val"] for r in records], dtype=float)
        low, high = self.map_range
        keep = (values >= low) & (values <= high)
        times, values = times[keep], values[keep]
        order = np.argsort(times, kind="stable")
        return times[order], values[order]

    def _cut_window(self, wave: np.ndarray, fs: float, end: float) -> np.ndarray | None:
        """Returns the resampled window ending at ``end``, or None if unusable."""
        from scipy.signal import resample_poly

        n_raw = round(self.window * fs)
        stop = round(end * fs)
        if stop < n_raw or stop > len(wave):
            return None
        raw = wave[stop - n_raw : stop]
        valid = np.isfinite(raw)
        if valid.mean() < self.min_coverage or np.ptp(raw[valid]) == 0:
            return None
        if not valid.all():
            index = np.arange(n_raw)
            raw = np.interp(index, index[valid], raw[valid])
        ratio = Fraction(self.target_fs / fs).limit_denominator(10_000)
        # "line" keeps the filter from ringing at the edges: these signals
        # have a large offset, and the default padding is zeros.
        out = resample_poly(raw, ratio.numerator, ratio.denominator, padtype="line")
        return out[: round(self.window * self.target_fs)].astype(np.float32)

    def _process_case(self, event: Any) -> list[dict[str, Any]]:
        """Returns the samples of one surgical case, without the patient ID."""
        try:
            from vitaldb import VitalFile
        except ImportError as exc:
            raise ImportError(
                "Reading VitalDB recordings requires the optional 'vitaldb' "
                "dependency. Install it with `pip install vitaldb`."
            ) from exc

        tracks = [*self.signal_tracks, self.map_track]
        try:
            recording = VitalFile(event["vital_file"], tracks)
        except Exception as exc:  # noqa: BLE001 - the parser's errors vary
            # One damaged download should not stop a run over thousands of
            # cases. A damaged file can reach the reader as an OSError,
            # EOFError or zlib.error, and the parser raises its own errors on
            # malformed headers, so anything it throws is treated as damage.
            # Truncation often raises nothing at all: the reader returns the
            # records it could read, and the checks below drop the windows it
            # cannot fill.
            logger.warning(
                f"Skipping unreadable recording {event['vital_file']}: {exc}"
            )
            return []
        # With only some tracks loaded, the reader sets dtstart to their first
        # sample. opstart and opend are relative to the start of the case.
        recording.dtstart = CASE_START
        if any(track not in recording.trks for track in tracks):
            return []
        times, values = self._read_map(recording)
        if len(times) == 0:
            return []
        onsets = np.array(
            [
                start
                for start, _ in find_hypotensive_events(
                    times, values, self.threshold, self.min_duration, self.max_gap
                )
            ]
        )
        # Seconds of valid MAP up to each reading; long gaps add nothing.
        gaps = np.diff(times, prepend=times[0])
        covered = np.cumsum(np.where(gaps <= self.max_gap, gaps, 0.0))

        waves = []
        for track in self.signal_tracks:
            fs = float(recording.trks[track].srate)
            waves.append((recording.to_numpy([track], 1 / fs)[:, 0], fs))

        samples = []
        op_start, op_end = _seconds(event["opstart"]), _seconds(event["opend"])
        if op_start is None or op_end is None:
            return []
        if not ((times >= op_start) & (times <= op_end)).any():
            # Expected now and then, but if every case does this, CASE_START
            # does not match the recordings.
            logger.warning(
                f"Skipping case {event['caseid']}: no MAP reading between "
                f"opstart and opend. If most cases are skipped, check that the "
                f"recordings start at CASE_START ({CASE_START})."
            )
            return []
        first_end = max(op_start, 0.0) + self.window
        for end in np.arange(first_end, op_end, self.stride):
            last = np.searchsorted(times, end, side="right") - 1
            if last < 0 or end - times[last] > self.max_gap:
                continue
            if values[last] < self.threshold:
                continue
            horizon_end = end + self.horizon
            seconds = np.diff(np.interp([end, horizon_end], times, covered))[0]
            if seconds < self.min_map_coverage * self.horizon:
                continue
            channels = [self._cut_window(wave, fs, end) for wave, fs in waves]
            if any(channel is None for channel in channels):
                continue
            samples.append(
                {
                    "case_id": str(event["caseid"]),
                    "prediction_time": float(end),
                    "current_map": float(values[last]),
                    "signal": np.stack(channels, axis=1),
                    "label": int(((onsets > end) & (onsets <= horizon_end)).any()),
                }
            )
        return samples

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Generates the samples of all operations of one subject.

        Args:
            patient: Patient with one ``cases`` event per operation.

        Returns:
            list[dict[str, Any]]: One sample per usable window. Cases whose
            recording is not downloaded, is unreadable, lacks one of the tracks, or
            has no operation start or end time, give none.

        Examples:
            >>> task = IntraoperativeHypotensionPrediction()
            >>> samples = task(patient)  # doctest: +SKIP
        """
        samples = []
        for event in patient.get_events(event_type="cases"):
            if event["vital_file"] is None:
                continue
            for sample in self._process_case(event):
                samples.append({"patient_id": patient.patient_id, **sample})
        return samples
