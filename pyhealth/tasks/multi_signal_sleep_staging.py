"""Multi-signal sleep staging on NSRR polysomnography (wav2sleep inputs).

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign
Paper: wav2sleep (Carter and Tarassenko, ML4H 2024), see References.
Description: Turns one night of an NSRR study (EDF signals plus the
    profusion or NSRR-harmonized XML annotations) into the inputs of
    :class:`~pyhealth.models.Wav2Sleep`: one ``(n_epochs, samples_per_epoch)``
    array per cardio-respiratory signal and one sleep stage per 30 s epoch.

References:
    - Carter, J. F. and Tarassenko, L. wav2sleep: A Unified Multi-Modal
      Approach to Sleep Stage Classification from Physiological Signals.
      ML4H 2024, PMLR 259:186-202.
      https://proceedings.mlr.press/v259/carter25a.html
    - Zhang, G.-Q. et al. The National Sleep Research Resource: towards a
      sleep data commons. JAMIA 25(10):1351-1358, 2018.
"""

import logging
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from scipy.signal import resample_poly

from .base_task import BaseTask

logger = logging.getLogger(__name__)

EPOCH_SECONDS = 30
"""Length of a scored sleep epoch in seconds."""

STAGE_CODES: dict[str, int] = {
    "Wake|0": 0,
    "Stage 1 sleep|1": 1,
    "Stage 2 sleep|2": 2,
    "Stage 3 sleep|3": 3,
    "Stage 4 sleep|4": 3,
    "REM sleep|5": 4,
}
"""NSRR stage concepts to AASM codes: W=0, N1=1, N2=2, N3=3, REM=4.

Rechtschaffen and Kales stages 3 and 4 are merged into N3. Other concepts
(``Unsure|Unsure``, movement) are left unscored.
"""

FOUR_CLASS: tuple[int, ...] = (0, 1, 1, 2, 3)
"""AASM code to the paper's four classes: wake, light (N1, N2), deep, REM."""


def read_edf_channels(
    path: str | Path, labels: list[str]
) -> dict[str, tuple[np.ndarray, float]]:
    """Reads some channels of an EDF file at their own sampling rates.

    Only the header and the requested channels are decoded, and each channel
    keeps its own rate (MNE would resample all channels to the highest one).

    Args:
        path: Path to the ``.edf`` file.
        labels: Channel labels to read. Labels not in the file are skipped.

    Returns:
        A dict mapping each found label to ``(signal, sampling_rate)``, the
        signal in physical units as a float64 array. A channel whose digital
        minimum equals its maximum is left out. If the header gives no record
        count (``-1``), it is worked out from the file size.

    Raises:
        ValueError: If the file is shorter than its header says.

    Examples:
        >>> signals = read_edf_channels("mesa-sleep-0001.edf", ["EKG", "Thor"])
        >>> ecg, rate = signals["EKG"]
    """
    with open(path, "rb") as f:
        header = f.read(256)
        header_bytes = int(header[184:192])
        n_records = int(header[236:244])
        record_seconds = float(header[244:252])
        n_signals = int(header[252:256])
        signal_header = f.read(n_signals * 256)

    def field(offset: int, width: int) -> list[str]:
        start = offset * n_signals
        return [
            signal_header[start + i * width : start + (i + 1) * width]
            .decode("latin-1")
            .strip()
            for i in range(n_signals)
        ]

    names = field(0, 16)
    phys_min = np.array(field(104, 8), dtype=float)
    phys_max = np.array(field(112, 8), dtype=float)
    dig_min = np.array(field(120, 8), dtype=float)
    dig_max = np.array(field(128, 8), dtype=float)
    samples = np.array(field(216, 8), dtype=int)

    record_len = int(samples.sum())
    n_samples = (Path(path).stat().st_size - header_bytes) // 2
    if n_records <= 0:
        n_records = n_samples // record_len
    if n_samples < n_records * record_len:
        raise ValueError(
            f"{path} has {n_samples} samples, but its header announces "
            f"{n_records * record_len}."
        )
    data = np.memmap(path, dtype="<i2", mode="r", offset=header_bytes)
    records = data[: n_records * record_len].reshape(n_records, record_len)
    starts = np.concatenate([[0], np.cumsum(samples)])

    out = {}
    for label in labels:
        if label not in names:
            continue
        i = names.index(label)
        if dig_max[i] == dig_min[i]:
            continue
        digital = records[:, starts[i] : starts[i + 1]].reshape(-1).astype(float)
        gain = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
        signal = (digital - dig_min[i]) * gain + phys_min[i]
        out[label] = (signal, samples[i] / record_seconds)
    return out


def read_nsrr_stages(path: str | Path, n_epochs: int) -> np.ndarray:
    """Reads the sleep stage of every epoch from an NSRR XML annotation file.

    Both NSRR formats are supported: the profusion files
    (``*-profusion.xml``, one ``<SleepStage>`` per epoch), which
    :class:`~pyhealth.datasets.NSRRSleepDataset` indexes, and the
    NSRR-harmonized files (``*-nsrr.xml``, one ``<ScoredEvent>`` per stage).

    Args:
        path: Path to the ``.xml`` file.
        n_epochs: Number of 30 s epochs in the recording.

    Returns:
        An int64 array of ``n_epochs`` AASM codes (see :data:`STAGE_CODES`),
        ``-1`` where an epoch is not scored.

    Raises:
        ValueError: If the file's ``<EpochLength>`` is not 30 s.

    Examples:
        >>> stages = read_nsrr_stages("mesa-sleep-0001-profusion.xml", 1200)
        >>> stages.shape
        (1200,)
    """
    root = ET.parse(path).getroot()
    length = root.findtext(".//EpochLength")
    if length and float(length) != EPOCH_SECONDS:
        raise ValueError(f"{path} uses {length} s epochs, not {EPOCH_SECONDS} s.")
    stages = np.full(n_epochs, -1, dtype=np.int64)
    profusion = [s.text for s in root.iter("SleepStage")]
    if profusion:
        codes = np.array([int(c) if c else -1 for c in profusion[:n_epochs]])
        mapping = np.array([0, 1, 2, 3, 3, 4])
        valid = (codes >= 0) & (codes < len(mapping))
        stages[: len(codes)] = np.where(valid, mapping[np.where(valid, codes, 0)], -1)
        return stages
    for event in root.iter("ScoredEvent"):
        concept = (event.findtext("EventConcept") or "").strip()
        if concept not in STAGE_CODES:
            continue
        start = float(event.findtext("Start") or 0.0)
        duration = float(event.findtext("Duration") or 0.0)
        first = round(start / EPOCH_SECONDS)
        last = round((start + duration) / EPOCH_SECONDS)
        stages[max(first, 0) : min(last, n_epochs)] = STAGE_CODES[concept]
    return stages


def _resample(signal: np.ndarray, rate: float, samples_per_epoch: int) -> np.ndarray:
    """Resamples a signal to ``samples_per_epoch`` samples per 30 s."""
    ratio = Fraction(samples_per_epoch, 1) / Fraction(rate * EPOCH_SECONDS)
    ratio = ratio.limit_denominator(1000)
    if ratio == 1:
        return signal
    return resample_poly(signal, ratio.numerator, ratio.denominator)


class MultiSignalSleepStaging(BaseTask):
    """Sleep staging of whole nights from cardio-respiratory signals.

    Works with :class:`~pyhealth.datasets.NSRRSleepDataset` (and any dataset
    whose events have ``signal_file`` and ``label_file`` attributes pointing
    to an EDF and an NSRR XML file). Each night becomes one sample, prepared
    as in the wav2sleep paper:

    - Each signal in ``signals`` is read from the EDF channel it maps to,
      resampled to ``samples_per_epoch[signal]`` samples per 30 s epoch
      (1024 for ECG and PPG, about 34 Hz; 256 for ABD and THX, about 8.5 Hz)
      and z-scored over the night.
    - The night is cut or padded to ``max_epochs`` epochs (1200, i.e. 10
      hours). Padded samples are 0 and padded epochs are labelled ``-1``.
    - A signal whose channel is missing or flat is all NaN, which
      :class:`~pyhealth.models.Wav2Sleep` treats as unavailable.
    - The label of each epoch is its stage in ``n_classes`` classes: 4
      (wake, light = N1 + N2, deep = N3, REM; the paper's) or 5 (W, N1, N2,
      N3, REM). Unscored epochs are ``-1``.

    Nights with no available signal, or with fewer than ``min_scored_epochs``
    scored epochs, are skipped.

    Attributes:
        task_name (str): ``"MultiSignalSleepStaging"``.
        input_schema (dict[str, str]): One ``"tensor"`` per signal, a
            ``(max_epochs, samples_per_epoch)`` float array.
        output_schema (dict[str, Any]):
            ``{"label": ("tensor", {"dtype": torch.long})}``, the
            ``(max_epochs,)`` stage of each epoch.

    Examples:
        >>> from pyhealth.datasets import NSRRSleepDataset
        >>> from pyhealth.tasks import MultiSignalSleepStaging
        >>> dataset = NSRRSleepDataset(root="/path/to/nsrr/mesa", cohort="mesa")
        >>> task = MultiSignalSleepStaging(signals=("ecg", "ppg"))
        >>> samples = dataset.set_task(task)
    """

    task_name: str = "MultiSignalSleepStaging"
    output_schema: ClassVar[dict[str, Any]] = {
        "label": ("tensor", {"dtype": torch.long})
    }

    MESA_CHANNELS: ClassVar[dict[str, str]] = {
        "ecg": "EKG",
        "ppg": "Pleth",
        "abd": "Abdo",
        "thx": "Thor",
    }
    """The EDF channel of each signal in MESA."""

    SAMPLES_PER_EPOCH: ClassVar[dict[str, int]] = {
        "ecg": 1024,
        "ppg": 1024,
        "abd": 256,
        "thx": 256,
    }
    """Samples per 30 s epoch of each signal, from the paper."""

    def __init__(
        self,
        signals: tuple[str, ...] = ("ecg", "ppg", "abd", "thx"),
        channels: Mapping[str, str] | None = None,
        samples_per_epoch: Mapping[str, int] | None = None,
        n_classes: int = 4,
        max_epochs: int = 1200,
        min_scored_epochs: int = 1,
    ):
        """Initializes the MultiSignalSleepStaging task.

        Args:
            signals: Signals to prepare, in order. Default is all four.
            channels: EDF channel label of each signal. Default is
                :attr:`MESA_CHANNELS`.
            samples_per_epoch: Samples per 30 s epoch of each signal, a power
                of two. Default is :attr:`SAMPLES_PER_EPOCH`.
            n_classes: 4 or 5 sleep stages. Default is 4.
            max_epochs: Epochs per night after cutting or padding. Default is
                1200 (10 hours).
            min_scored_epochs: Fewest scored epochs a night needs to be kept.
                Default is 1.

        Raises:
            ValueError: If an argument is invalid or a signal has no channel
                or rate.
        """
        if not signals:
            raise ValueError("signals must name at least one signal.")
        if n_classes not in (4, 5):
            raise ValueError(f"n_classes must be 4 or 5, got {n_classes}.")
        if max_epochs < 1:
            raise ValueError(f"max_epochs must be at least 1, got {max_epochs}.")
        self.signals = tuple(signals)
        self.channels = {**self.MESA_CHANNELS, **(channels or {})}
        self.samples_per_epoch = {
            **self.SAMPLES_PER_EPOCH,
            **(samples_per_epoch or {}),
        }
        for signal in self.signals:
            if signal not in self.channels:
                raise ValueError(f"No EDF channel given for signal '{signal}'.")
            if signal not in self.samples_per_epoch:
                raise ValueError(f"No samples_per_epoch given for signal '{signal}'.")
        self.n_classes = n_classes
        self.max_epochs = max_epochs
        if min_scored_epochs < 1:
            raise ValueError(
                f"min_scored_epochs must be at least 1, got {min_scored_epochs}."
            )
        self.min_scored_epochs = min_scored_epochs
        self.input_schema = {signal: "tensor" for signal in self.signals}
        super().__init__()

    def _labels(self, stages: np.ndarray) -> np.ndarray:
        """Maps AASM codes to the task's classes, keeping ``-1``."""
        if self.n_classes == 5:
            return stages
        mapping = np.array(FOUR_CLASS)
        return np.where(stages >= 0, mapping[np.clip(stages, 0, None)], -1)

    def _prepare_signal(
        self, signal: np.ndarray, rate: float, samples_per_epoch: int, n_epochs: int
    ) -> np.ndarray:
        """Resamples, z-scores and cuts or pads one signal of a night."""
        x = _resample(signal, rate, samples_per_epoch)[: n_epochs * samples_per_epoch]
        std = x.std()
        if not np.isfinite(std) or std < 1e-8:
            return np.full((self.max_epochs, samples_per_epoch), np.nan, np.float32)
        x = (x - x.mean()) / std
        out = np.zeros(self.max_epochs * samples_per_epoch, dtype=np.float32)
        kept = min(len(x), len(out))
        out[:kept] = x[:kept]
        return out.reshape(self.max_epochs, samples_per_epoch)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Prepares every night of a patient.

        Args:
            patient: A patient whose events have ``signal_file`` and
                ``label_file`` attributes.

        Nights whose EDF or XML file is missing, truncated or malformed are
        skipped with a warning, so one bad download doesn't stop the others.

        Returns:
            One sample per kept night, with ``patient_id``, ``record_id``, one
            ``(max_epochs, samples_per_epoch)`` float32 array per signal and
            ``label``, a ``(max_epochs,)`` int64 array.
        """
        samples = []
        for event in patient.get_events():
            wanted = [self.channels[s] for s in self.signals]
            try:
                channels = read_edf_channels(event.signal_file, wanted)
                if not channels:
                    logger.warning("%s has none of %s.", event.signal_file, wanted)
                    continue
                n_epochs = min(
                    int(len(x) / rate // EPOCH_SECONDS) for x, rate in channels.values()
                )
                stages = read_nsrr_stages(event.label_file, n_epochs)
            except (ValueError, OSError, ET.ParseError) as err:
                logger.warning("Skipping %s: %s", event.signal_file, err)
                continue
            if (stages[: self.max_epochs] >= 0).sum() < self.min_scored_epochs:
                logger.warning(
                    "%s has fewer than %d scored epochs.",
                    event.label_file,
                    self.min_scored_epochs,
                )
                continue
            label = np.full(self.max_epochs, -1, dtype=np.int64)
            kept = min(n_epochs, self.max_epochs)
            label[:kept] = self._labels(stages)[:kept]

            sample = {
                "patient_id": patient.patient_id,
                "record_id": Path(event.signal_file).stem,
                "label": label,
            }
            any_signal = False
            for signal in self.signals:
                n = self.samples_per_epoch[signal]
                channel = channels.get(self.channels[signal])
                if channel is None:
                    x = np.full((self.max_epochs, n), np.nan, np.float32)
                else:
                    x = self._prepare_signal(channel[0], channel[1], n, n_epochs)
                any_signal |= bool(np.isfinite(x).any())
                sample[signal] = x
            if any_signal:
                samples.append(sample)
            else:
                logger.warning("%s has no usable signal.", event.signal_file)
        return samples
