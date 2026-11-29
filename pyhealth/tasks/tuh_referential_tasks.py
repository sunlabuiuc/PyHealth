"""TUAB and TUEV tasks that keep the 23 referential EEG channels.

Author: Axel Coiffard-Donaty
Paper: W.-B. Jiang, L.-M. Zhao, B.-L. Lu. "Large Brain Model for Learning
    Generic Representations with Tremendous EEG Data in BCI". International
    Conference on Learning Representations (ICLR), 2024.
Paper link: https://openreview.net/forum?id=QzTpTRVtrP
Description: Variants of
    :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGAbnormalTUAB` and
    :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGEventsTUEV` whose ``signal``
    holds the 23 referential channels of the LaBraM preprocessing (``make_TUAB.py`` and
    ``make_TUEV.py`` in https://github.com/935963004/LaBraM, MIT License) instead of the
    16 bipolar channels of the BIOT preprocessing. Filtering, resampling, windowing and
    labels are those of the parent tasks, which already match the LaBraM scripts; only
    the montage step differs.
"""

import logging

import mne
import numpy as np

from .temple_university_EEG_tasks import EEGAbnormalTUAB, EEGEventsTUEV

logger = logging.getLogger(__name__)

# Electrodes kept by the LaBraM preprocessing (``chOrder_standard``), in its
# order. These names index the spatial embedding of
# :class:`~pyhealth.models.LaBraM`: pass this tuple as its ``ch_names``.
TUH_REFERENTIAL_CHANNELS: tuple[str, ...] = (
    "FP1", "FP2", "F3", "F4", "C3", "C4", "P3", "P4", "O1", "O2", "F7", "F8",
    "T3", "T4", "T5", "T6", "A1", "A2", "FZ", "CZ", "PZ", "T1", "T2",
)  # fmt: skip
# Names of those electrodes in the EDF files of the averaged-reference
# montage.
_EDF_CHANNELS: tuple[str, ...] = tuple(
    f"EEG {name}-REF" for name in TUH_REFERENTIAL_CHANNELS
)


def missing_referential_channels(ch_names: list[str]) -> list[str]:
    """List the referential channels a recording lacks.

    Args:
        ch_names: Channel names of an EDF recording.

    Returns:
        The ``EEG XX-REF`` names, among the 23 the tasks keep, that are not
        in ``ch_names``. Empty when the recording has them all.

    Examples:
        >>> missing_referential_channels(["EEG FP1-REF", "EEG FP2-REF"])[:2]
        ['EEG F3-REF', 'EEG F4-REF']
    """
    present = set(ch_names)
    return [name for name in _EDF_CHANNELS if name not in present]


def select_referential_channels(data: np.ndarray, ch_names: list[str]) -> np.ndarray:
    """Keep the 23 referential channels, in the LaBraM order.

    Args:
        data: Signals of shape ``(n_channels, n_samples)``.
        ch_names: Name of each row of ``data``.

    Returns:
        An array of shape ``(23, n_samples)`` whose rows follow
        :data:`~pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS`.

    Raises:
        KeyError: If a referential channel is missing; the message lists
            every missing name.

    Examples:
        >>> import numpy as np
        >>> names = [f"EEG {c}-REF" for c in reversed(TUH_REFERENTIAL_CHANNELS)]
        >>> data = np.arange(23.0)[:, None] * np.ones((1, 4))
        >>> select_referential_channels(data, names)[:3, 0]
        array([22., 21., 20.])
    """
    missing = missing_referential_channels(ch_names)
    if missing:
        raise KeyError(", ".join(missing))
    index = {name: row for row, name in enumerate(ch_names)}
    return data[[index[name] for name in _EDF_CHANNELS]]


class EEGAbnormalTUABReferential(EEGAbnormalTUAB):
    """Abnormal EEG detection on TUAB with 23 referential channels.

    Same task as :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGAbnormalTUAB`
    (bandpass 0.1-75 Hz, 50 Hz notch, 200 Hz, non-overlapping 10 s windows, signals in
    microvolts, label 0 = normal and 1 = abnormal), except that ``signal`` keeps the 23
    referential channels of
    :data:`~pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS` instead of
    building 16 bipolar ones. This is the input of the LaBraM fine-tuning on TUAB, and
    suits any model that takes electrode-level channels.

    Recordings that cannot be read, or that lack one of the 23 ``EEG
    XX-REF`` channels, are skipped with a warning.

    Each returned sample contains:
      - "signal": torch.FloatTensor, shape (23, 10 * resample_rate) for an
        integer rate.
      - "label": int (0 = normal, 1 = abnormal)
      - "patient_id", "signal_file", "split", "segment_id", "start_time",
        "end_time", as in the parent task.
      - "stft": only when ``compute_stft`` is True.

    Args:
        resample_rate: Rate of the signals in Hz. Default is 200.
        bandpass_filter: ``(low, high)`` in Hz. Default is ``(0.1, 75.0)``.
        notch_filter: Notch frequency in Hz. Default is 50.
        normalization: ``None``, ``"95th_percentile"`` or ``"div_by_100"``.
            Default is None: :class:`~pyhealth.models.LaBraM` divides by 100
            itself.
        compute_stft: Add the ``stft`` field of the parent task. Default is
            False: it is an input of TFM-Tokenizer, which expects the 16
            bipolar channels.

    Examples:
        >>> from pyhealth.datasets import TUABDataset
        >>> from pyhealth.models import LaBraM
        >>> from pyhealth.tasks import EEGAbnormalTUABReferential
        >>> from pyhealth.tasks.tuh_referential_tasks import (
        ...     TUH_REFERENTIAL_CHANNELS,
        ... )
        >>> task = EEGAbnormalTUABReferential()
        >>> dataset = TUABDataset(root="/path/to/tuab/edf")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([23, 2000])
        >>> model = LaBraM(samples, ch_names=TUH_REFERENTIAL_CHANNELS)  # doctest: +SKIP
    """

    task_name: str = "EEG_abnormal_referential"

    def __init__(
        self,
        resample_rate: float = 200,
        bandpass_filter: tuple[float, float] = (0.1, 75.0),
        notch_filter: float = 50.0,
        normalization: str | None = None,
        compute_stft: bool = False,
    ) -> None:
        super().__init__(
            resample_rate=resample_rate,
            bandpass_filter=bandpass_filter,
            notch_filter=notch_filter,
            normalization=normalization,
            compute_stft=compute_stft,
        )

    @staticmethod
    def read_and_process_edf(
        fileName: str,
        resample_rate: float = 200,
        bandpass_filter: tuple[float, float] = (0.1, 75.0),
        notch_filter: float = 50.0,
    ) -> tuple[np.ndarray, list[str]]:
        """Read a recording and require the 23 referential channels.

        The parent ``__call__`` skips, with a warning, a recording for which
        this method raises ``ValueError``; that is how a recording without
        the 23 channels is left out.

        Args:
            fileName: Path to the EDF recording.
            resample_rate: Target rate in Hz.
            bandpass_filter: ``(low, high)`` in Hz.
            notch_filter: Notch frequency in Hz.

        Returns:
            The signals in microvolts, of shape ``(n_channels, n_samples)``,
            and the channel names.

        Raises:
            ValueError: If a referential channel is missing.
        """
        raw_data, ch_name = EEGAbnormalTUAB.read_and_process_edf(
            fileName, resample_rate, bandpass_filter, notch_filter
        )
        missing = missing_referential_channels(ch_name)
        if missing:
            raise ValueError(
                f"it has no {', '.join(missing)} "
                f"{'channel' if len(missing) == 1 else 'channels'}, which the "
                "23-channel referential montage needs."
            )
        return raw_data, ch_name

    @staticmethod
    def convert_to_bipolar(raw_data: np.ndarray, ch_name: list[str]) -> np.ndarray:
        """Montage step of the parent task: keep the referential channels.

        The parent ``__call__`` builds its ``signal`` with this method. The
        name is the parent's; no bipolar derivation is computed here.

        Args:
            raw_data: Signals of shape ``(n_channels, n_samples)``.
            ch_name: Name of each row of ``raw_data``.

        Returns:
            An array of shape ``(23, n_samples)`` following
            :data:`~pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS`.
        """
        return select_referential_channels(raw_data, ch_name)


class EEGEventsTUEVReferential(EEGEventsTUEV):
    """EEG event classification on TUEV with 23 referential channels.

    Same task as :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGEventsTUEV`
    (bandpass 0.1-75 Hz, 50 Hz notch, 200 Hz, one 5 s window per annotated event,
    signals in microvolts, six classes), except that ``signal`` keeps the 23 referential
    channels of :data:`~pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS`
    instead of building 16 bipolar ones. This is the input of the LaBraM fine-tuning on
    TUEV.

    Recordings without the 23 ``EEG XX-REF`` channels (TUEV also has
    linked-ear recordings) are skipped with a warning.

    Each returned sample contains:
      - "signal": torch.FloatTensor, shape (23, 5 * resample_rate) for an
        integer rate.
      - "label": int, 0 to 5
      - "offending_channel": int, the channel number from the .rec file. It
        indexes the 22-channel TCP montage, not a row of ``signal``.
      - "patient_id", "signal_file", "split", as in the parent task.
      - "stft": only when ``compute_stft`` is True.

    Args:
        resample_rate: Rate of the signals in Hz. Default is 200.
        bandpass_filter: ``(low, high)`` in Hz. Default is ``(0.1, 75.0)``.
        notch_filter: Notch frequency in Hz. Default is 50.
        normalization: ``None``, ``"95th_percentile"`` or ``"div_by_100"``.
            Default is None: :class:`~pyhealth.models.LaBraM` divides by 100
            itself.
        compute_stft: Add the ``stft`` field of the parent task. Default is
            False: it is an input of TFM-Tokenizer, which expects the 16
            bipolar channels.

    Examples:
        >>> from pyhealth.datasets import TUEVDataset
        >>> from pyhealth.models import LaBraM
        >>> from pyhealth.tasks import EEGEventsTUEVReferential
        >>> from pyhealth.tasks.tuh_referential_tasks import (
        ...     TUH_REFERENTIAL_CHANNELS,
        ... )
        >>> task = EEGEventsTUEVReferential()
        >>> dataset = TUEVDataset(root="/path/to/tuev/edf")  # doctest: +SKIP
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([23, 1000])
        >>> model = LaBraM(samples, ch_names=TUH_REFERENTIAL_CHANNELS)  # doctest: +SKIP
    """

    task_name: str = "EEG_events_referential"

    def __init__(
        self,
        resample_rate: float = 200,
        bandpass_filter: tuple[float, float] = (0.1, 75.0),
        notch_filter: float = 50.0,
        normalization: str | None = None,
        compute_stft: bool = False,
    ) -> None:
        super().__init__(
            resample_rate=resample_rate,
            bandpass_filter=bandpass_filter,
            notch_filter=notch_filter,
            normalization=normalization,
            compute_stft=compute_stft,
        )

    @staticmethod
    def convert_signals(signals: np.ndarray, Rawdata: mne.io.BaseRaw) -> np.ndarray:
        """Montage step of the parent task: keep the referential channels.

        The parent ``__call__`` skips, with a warning, a recording for which
        this method raises ``KeyError``.

        Args:
            signals: Signals of shape ``(n_channels, n_samples)``.
            Rawdata: The MNE recording, read for its channel names.

        Returns:
            An array of shape ``(23, n_samples)`` following
            :data:`~pyhealth.tasks.tuh_referential_tasks.TUH_REFERENTIAL_CHANNELS`.

        Raises:
            KeyError: If a referential channel is missing.
        """
        return select_referential_channels(signals, list(Rawdata.info["ch_names"]))
