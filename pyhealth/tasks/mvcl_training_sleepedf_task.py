"""Multi-view (time, derivative, frequency) EEG windows for MVCL.

Authors: Heyan Gao (heyan3@illinois.edu), Sharthak Ghosh (sghos52@illinois.edu)
Paper: Multi-View Contrastive Learning for Robust Domain Adaptation in Medical
    Time Series Analysis (Oh and Bui, 2025), https://arxiv.org/abs/2506.22393

The windows have the length used by TF-C
(https://github.com/mims-harvard/TFC-pretraining): 200 points cropped to 178.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import polars as pl
import torch

from .base_task import BaseTask
from .sleep_staging_v2 import SleepStagingSequenceSleepEDF


class MVCLTrainingSleepEEG(BaseTask):
    """Sleep staging on short Sleep-EDF windows with three views of each window.

    Works with :class:`~pyhealth.datasets.SleepEDFDataset`.

    The recordings are read by :class:`~pyhealth.tasks.SleepStagingSequenceSleepEDF`,
    which gives the scored 30 s epochs of one EEG channel (100 Hz), labeled W=0,
    N1=1, N2=2, N3=3 (with stage 4) and REM=4, and trims the wake before and after
    sleep. This task adds what multi-view contrastive learning needs: it cuts each
    epoch into non-overlapping windows of ``window_size`` points and gives every
    window the views of Oh and Bui (2025): the signal (``xt``), its derivative
    (``xd``) and its amplitude spectrum (``xf``), each normalized with the
    statistics of its recording.

    The views are float32 tensors of shape ``(L, 1)``, where ``L`` is
    ``crop_length``. With ``time_as_feature=True`` a time channel in [0, 1] comes
    first, so the shape is ``(L, 2)``.

    The cassette recordings last about 20 hours, so without trimming about 69% of
    the windows are wake. The defaults follow the data that the paper pretrains on,
    distributed by TF-C as ``.pt`` files (569,100 windows, 10% wake): its stage
    counts are those of subjects 0 to 19 without the wake around sleep. Select
    these with ``subjects=range(20)``.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, str]): The schema for the task input.
        output_schema (dict[str, str]): The schema for the task output.

    Examples:
        >>> from pyhealth.datasets import SleepEDFDataset
        >>> from pyhealth.tasks import MVCLTrainingSleepEEG
        >>> dataset = SleepEDFDataset(root="/path/to/sleep-edf")  # doctest: +SKIP
        >>> task = MVCLTrainingSleepEEG(subjects=range(20))
        >>> samples = dataset.set_task(task, num_workers=4)  # doctest: +SKIP
        >>> samples[0]["xt"].shape  # doctest: +SKIP
        torch.Size([178, 1])
    """

    task_name: str = "MVCLTrainingSleepEEG"
    input_schema: ClassVar[dict[str, str]] = {
        "xt": "tensor",
        "xd": "tensor",
        "xf": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "multiclass"}

    def __init__(
        self,
        window_size: int = 200,
        crop_length: int | None = 178,
        eeg_channel: str = "EEG Fpz-Cz",
        wake_edge_minutes: float | None = 0.0,
        subjects: Iterable[int | str] | None = None,
        time_as_feature: bool = False,
        root_path: str | Path | None = None,
    ) -> None:
        """Initializes the task object.

        Args:
            window_size: Number of samples per window. Defaults to 200.
            crop_length: Optional length to crop the windows to, at most
                ``window_size``. Defaults to 178.
            eeg_channel: Which EEG channel to pick. Defaults to "EEG Fpz-Cz".
            wake_edge_minutes: Wake kept before the first and after the last sleep
                epoch of a night, in minutes. None keeps the whole recording.
                Defaults to 0.
            subjects: Subject numbers to use, e.g. ``range(20)``. Defaults to None,
                which uses all of them.
            time_as_feature: Whether to add a time feature channel. Defaults to False.
            root_path: Dataset root, needed only if the metadata CSV holds paths
                relative to it. Defaults to None.

        Raises:
            ValueError: If ``window_size`` is not positive, or ``crop_length`` is
                not between 1 and ``window_size``.
            TypeError: If ``subjects`` is a string instead of a list of subjects.
        """
        if window_size < 1:
            raise ValueError(f"window_size must be positive, got {window_size}.")
        if crop_length is not None and not 1 <= crop_length <= window_size:
            raise ValueError(
                f"crop_length must be between 1 and window_size ({window_size}), "
                f"got {crop_length}."
            )
        if isinstance(subjects, str):
            raise TypeError(f"subjects must be a list, e.g. [{subjects!r}].")
        self.window_size = int(window_size)
        self.crop_length = int(crop_length) if crop_length is not None else None
        self.eeg_channel = eeg_channel
        self.wake_edge_minutes = wake_edge_minutes
        self.subjects = None if subjects is None else [str(s) for s in subjects]
        # False is the default of ``preprocess_data`` in the authors' code.
        self.time_as_feature = bool(time_as_feature)
        self.root_path = root_path

        super().__init__()

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Keeps the events of ``subjects`` only."""
        if self.subjects is None:
            return df
        return df.filter(pl.col("patient_id").is_in(self.subjects))

    def _read_epochs(self, patient_id: str, event: Any) -> list[dict[str, Any]]:
        """The scored 30 s epochs of one recording, read by the existing task."""
        root = self.root_path or ""
        recording = SimpleNamespace(
            signal_file=os.path.join(root, event.signal_file),
            label_file=os.path.join(root, event.label_file),
            night=event.night,
        )
        read = SleepStagingSequenceSleepEDF(
            seq_len=1,
            channel=self.eeg_channel,
            wake_edge_minutes=self.wake_edge_minutes,
        )
        return read(
            SimpleNamespace(patient_id=patient_id, get_events=lambda: [recording])
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """
        Generates classification data samples for a single patient.

        Args:
            patient (Any): A PyHealth patient object containing sleep events.

        Returns:
            list[dict[str, Any]]: A list containing a dictionary for each sleep window
                sample with:
                - 'patient_id': Patient identifier.
                - 'night': The night number of the recording.
                - 'start': Onset of the window's 30 s epoch in the recording, in
                  seconds.
                - 'window_in_epoch': Index of the window within the epoch.
                - 'xt': Time-domain view tensor.
                - 'xd': Derivative view tensor.
                - 'xf': Frequency-domain view tensor.
                - 'label': Mapped 5-class sleep stage label.
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events():
            if not event.signal_file or not event.label_file:
                continue
            epochs = self._read_epochs(patient.patient_id, event)
            if not epochs:
                continue
            signals = np.stack([epoch["signal"].reshape(-1) for epoch in epochs])
            n_windows = signals.shape[1] // self.window_size
            if n_windows == 0:
                continue
            windows = signals[:, : n_windows * self.window_size]
            windows = windows.reshape(-1, self.window_size)[:, : self.crop_length]
            xt, xd, xf = preprocess_mvcl_views_numpy(
                windows[..., np.newaxis], time_as_feature=self.time_as_feature
            )
            for i in range(len(windows)):
                epoch = epochs[i // n_windows]
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "night": event.night,
                        "start": epoch["start"],
                        "window_in_epoch": i % n_windows,
                        # torch.tensor copies: a sample must not hold on to the
                        # arrays of the whole recording when it is pickled.
                        "xt": torch.tensor(xt[i]),
                        "xd": torch.tensor(xd[i]),
                        "xf": torch.tensor(xf[i]),
                        "label": int(epoch["label"][0]),
                    }
                )

        return samples


def _normalize_mvcl_numpy(
    X_train: np.ndarray,
    X_test: np.ndarray,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = X_train.mean(axis=(0, 1), keepdims=True)
    std = np.maximum(X_train.std(axis=(0, 1), keepdims=True), epsilon)
    return (
        (X_train - mean) / std,
        (X_test - mean) / std,
        mean,
        std,
    )


def _add_time_feature_numpy(X: np.ndarray) -> np.ndarray:
    """X: [num_samples, sequence_length, num_features] -> concat time in last dim."""
    num_samples, seq_length, _ = X.shape
    time_index = np.linspace(0, 1, num=seq_length, dtype=X.dtype)
    time_feature = np.broadcast_to(
        time_index.reshape(1, seq_length, 1), (num_samples, seq_length, 1)
    )
    return np.concatenate([time_feature, X], axis=-1)


def _get_dx_torchcde_equivalent_numpy(X: np.ndarray) -> np.ndarray:
    """
    Pure NumPy equivalent of torchcde Hermite cubic spline derivative
    evaluated at the knot points with backward differences.
    """
    L = X.shape[1]
    dx = np.zeros_like(X)

    if L < 2:
        return dx

    dt = 1.0 / (L - 1)

    # derivs[i] = X[i+1] - X[i]
    derivs = X[:, 1:, :] - X[:, :-1, :]

    # derivs_prev[i] = derivs[i-1] for i > 0, and derivs[0] for i = 0
    derivs_prev = np.concatenate([derivs[:, :1, :], derivs[:, :-1, :]], axis=1)

    # For i = 0
    dx[:, 0, :] = derivs[:, 0, :]

    # For i > 0
    factor = (4 - 3 * dt) * dt
    b = derivs_prev
    D_diff = derivs - b

    dx[:, 1:, :] = b + D_diff * factor

    return dx


def _get_xf_numpy(X: np.ndarray) -> np.ndarray:
    return np.abs(np.fft.fft(X, axis=1)).astype(np.float32)


def preprocess_mvcl_views_numpy(
    X: np.ndarray,
    time_as_feature: bool = False,
    reference: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the normalized time, derivative and frequency views of ``X``, like
    ``preprocess_data`` in the authors' code.

    The means and standard deviations come from ``reference``, normally the
    training samples, or from ``X`` itself if it is None.

    X: float numpy array **[N, L, D]** (e.g. ``D=1`` for single-channel EEG; **L** is
    time length).

    Returns xt, dx, xf each [N, L, D] or [N, L, D+1] if ``time_as_feature``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.tasks import preprocess_mvcl_views_numpy
        >>> signal = np.random.randn(4, 178, 1).astype(np.float32)
        >>> [view.shape for view in preprocess_mvcl_views_numpy(signal)]
        [(4, 178, 1), (4, 178, 1), (4, 178, 1)]
    """
    if X.ndim != 3:
        raise ValueError(f"Expected X shape [N, L, D], got {tuple(X.shape)}")
    if reference is None:
        reference = X
    ref, xt, _, _ = _normalize_mvcl_numpy(reference, X)
    _, dx, _, _ = _normalize_mvcl_numpy(
        _get_dx_torchcde_equivalent_numpy(ref), _get_dx_torchcde_equivalent_numpy(xt)
    )
    _, xf, _, _ = _normalize_mvcl_numpy(_get_xf_numpy(ref), _get_xf_numpy(xt))

    if time_as_feature:
        xt = _add_time_feature_numpy(xt)
        dx = _add_time_feature_numpy(dx)
        xf = _add_time_feature_numpy(xf)

    return xt, dx, xf
