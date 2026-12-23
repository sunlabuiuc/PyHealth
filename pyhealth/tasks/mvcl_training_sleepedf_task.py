"""Multi-view (time, derivative, frequency) EEG windows for MVCL.

Authors: Heyan Gao (heyan3@illinois.edu), Sharthak Ghosh (sghos52@illinois.edu)
Paper: Multi-View Contrastive Learning for Robust Domain Adaptation in Medical
    Time Series Analysis (Oh and Bui, 2025), https://arxiv.org/abs/2506.22393

The windows have the length used by TF-C
(https://github.com/mims-harvard/TFC-pretraining): 200 points cropped to 178. The
module also loads TF-C's own ``.pt`` files, the paper's target domains.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, ClassVar

import mne
import numpy as np
import torch

from .base_task import BaseTask

# PyHealth's six stages to the five AASM-style ones (N3 and N4 are merged).
_FIVE_CLASS = np.array([0, 1, 2, 3, 3, 4], dtype=np.int64)


class MVCLTrainingSleepEEG(BaseTask):
    """Sleep staging on short Sleep-EDF windows with three views of each window.

    Works with :class:`~pyhealth.datasets.SleepEDFDataset`.

    Each scored 30 s epoch of one EEG channel (100 Hz) is cut into
    non-overlapping windows of ``window_size`` points, labeled with the epoch's
    stage: W=0, N1=1, N2=2, N3 and N4=3, REM=4. A window has the views of Oh and
    Bui (2025): the signal (``xt``), its derivative (``xd``) and its amplitude
    spectrum (``xf``), each normalized with the statistics of its recording.

    The views are float32 tensors of shape ``(L, 1)``, where ``L`` is
    ``crop_length``. With ``time_as_feature=True`` a time channel in [0, 1] comes
    first, so the shape is ``(L, 2)``.

    The whole cassette subset gives about 5.9 million windows. The paper
    pretrains on a smaller set of 371,055, distributed by TF-C as a ``.pt``
    file: load that with :func:`~pyhealth.tasks.pt_file_to_sample_dataset`.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, str]): The schema for the task input.
        output_schema (dict[str, str]): The schema for the task output.

    Examples:
        >>> from pyhealth.datasets import SleepEDFDataset
        >>> from pyhealth.tasks import MVCLTrainingSleepEEG
        >>> dataset = SleepEDFDataset(root="/path/to/sleep-edf")  # doctest: +SKIP
        >>> task = MVCLTrainingSleepEEG()
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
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
        chunk_duration: float = 30.0,
        window_size: int = 200,
        crop_length: int | None = 178,
        eeg_channel: str | None = "EEG Fpz-Cz",
        time_as_feature: bool = False,
        root_path: str | Path | None = None,
    ) -> None:
        """Initializes the task object.

        Args:
            chunk_duration: How long each chunk of EEG signal is (in seconds). Defaults
                to 30.0.
            window_size: Number of samples per window. Defaults to 200.
            crop_length: Optional length to crop the windows to. Defaults to 178.
            eeg_channel: Which EEG channel to pick. Defaults to "EEG Fpz-Cz".
            time_as_feature: Whether to add a time feature channel. Defaults to False.
            root_path: Dataset root, needed only if the metadata CSV holds paths
                relative to it. Defaults to None.
        """
        self.chunk_duration = float(chunk_duration)
        self.window_size = int(window_size)
        self.crop_length = int(crop_length) if crop_length is not None else None
        self.eeg_channel = eeg_channel
        # False is the default of ``preprocess_data`` in the authors' code.
        self.time_as_feature = bool(time_as_feature)
        self.root_path = root_path

        super().__init__()

    def _pick_eeg_index(self, ch_names: list[str]) -> int:
        if self.eeg_channel and self.eeg_channel in ch_names:
            return ch_names.index(self.eeg_channel)
        for i, n in enumerate(ch_names):
            if "eeg" in n.lower():
                return i
        return 0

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
                - 'patient_age': Age of the patient.
                - 'patient_sex': Sex of the patient.
                - 'epoch_index': Global index of the 30s epoch.
                - 'window_in_epoch': Index of the window within the epoch.
                - 'signal': Original raw signal slice.
                - 'xt': Time-domain view tensor.
                - 'xd': Derivative view tensor.
                - 'xf': Frequency-domain view tensor.
                - 'label': Mapped 5-class sleep stage label.
        """
        pid = patient.patient_id
        events = patient.get_events()
        samples: list[dict[str, Any]] = []

        event_id = {
            "Sleep stage W": 0,
            "Sleep stage 1": 1,
            "Sleep stage 2": 2,
            "Sleep stage 3": 3,
            "Sleep stage 4": 4,
            "Sleep stage R": 5,
        }

        win = self.window_size
        crop = self.crop_length

        global_epoch = 0
        for event in events:
            if not event.signal_file or not event.label_file:
                continue
            signal_file = (
                os.path.join(self.root_path, event.signal_file)
                if self.root_path
                else event.signal_file
            )
            label_file = (
                os.path.join(self.root_path, event.label_file)
                if self.root_path
                else event.label_file
            )
            data = mne.io.read_raw_edf(
                signal_file,
                stim_channel="Event marker",
                infer_types=True,
                preload=False,
                verbose="error",
            )
            ann = mne.read_annotations(label_file)
            data.set_annotations(ann, emit_warning=False)
            if not set(ann.description) & set(event_id):
                # No scored stage in this night: events_from_annotations would raise.
                continue

            ann_events, event_id_used = mne.events_from_annotations(
                data, event_id=event_id, chunk_duration=self.chunk_duration
            )
            if ann_events.size == 0:
                continue

            # Pick only the required EEG channel to save memory (7x reduction)
            ch_i = self._pick_eeg_index(list(data.ch_names))
            data.pick([data.ch_names[ch_i]])

            epochs_train = mne.Epochs(
                data,
                ann_events,
                event_id_used,
                tmin=0.0,
                tmax=self.chunk_duration - 1.0 / data.info["sfreq"],
                baseline=None,
                preload=True,
                on_missing="ignore",
                verbose="error",
            )

            # Since we picked exactly 1 channel, it is now at index 0
            signals = epochs_train.get_data()[:, 0, :]
            labels = epochs_train.events[:, 2]

            n_epochs, n_times = signals.shape
            n_windows = n_times // win
            n_full = n_windows * win

            if n_epochs == 0 or n_windows == 0:
                continue

            # Vectorized window extraction
            segs = signals[:, :n_full].reshape(n_epochs, n_windows, win)
            if crop is not None:
                segs = segs[:, :, :crop]
            segs = segs.reshape(-1, segs.shape[-1]).astype(np.float32)

            # Vectorized metadata mapping
            mapped_labels = _FIVE_CLASS[labels.astype(np.int64)]
            labels_rep = np.repeat(mapped_labels, n_windows)
            epoch_indices = np.repeat(
                np.arange(global_epoch, global_epoch + n_epochs), n_windows
            )
            window_indices = np.tile(np.arange(n_windows), n_epochs)

            global_epoch += n_epochs

            # Create numpy array directly
            X_np = segs[..., np.newaxis]
            xt_np, dx_np, xf_np = preprocess_mvcl_views_numpy(
                X_np, time_as_feature=self.time_as_feature
            )

            # Construct samples in a single loop
            for i in range(len(segs)):
                samples.append(
                    {
                        "patient_id": pid,
                        "night": event.night,
                        "patient_age": event.age,
                        "patient_sex": event.sex,
                        "epoch_index": int(epoch_indices[i]),
                        "window_in_epoch": int(window_indices[i]),
                        "signal": segs[i][np.newaxis, :].copy(),
                        "xt": torch.from_numpy(xt_np[i]),
                        "xd": torch.from_numpy(dx_np[i]),
                        "xf": torch.from_numpy(xf_np[i]),
                        "label": int(labels_rep[i]),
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
        >>> from pyhealth.tasks.mvcl_training_sleepedf_task import (
        ...     preprocess_mvcl_views_numpy,
        ... )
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


def _to_tensor(data: Any, key_name: str) -> torch.Tensor:
    """Convert input payloads to a detached CPU tensor for validation."""
    if isinstance(data, torch.Tensor):
        return data.detach().cpu()
    try:
        return torch.as_tensor(data).detach().cpu()
    except Exception as err:  # pragma: no cover - defensive branch
        raise TypeError(f"Could not convert `{key_name}` to tensor: {err}") from err


def _normalize_signal_array(samples_obj: Any) -> np.ndarray:
    """Normalize `.pt` sample tensor to [N, L] float32."""
    signal_tensor = _to_tensor(samples_obj, "samples").float().contiguous()
    if signal_tensor.ndim == 2:
        return signal_tensor.numpy().astype(np.float32, copy=False)
    if signal_tensor.ndim != 3:
        raise ValueError(
            "Expected `samples` shape [N, L], [N, 1, L], or [N, L, 1], "
            f"got {tuple(signal_tensor.shape)}"
        )

    if signal_tensor.shape[1] == 1:
        signal_tensor = signal_tensor[:, 0, :]
    elif signal_tensor.shape[2] == 1:
        signal_tensor = signal_tensor[:, :, 0]
    else:
        raise ValueError(
            "Expected a single-channel tensor for `samples` when rank is 3; "
            f"got {tuple(signal_tensor.shape)}"
        )
    return signal_tensor.numpy().astype(np.float32, copy=False)


def _normalize_label_array(labels_obj: Any) -> np.ndarray:
    """Normalize labels to [N] int64."""
    label_tensor = _to_tensor(labels_obj, "labels").long().contiguous()
    if label_tensor.ndim == 1:
        return label_tensor.numpy().astype(np.int64, copy=False)
    if label_tensor.ndim == 2 and 1 in label_tensor.shape:
        return label_tensor.reshape(-1).numpy().astype(np.int64, copy=False)
    raise ValueError(
        f"Expected `labels` shape [N] or [N, 1], got {tuple(label_tensor.shape)}"
    )


def pt_dict_to_pyhealth_samples(
    tensor_dict: Mapping[str, Any],
    *,
    patient_id_prefix: str = "epilepsy_patient",
    record_id_prefix: str = "epilepsy_record",
    time_as_feature: bool = False,
    normalize_like: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Converts `{samples, labels}` tensors into PyHealth raw sample dicts.

    For a validation or test split, pass the training split's tensors as
    ``normalize_like``, so that the views are normalized with the training
    statistics. By default a split is normalized with its own, which shifts
    its inputs whenever its class balance differs from the training split's.

    Examples:
        >>> import torch
        >>> from pyhealth.tasks import pt_dict_to_pyhealth_samples
        >>> tensors = {"samples": torch.randn(3, 1, 178), "labels": torch.arange(3)}
        >>> samples = pt_dict_to_pyhealth_samples(tensors)
        >>> len(samples), samples[0]["xt"].shape
        (3, torch.Size([178, 1]))
    """
    if "samples" not in tensor_dict or "labels" not in tensor_dict:
        keys = sorted(tensor_dict.keys())
        raise KeyError(
            "Expected keys `samples` and `labels` in tensor dict, "
            f"but found keys: {keys}"
        )

    signal_array = _normalize_signal_array(tensor_dict["samples"])
    label_array = _normalize_label_array(tensor_dict["labels"])

    if signal_array.shape[0] != label_array.shape[0]:
        raise ValueError(
            "`samples` and `labels` length mismatch: "
            f"{signal_array.shape[0]} vs {label_array.shape[0]}"
        )

    # preprocess_mvcl_views_numpy expects [N, L, D], use D=1 for single-channel EEG.
    signal_np = np.ascontiguousarray(signal_array)[..., np.newaxis]
    reference = None
    if normalize_like is not None:
        reference = _normalize_signal_array(normalize_like["samples"])[..., np.newaxis]
    xt_np, dx_np, xf_np = preprocess_mvcl_views_numpy(
        signal_np, time_as_feature=time_as_feature, reference=reference
    )

    samples: list[dict[str, Any]] = []
    for i in range(signal_array.shape[0]):
        samples.append(
            {
                "patient_id": f"{patient_id_prefix}_{i}",
                "record_id": f"{record_id_prefix}_{i}",
                "signal": signal_array[i][np.newaxis, :].copy(),
                "xt": torch.from_numpy(xt_np[i]),
                "xd": torch.from_numpy(dx_np[i]),
                "xf": torch.from_numpy(xf_np[i]),
                "label": int(label_array[i]),
            }
        )
    return samples


def pt_file_to_sample_dataset(
    pt_path: str | Path,
    *,
    dataset_name: str = "epilepsy_pt",
    task_name: str = "MVCLTrainingEpilepsyPT",
    in_memory: bool = True,
    patient_id_prefix: str = "epilepsy_patient",
    record_id_prefix: str = "epilepsy_record",
    time_as_feature: bool = False,
    normalize_like: str | Path | None = None,
):
    """Loads one TF-C `.pt` file (`{samples, labels}` tensors) as a SampleDataset.

    For a validation or test file, pass the path of the training file as
    ``normalize_like``, so that the views are normalized with the training
    statistics (see :func:`pt_dict_to_pyhealth_samples`).

    Examples:
        >>> from pyhealth.tasks import pt_file_to_sample_dataset
        >>> dataset = pt_file_to_sample_dataset(
        ...     "/path/to/TFC-pretraining/datasets/Epilepsy/train.pt"
        ... )  # doctest: +SKIP
        >>> test = pt_file_to_sample_dataset(
        ...     "/path/to/TFC-pretraining/datasets/Epilepsy/test.pt",
        ...     normalize_like="/path/to/TFC-pretraining/datasets/Epilepsy/train.pt",
        ... )  # doctest: +SKIP
    """
    # pyhealth.datasets imports pyhealth.tasks, so import it only when called
    from pyhealth.datasets.sample_dataset import create_sample_dataset

    tensor_dict = torch.load(pt_path, map_location="cpu", weights_only=True)

    if not isinstance(tensor_dict, Mapping):
        raise TypeError(
            f"Expected `{pt_path}` to load as a mapping, got {type(tensor_dict)}"
        )

    samples = pt_dict_to_pyhealth_samples(
        tensor_dict,
        patient_id_prefix=patient_id_prefix,
        record_id_prefix=record_id_prefix,
        time_as_feature=time_as_feature,
        normalize_like=(
            None
            if normalize_like is None
            else torch.load(normalize_like, map_location="cpu", weights_only=True)
        ),
    )
    return create_sample_dataset(
        samples=samples,
        input_schema={
            "xt": "tensor",
            "xd": "tensor",
            "xf": "tensor",
        },
        output_schema={"label": "multiclass"},
        dataset_name=dataset_name,
        task_name=task_name,
        in_memory=in_memory,
    )
