"""Signal ablations for SleepApneaDetection windows.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

Corrupt the windows of :class:`~pyhealth.tasks.SleepApneaDetection` one
modality at a time, to measure how much a model relies on each modality and
how it copes with the signal quality of an at-home wearable:

- :class:`DropModalities` fills whole modalities with a constant, as if the
  sensor were absent.
- :class:`MaskSegments` blanks random segments of a modality, as if a
  wearable lost contact for part of the window.
- :class:`AddNoise` adds Gaussian noise at a chosen signal-to-noise ratio.
- :class:`PermuteTime` shuffles the segments of a modality in time, which
  keeps its values but destroys their order.

The ablations work on batches, so they run at training or evaluation time,
between the data loader and the model, without processing the dataset
again. Each one takes an optional :class:`torch.Generator` so that a
corrupted test set can be reproduced exactly: seed a generator once and
iterate an unshuffled loader.

Both ECG channels (R-R interval and R-peak amplitude) come from one sensor,
so they are always corrupted together, with the same segments and order.

:class:`DropModalities` and :class:`MaskSegments` write a fill value over
the channels they remove. The task keeps channels in their own units, so
the default fill of 0 is a reading of zero, which for SpO2 (near 97) is far
outside anything recorded. To make a removed channel look average to a
model that standardizes its input, pass each channel's training mean as the
fill value, for example ``ApneaTransformer``'s ``normalization.mean``.
"""

import math
from collections.abc import Sequence

import torch

from pyhealth.tasks.sleep_apnea_detection import SleepApneaDetection

FillValue = float | Sequence[float] | torch.Tensor
"""A fill value: one number, or one value per channel of ``task.channel_names``."""


class SignalAblation:
    """Base class: corrupts chosen modalities of SleepApneaDetection windows.

    Subclasses implement :meth:`_apply`. Calling an ablation validates the
    signal, copies it, and corrupts the copy, so the input is never changed.

    Args:
        task: The task that produced the windows. Its channel order and
            sampling rate locate each modality in the signal.
        modalities: Modalities to corrupt, a non-empty subset of
            ``task.modalities`` without repeats.

    Raises:
        ValueError: If ``modalities`` is empty, repeats a name, or names a
            modality the task does not output.

    Example:
        >>> task = SleepApneaDetection(modalities=["spo2", "ecg"])
        >>> ablation = DropModalities(task, ["ecg"])  # a SignalAblation subclass
        >>> isinstance(ablation, SignalAblation), ablation.modalities
        (True, ['ecg'])
        >>> ablation(torch.ones(3, 1920))[1:].abs().sum().item()  # both ECG channels
        0.0
    """

    def __init__(self, task: SleepApneaDetection, modalities: Sequence[str]) -> None:
        modalities = list(modalities)
        missing = [m for m in modalities if m not in task.modalities]
        if not modalities or missing or len(set(modalities)) != len(modalities):
            raise ValueError(
                f"modalities must be distinct names from the task's modalities "
                f"{task.modalities}, got {modalities}."
            )
        self.channel_names = list(task.channel_names)
        self.sampling_rate = task.sampling_rate
        self.modalities = modalities
        layout = task.modality_channels()
        self._channels = {m: layout[m] for m in modalities}

    def __call__(
        self, signal: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return a corrupted copy of a window or a batch of windows.

        Args:
            signal: Float tensor of shape ``(n_channels, n_times)`` or
                ``(batch, n_channels, n_times)``, with channels in
                ``task.channel_names`` order.
            generator: CPU random generator; default None uses torch's
                global generator.

        Returns:
            A new tensor with the shape, dtype and device of ``signal``.

        Raises:
            ValueError: If ``signal`` is not 2-D or 3-D or its channel count
                does not match the task.

        Example:
            >>> task = SleepApneaDetection(modalities=["spo2", "ecg"])
            >>> ablation = DropModalities(task, ["spo2"])
            >>> batch["signal"] = ablation(batch["signal"])  # doctest: +SKIP
        """
        if signal.ndim not in (2, 3) or signal.shape[-2] != len(self.channel_names):
            raise ValueError(
                f"signal must have shape (n_channels, n_times) or (batch, "
                f"n_channels, n_times) with {len(self.channel_names)} channels "
                f"{self.channel_names}, got {tuple(signal.shape)}."
            )
        batch = signal.reshape(-1, *signal.shape[-2:]).clone()
        return self._apply(batch, generator).reshape(signal.shape)

    def _apply(
        self, batch: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        """Corrupt ``batch`` of shape ``(batch, n_channels, n_times)``.

        Args:
            batch: A copy of the signal that may be changed in place.
            generator: CPU random generator, or None.

        Returns:
            The corrupted batch.
        """
        raise NotImplementedError

    def _rand(
        self,
        shape: tuple[int, ...],
        like: torch.Tensor,
        generator: torch.Generator | None,
        normal: bool = False,
    ) -> torch.Tensor:
        """Draw uniform or normal numbers on the CPU, moved to ``like``'s device.

        Drawing on the CPU makes results depend only on the generator, not on
        the device the batch is on.

        Args:
            shape: Shape of the draw.
            like: Tensor whose device and dtype the result takes.
            generator: CPU random generator, or None for torch's global one.
            normal: Draw standard normal numbers instead of uniform ones.

        Returns:
            The random numbers.
        """
        draw = torch.randn if normal else torch.rand
        values = draw(shape, generator=generator, dtype=torch.float32)
        return values.to(device=like.device, dtype=like.dtype)

    def _parse_fill(self, fill_value: FillValue) -> float | torch.Tensor:
        """Validate a fill value: one number, or one per task channel.

        Args:
            fill_value: A number, or a sequence or 1-D tensor with one value
                per channel of ``task.channel_names``, in that order.

        Returns:
            The number as a float, or the values as a 1-D float tensor.

        Raises:
            ValueError: If there is not one value per channel or a value is
                not finite.
        """
        if isinstance(fill_value, (int, float)) and not isinstance(fill_value, bool):
            if not math.isfinite(fill_value):
                raise ValueError(f"fill_value must be finite, got {fill_value}.")
            return float(fill_value)
        values = torch.as_tensor(fill_value, dtype=torch.float32).detach().cpu()
        values = values.reshape(-1) if values.ndim == 3 else values
        if values.shape != (len(self.channel_names),):
            raise ValueError(
                f"fill_value must be a number or have one value per channel "
                f"{self.channel_names}, got shape {tuple(values.shape)}."
            )
        if not torch.isfinite(values).all():
            raise ValueError("fill_value must be finite.")
        return values.clone()

    def _fill_for(
        self, fill: float | torch.Tensor, channels: list[int], like: torch.Tensor
    ) -> float | torch.Tensor:
        """The fill of ``channels``, shaped ``(1, len(channels), 1)`` if per channel.

        Args:
            fill: A value returned by :meth:`_parse_fill`.
            channels: Indices of the channels to fill.
            like: Tensor whose device and dtype the result takes.

        Returns:
            The number, or a tensor that broadcasts over a batch of windows.
        """
        if isinstance(fill, float):
            return fill
        return fill[channels].view(1, -1, 1).to(device=like.device, dtype=like.dtype)


class _SegmentedAblation(SignalAblation):
    """An ablation that cuts each window into equal segments in time."""

    def __init__(
        self,
        task: SleepApneaDetection,
        modalities: Sequence[str],
        segment_seconds: float,
    ) -> None:
        super().__init__(task, modalities)
        segment_len = round(segment_seconds * self.sampling_rate)
        if not (math.isfinite(segment_seconds) and segment_len >= 1):
            raise ValueError(
                f"segment_seconds must be at least one sample "
                f"({1 / self.sampling_rate} s), got {segment_seconds}."
            )
        self.segment_seconds = segment_seconds
        self.segment_len = segment_len

    def _n_segments(self, n_times: int) -> int:
        """Number of segments in a window of ``n_times`` samples.

        Args:
            n_times: Window length in samples.

        Returns:
            The number of whole segments.

        Raises:
            ValueError: If the segments do not divide the window.
        """
        if n_times % self.segment_len:
            raise ValueError(
                f"Windows of {n_times} samples cannot be cut into whole "
                f"segments of {self.segment_len} samples ({self.segment_seconds} "
                f"s at {self.sampling_rate} Hz)."
            )
        return n_times // self.segment_len


class DropModalities(SignalAblation):
    """Fill every channel of the chosen modalities with a constant.

    Simulates a sensor that is absent at test time, for a model trained with
    it. To train without the modality instead, build the task without it, or
    with ``fill_missing=True`` for studies that lack it.

    Args:
        task: The task that produced the windows.
        modalities: Modalities to drop.
        fill_value: Value written over the dropped channels: one number, or
            one value per channel of ``task.channel_names`` (such as each
            channel's training mean, see the module docstring).

    Raises:
        ValueError: If ``fill_value`` does not have one value per channel or
            is not finite.

    Example:
        >>> task = SleepApneaDetection(modalities=["spo2", "ecg"])
        >>> means = torch.tensor([97.0, 0.65, 950.0])  # spo2, rri, amplitude
        >>> drop_spo2 = DropModalities(task, ["spo2"], fill_value=means)
        >>> drop_spo2(torch.zeros(2, 3, 1920))[:, 0].unique()
        tensor([97.])
    """

    def __init__(
        self,
        task: SleepApneaDetection,
        modalities: Sequence[str],
        fill_value: FillValue = 0.0,
    ) -> None:
        super().__init__(task, modalities)
        self.fill_value = self._parse_fill(fill_value)

    def _apply(
        self, batch: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        for channels in self._channels.values():
            fill = self._fill_for(self.fill_value, channels, batch)
            batch[:, channels, :] = torch.zeros_like(batch[:, channels, :]) + fill
        return batch


class MaskSegments(_SegmentedAblation):
    """Blank a random share of the segments of each chosen modality.

    Each window is cut into segments of ``segment_seconds``, and
    ``round(missing_ratio * n_segments)`` of them, drawn at random, are
    filled with ``fill_value``. Every window and every modality gets its own
    draw; the channels of one modality share it.

    Args:
        task: The task that produced the windows.
        modalities: Modalities to mask.
        missing_ratio: Share of the segments to blank, from 0 to 1.
        segment_seconds: Length of a segment in seconds; it must divide the
            window into whole segments at the task's sampling rate.
        fill_value: Value written over the blanked segments: one number, or
            one value per channel of ``task.channel_names``.

    Raises:
        ValueError: If ``missing_ratio`` is not in ``[0, 1]``,
            ``segment_seconds`` is shorter than one sample, or
            ``fill_value`` does not have one value per channel.

    Example:
        >>> task = SleepApneaDetection(modalities=["spo2", "ecg"])
        >>> wearable = MaskSegments(task, ["spo2", "ecg"], missing_ratio=0.2)
        >>> x = torch.ones(2, 3, 1920)
        >>> (wearable(x) == 0).sum().item()  # 6 of 30 segments of 64 samples
        2304
    """

    def __init__(
        self,
        task: SleepApneaDetection,
        modalities: Sequence[str],
        missing_ratio: float,
        segment_seconds: float = 1.0,
        fill_value: FillValue = 0.0,
    ) -> None:
        super().__init__(task, modalities, segment_seconds)
        if not 0.0 <= missing_ratio <= 1.0:
            raise ValueError(
                f"missing_ratio must be between 0 and 1, got {missing_ratio}."
            )
        self.missing_ratio = float(missing_ratio)
        self.fill_value = self._parse_fill(fill_value)

    def _apply(
        self, batch: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        n, _, n_times = batch.shape
        n_segments = self._n_segments(n_times)
        n_masked = math.floor(self.missing_ratio * n_segments + 0.5)
        if n_masked == 0:
            return batch
        for channels in self._channels.values():
            order = self._rand((n, n_segments), batch, generator).argsort(dim=1)
            masked = torch.zeros(n, n_segments, dtype=torch.bool, device=batch.device)
            masked.scatter_(1, order[:, :n_masked], True)
            masked = masked.repeat_interleave(self.segment_len, dim=1)
            part = batch[:, channels, :]
            fill = torch.zeros_like(part) + self._fill_for(
                self.fill_value, channels, batch
            )
            batch[:, channels, :] = torch.where(masked[:, None, :], fill, part)
        return batch


class AddNoise(SignalAblation):
    """Add Gaussian noise at a chosen signal-to-noise ratio.

    The noise of each channel of each window has variance
    ``var(channel) / 10 ** (snr_db / 10)``, where the variance is taken over
    the window, so 0 dB adds noise as strong as the signal's fluctuations and
    lower values add more. A channel that is constant over the window, such
    as a flat SpO2 trace, gets no noise.

    Args:
        task: The task that produced the windows.
        modalities: Modalities to add noise to.
        snr_db: Signal-to-noise ratio in decibels.

    Raises:
        ValueError: If ``snr_db`` is not a finite number.

    Example:
        >>> task = SleepApneaDetection()
        >>> noisy_resp = AddNoise(task, ["resp"], snr_db=0.0)
        >>> noisy = noisy_resp(batch["signal"])  # doctest: +SKIP
    """

    def __init__(
        self,
        task: SleepApneaDetection,
        modalities: Sequence[str],
        snr_db: float,
    ) -> None:
        super().__init__(task, modalities)
        if not math.isfinite(snr_db):
            raise ValueError(f"snr_db must be a finite number, got {snr_db}.")
        self.snr_db = float(snr_db)

    def _apply(
        self, batch: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        for channels in self._channels.values():
            part = batch[:, channels, :]
            power = part.var(dim=-1, unbiased=False, keepdim=True)
            scale = (power / 10 ** (self.snr_db / 10)).sqrt()
            noise = self._rand(tuple(part.shape), batch, generator, normal=True)
            batch[:, channels, :] = part + noise * scale
        return batch


class PermuteTime(_SegmentedAblation):
    """Shuffle the segments of each chosen modality in time.

    Each window is cut into segments of ``segment_seconds`` and the segments
    are put in a random order, drawn separately for every window and
    modality and shared by the channels of one modality. The values of the
    modality are kept, but their timing relative to the other modalities and
    to the scored events is lost.

    Args:
        task: The task that produced the windows.
        modalities: Modalities to shuffle.
        segment_seconds: Length of a segment in seconds; it must divide the
            window into whole segments at the task's sampling rate.

    Example:
        >>> task = SleepApneaDetection()
        >>> shuffle_spo2 = PermuteTime(task, ["spo2"], segment_seconds=5.0)
        >>> shuffled = shuffle_spo2(batch["signal"])  # doctest: +SKIP
    """

    def __init__(
        self,
        task: SleepApneaDetection,
        modalities: Sequence[str],
        segment_seconds: float = 1.0,
    ) -> None:
        super().__init__(task, modalities, segment_seconds)

    def _apply(
        self, batch: torch.Tensor, generator: torch.Generator | None
    ) -> torch.Tensor:
        n, _, n_times = batch.shape
        n_segments = self._n_segments(n_times)
        for channels in self._channels.values():
            order = self._rand((n, n_segments), batch, generator).argsort(dim=1)
            part = batch[:, channels, :].reshape(
                n, len(channels), n_segments, self.segment_len
            )
            index = order[:, None, :, None].expand_as(part)
            batch[:, channels, :] = part.gather(2, index).reshape(n, len(channels), -1)
        return batch


class ComposeAblations:
    """Apply several ablations one after the other, sharing one generator.

    Args:
        ablations: Ablations in the order they are applied.

    Example:
        >>> task = SleepApneaDetection()
        >>> wearable = ComposeAblations([
        ...     DropModalities(task, ["eeg", "eog", "co2"]),
        ...     MaskSegments(task, ["spo2", "ecg"], missing_ratio=0.1),
        ...     AddNoise(task, ["spo2", "ecg"], snr_db=10.0),
        ... ])
        >>> batch["signal"] = wearable(batch["signal"])  # doctest: +SKIP
    """

    def __init__(self, ablations: Sequence[SignalAblation]) -> None:
        self.ablations = list(ablations)

    def __call__(
        self, signal: torch.Tensor, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        """Return ``signal`` corrupted by every ablation in turn.

        Args:
            signal: Window or batch of windows, as for
                :meth:`SignalAblation.__call__`.
            generator: CPU random generator passed to every ablation.

        Returns:
            A new tensor with the shape of ``signal``.
        """
        if not self.ablations:
            return signal.clone()
        for ablation in self.ablations:
            signal = ablation(signal, generator)
        return signal
