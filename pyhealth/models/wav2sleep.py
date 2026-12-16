"""wav2sleep model for multi-modal sleep staging.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign
Paper: Carter, J. F. and Tarassenko, L. wav2sleep: A Unified Multi-Modal
    Approach to Sleep Stage Classification from Physiological Signals.
    ML4H 2024, PMLR 259:186-202.
    https://proceedings.mlr.press/v259/carter25a.html
Description: A PyHealth re-implementation of wav2sleep: per-signal CNN
    encoders, a transformer that fuses whichever signals are available in
    each 30 s epoch, and dilated convolutions across the night, trained
    with stochastic signal masking.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Literal

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.processors import LabelProcessor, MultiClassLabelProcessor

from .base_model import BaseModel

DEFAULT_MASK_PROBS: dict[str, float] = {"abd": 0.7, "thx": 0.7, "ecg": 0.5, "ppg": 0.1}
"""Probability of masking each signal in training, from the wav2sleep paper."""


class _ConvLayer(nn.Module):
    """Convolution, normalization and GELU, with "same" padding."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        norm: Literal["instance", "layer"],
        stride: int = 1,
        dilation: int = 1,
    ):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=dilation * (kernel_size - 1) // 2,
            dilation=dilation,
            bias=False,
        )
        if norm == "instance":
            self.norm = nn.InstanceNorm1d(out_channels, eps=1e-2)
        else:
            self.norm = _ChannelLayerNorm(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.norm(self.conv(x)))


class _ChannelLayerNorm(nn.Module):
    """Layer norm over the channels of a ``(batch, channels, length)`` input."""

    def __init__(self, num_channels: int, eps: float = 1e-5):
        super().__init__()
        self.norm = nn.LayerNorm(num_channels, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class _ResBlock(nn.Module):
    """Three convolutions that halve the length, plus a strided 1x1 residual."""

    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.convs = nn.Sequential(
            _ConvLayer(in_channels, out_channels, 3, "instance"),
            _ConvLayer(out_channels, out_channels, 3, "instance"),
            _ConvLayer(out_channels, out_channels, 3, "instance", stride=2),
        )
        self.residual = nn.Conv1d(in_channels, out_channels, 1, stride=2, bias=False)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.convs(x) + self.residual(x))


class SignalEncoder(nn.Module):
    """Turns a night of one signal into a feature vector per 30 s epoch.

    Residual blocks halve the length of the whole night's waveform until each
    epoch is four time steps long; the four steps are then flattened and
    projected to ``feature_dim``. The channels start at ``initial_channels``
    and double every other block up to ``max_channels``.

    Args:
        epoch_len: Samples per epoch, a power of two (the paper uses 1024 for
            ECG and PPG, 256 for the respiratory signals).
        feature_dim: Size of each epoch's feature vector.
        initial_channels: Channels of the first block.
        max_channels: Most channels of any block.

    Examples:
        >>> import torch
        >>> encoder = SignalEncoder(epoch_len=256, feature_dim=32)
        >>> encoder(torch.randn(2, 10, 256)).shape
        torch.Size([2, 10, 32])
    """

    def __init__(
        self,
        epoch_len: int,
        feature_dim: int = 128,
        initial_channels: int = 16,
        max_channels: int = 128,
    ):
        super().__init__()
        if epoch_len < 8 or epoch_len & (epoch_len - 1):
            raise ValueError(
                f"epoch_len must be a power of two of at least 8, got {epoch_len}."
            )
        n_blocks = int(math.log2(epoch_len)) - 2
        channels = [
            min(initial_channels * 2 ** (i // 2), max_channels) for i in range(n_blocks)
        ]
        self.blocks = nn.Sequential(
            *[
                _ResBlock(c_in, c_out)
                for c_in, c_out in zip([1, *channels[:-1]], channels, strict=True)
            ]
        )
        self.epoch_dim = 4 * channels[-1]
        self.linear = nn.Linear(self.epoch_dim, feature_dim)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encodes a ``(batch, seq_len, epoch_len)`` signal.

        Returns:
            A ``(batch, seq_len, feature_dim)`` tensor.
        """
        batch, seq_len, _ = x.shape
        h = self.blocks(x.reshape(batch, 1, -1))
        h = h.transpose(1, 2).reshape(batch, seq_len, self.epoch_dim)
        return self.act(self.linear(h))


class EpochMixer(nn.Module):
    """Fuses the features of the available signals for each epoch.

    A transformer encoder attends over a learned CLS token and one token per
    signal; missing signals are left out with a key padding mask, so the
    output, the CLS token, depends only on the signals that are present.

    Args:
        feature_dim: Size of each token.
        n_layers: Transformer layers.
        n_heads: Attention heads.
        ff_dim: Hidden size of the feed-forward layers.
        dropout: Dropout rate in the transformer.

    Examples:
        >>> import torch
        >>> mixer = EpochMixer(feature_dim=32, n_heads=4)
        >>> z = torch.randn(2, 10, 4, 32)
        >>> missing = torch.tensor([[False, True, False, False], [False] * 4])
        >>> mixer(z, missing).shape
        torch.Size([2, 10, 32])
    """

    def __init__(
        self,
        feature_dim: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        ff_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=n_layers, enable_nested_tensor=False
        )
        self.cls = nn.Parameter(torch.randn(1, 1, feature_dim))

    def forward(self, z: torch.Tensor, missing: torch.Tensor) -> torch.Tensor:
        """Mixes the signals of each epoch.

        Args:
            z: A ``(batch, seq_len, n_signals, feature_dim)`` tensor.
            missing: A ``(batch, n_signals)`` bool tensor, True where a signal
                is missing. Every sample needs at least one signal.

        Returns:
            A ``(batch, seq_len, feature_dim)`` tensor.
        """
        batch, seq_len, n_signals, dim = z.shape
        tokens = z.reshape(batch * seq_len, n_signals, dim)
        tokens = torch.cat([self.cls.expand(len(tokens), -1, -1), tokens], dim=1)
        mask = torch.cat([torch.zeros_like(missing[:, :1]), missing], dim=1)
        mask = mask.repeat_interleave(seq_len, dim=0)
        out = self.transformer(tokens, src_key_padding_mask=mask)
        return out[:, 0].reshape(batch, seq_len, dim)


class _DilatedBlock(nn.Module):
    """Convolutions with dilations 1, 2, 4, ..., and a residual connection."""

    def __init__(
        self, feature_dim: int, kernel_size: int, n_dilations: int, dropout: float
    ):
        super().__init__()
        self.convs = nn.Sequential(
            *[
                _ConvLayer(
                    feature_dim, feature_dim, kernel_size, "layer", dilation=2**i
                )
                for i in range(n_dilations)
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.dropout(self.convs(x)) + x)


class SequenceMixer(nn.Module):
    """Mixes epoch features across the night with dilated convolutions.

    With the defaults, each block has a receptive field of 379 epochs (about
    three hours), and two blocks see most of a night.

    Args:
        feature_dim: Size of each epoch's feature vector.
        n_blocks: Dilated blocks.
        kernel_size: Kernel size of every convolution, odd.
        n_dilations: Convolutions per block, with dilations ``2**0`` to
            ``2**(n_dilations - 1)``.
        dropout: Dropout rate at the end of each block.

    Examples:
        >>> import torch
        >>> mixer = SequenceMixer(feature_dim=32)
        >>> mixer(torch.randn(2, 100, 32)).shape
        torch.Size([2, 100, 32])
    """

    def __init__(
        self,
        feature_dim: int = 128,
        n_blocks: int = 2,
        kernel_size: int = 7,
        n_dilations: int = 6,
        dropout: float = 0.1,
    ):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError(f"kernel_size must be odd, got {kernel_size}.")
        self.blocks = nn.Sequential(
            *[
                _DilatedBlock(feature_dim, kernel_size, n_dilations, dropout)
                for _ in range(n_blocks)
            ]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mixes a ``(batch, seq_len, feature_dim)`` tensor; same shape out."""
        return self.blocks(x.transpose(1, 2)).transpose(1, 2)


class Wav2Sleep(BaseModel):
    """wav2sleep: sleep staging from any set of cardio-respiratory signals.

    Paper: Jonathan F. Carter and Lionel Tarassenko. "wav2sleep: A Unified
    Multi-Modal Approach to Sleep Stage Classification from Physiological
    Signals." Proceedings of the 4th Machine Learning for Health Symposium,
    PMLR 259:186-202 (2025). https://proceedings.mlr.press/v259/carter25a.html

    A re-implementation following the authors' code
    (https://github.com/joncarter1/wav2sleep, MIT). Each input signal (e.g.
    ECG, PPG and the abdominal and thoracic respiratory effort, ABD and THX)
    has its own :class:`SignalEncoder`, which turns a whole night into one
    feature vector per 30 s epoch. For each epoch, an :class:`EpochMixer`
    fuses the features of whichever signals are present, and a
    :class:`SequenceMixer` mixes the fused features across the night before
    a linear layer classifies each epoch.

    Because the fusion only attends to the signals that are present, one
    model can be trained on, and applied to, any subset of its signals. In
    training, each signal of each sample is masked out with probability
    ``mask_probs[signal]`` (the paper's values are 0.7 for ABD and THX, 0.5
    for ECG and 0.1 for PPG); if all of a sample's signals are masked, one of
    its available ``backup_signals`` is kept instead. ``masking="subset"``
    instead keeps a uniformly random non-empty subset of the available
    signals, and ``masking="none"`` turns masking off. With ``flip_polarity``,
    each signal is also multiplied by -1 at random in training, as the
    polarity of ECG and respiratory leads varies between recordings.

    The dataset needs one input field per signal, each a ``(seq_len,
    epoch_len)`` float tensor per sample with ``epoch_len`` a power of two
    (the paper resamples ECG and PPG to 1024 samples per epoch and ABD and
    THX to 256), and one label, a ``(seq_len,)`` long tensor of class
    indices in which ``-1`` marks an epoch to ignore (unscored or padding).
    A signal a sample does not have is given as all NaN. The predictions of
    the scored epochs are flattened, so ``y_prob`` is ``(n_scored,
    n_classes)`` and ``y_true`` is ``(n_scored,)``, and
    :class:`~pyhealth.trainer.Trainer` scores every epoch as a multiclass
    label (use ``metrics=["accuracy", "cohen_kappa"]`` for the paper's
    metrics).

    Args:
        dataset: The dataset to train the model.
        n_classes: Number of sleep stages. Default is 4 (wake, light, deep,
            REM), as in the paper.
        feature_dim: Size of the epoch features. Default is 128.
        encoder_channels: Channels of each signal encoder's first block.
            Default is 16.
        encoder_max_channels: Most channels of any encoder block. Default
            is 128.
        n_mixer_layers: Transformer layers of the epoch mixer. Default is 2.
        n_heads: Attention heads of the epoch mixer. Default is 8.
        mixer_ff_dim: Feed-forward size of the epoch mixer. Default is 512.
        n_sequence_blocks: Dilated blocks of the sequence mixer. Default
            is 2.
        kernel_size: Kernel size of the sequence mixer. Default is 7.
        n_dilations: Convolutions per sequence mixer block. Default is 6.
        dropout: Dropout rate of both mixers. Default is 0.1.
        masking: ``"fixed"`` (per-signal ``mask_probs``), ``"subset"``
            (a uniformly random non-empty subset) or ``"none"``. Default
            is ``"fixed"``.
        mask_probs: Masking probability of each signal, by input field.
            Fields not given use :data:`DEFAULT_MASK_PROBS` if named there,
            else 0.5.
        backup_signals: Signals kept when masking would remove every signal
            of a sample. Default is ``("ecg", "ppg")``; if a sample has none
            of them, any available signal is kept.
        flip_polarity: Whether to randomly invert signals in training.
            Default is True.

    Examples:
        >>> import numpy as np
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import Wav2Sleep
        >>> samples = [
        ...     {
        ...         "patient_id": str(i),
        ...         "ecg": np.random.randn(8, 64).astype("float32"),
        ...         "thx": np.random.randn(8, 16).astype("float32"),
        ...         "label": np.array([0, 1, 1, 2, 2, 3, -1, -1]),
        ...     }
        ...     for i in range(2)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"ecg": "tensor", "thx": "tensor"},
        ...     output_schema={"label": ("tensor", {"dtype": torch.long})},
        ... )
        >>> model = Wav2Sleep(dataset=dataset, feature_dim=32, n_heads=4)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> output = model(**batch)
        >>> output["y_prob"].shape
        torch.Size([12, 4])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_classes: int = 4,
        feature_dim: int = 128,
        encoder_channels: int = 16,
        encoder_max_channels: int = 128,
        n_mixer_layers: int = 2,
        n_heads: int = 8,
        mixer_ff_dim: int = 512,
        n_sequence_blocks: int = 2,
        kernel_size: int = 7,
        n_dilations: int = 6,
        dropout: float = 0.1,
        masking: Literal["fixed", "subset", "none"] = "fixed",
        mask_probs: Mapping[str, float] | None = None,
        backup_signals: Sequence[str] = ("ecg", "ppg"),
        flip_polarity: bool = True,
    ):
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1:
            raise ValueError(f"Wav2Sleep needs one label field, got {self.label_keys}.")
        if masking not in ("fixed", "subset", "none"):
            raise ValueError(
                f"masking must be 'fixed', 'subset' or 'none', got {masking!r}."
            )
        self.label_key = self.label_keys[0]
        self.signal_keys = list(self.feature_keys)
        self.n_classes = n_classes
        self.feature_dim = feature_dim
        self.masking = masking
        self.flip_polarity = flip_polarity
        self.mask_probs = {
            key: DEFAULT_MASK_PROBS.get(key, 0.5) for key in self.signal_keys
        }
        self.mask_probs.update(mask_probs or {})
        unknown = set(self.mask_probs) - set(self.signal_keys)
        if unknown:
            raise ValueError(f"mask_probs has fields that are not inputs: {unknown}.")
        self.backup_signals = [key for key in backup_signals if key in self.signal_keys]
        self._label_processor = MultiClassLabelProcessor(labels=n_classes)

        self.encoders = nn.ModuleDict()
        seq_lens = set()
        for key in self.signal_keys:
            shape = tuple(dataset[0][key].shape)
            if len(shape) != 2:
                raise ValueError(
                    f"'{key}' must be a (seq_len, epoch_len) tensor per sample, "
                    f"got shape {shape}."
                )
            seq_lens.add(shape[0])
            self.encoders[key] = SignalEncoder(
                epoch_len=shape[1],
                feature_dim=feature_dim,
                initial_channels=encoder_channels,
                max_channels=encoder_max_channels,
            )
        if len(seq_lens) != 1:
            raise ValueError(
                f"All signals must have the same number of epochs, got {seq_lens}."
            )
        self.epoch_mixer = EpochMixer(
            feature_dim, n_mixer_layers, n_heads, mixer_ff_dim, dropout
        )
        self.sequence_mixer = SequenceMixer(
            feature_dim, n_sequence_blocks, kernel_size, n_dilations, dropout
        )
        self.fc = nn.Linear(feature_dim, n_classes)

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """The per-epoch label kind used by :class:`~pyhealth.trainer.Trainer`.

        The label is a ``"tensor"`` of one class per epoch, which is not a
        label processor. Wav2Sleep flattens the outputs of the scored epochs
        and supplies a multiclass label processor for them, so the Trainer
        scores every epoch (accuracy, Cohen's kappa, ...).
        """
        return {self.label_key: self._label_processor}

    def _mask(self, missing: torch.Tensor) -> torch.Tensor:
        """Samples which available signals to drop in a training step.

        Args:
            missing: A ``(batch, n_signals)`` bool tensor, True where a signal
                is missing.

        Returns:
            ``missing`` with the dropped signals set to True. Every sample
            keeps at least one signal.
        """
        available = ~missing
        if self.masking == "fixed":
            probs = torch.tensor(
                [self.mask_probs[key] for key in self.signal_keys],
                device=missing.device,
            )
            keep = available & (torch.rand_like(available, dtype=torch.float) >= probs)
        else:
            keep = available & (torch.rand_like(available, dtype=torch.float) < 0.5)
            for _ in range(100):
                empty = ~keep.any(dim=1)
                if not empty.any():
                    break
                redraw = torch.rand_like(keep[empty], dtype=torch.float) < 0.5
                keep[empty] = available[empty] & redraw
        empty = ~keep.any(dim=1)
        if empty.any():
            backup = torch.tensor(
                [key in self.backup_signals for key in self.signal_keys],
                device=missing.device,
            )
            candidates = available[empty] & backup
            no_backup = ~candidates.any(dim=1)
            candidates[no_backup] = available[empty][no_backup]
            chosen = torch.multinomial(candidates.float(), 1).squeeze(1)
            keep[empty] = nn.functional.one_hot(chosen, len(self.signal_keys)).bool()
        return ~keep

    def encode(
        self, signals: dict[str, torch.Tensor], missing: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        """Runs the network on a batch of nights.

        Args:
            signals: One ``(batch, seq_len, epoch_len)`` tensor per signal,
                without NaN.
            missing: A ``(batch, n_signals)`` bool tensor, True where a signal
                is missing (in the order of :attr:`signal_keys`).

        Returns:
            A dict with ``embed``, the ``(batch, seq_len, feature_dim)``
            sequence features, and ``logit``, ``(batch, seq_len, n_classes)``.
        """
        z = torch.stack(
            [self.encoders[key](signals[key]) for key in self.signal_keys], dim=2
        )
        h = self.sequence_mixer(self.epoch_mixer(z, missing))
        return {"embed": h, "logit": self.fc(h)}

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: A batch: one ``(batch, seq_len, epoch_len)`` tensor per
                signal (all NaN where a signal is missing) and the
                ``(batch, seq_len)`` labels, ``-1`` where an epoch is not
                scored. Two optional keys: ``use_signals``, a list of signal
                names; every other signal is treated as missing, e.g. to
                evaluate on a subset. ``embed``: if True, also return the
                sequence features.

        Returns:
            A dict with ``loss``, and ``y_prob`` and ``logit`` of shape
            ``(n_scored, n_classes)`` and ``y_true`` of shape ``(n_scored,)``
            over the epochs whose label is not ``-1``. With ``embed=True``,
            also ``embed``, the ``(n_scored, feature_dim)`` sequence features.

        Raises:
            ValueError: If ``use_signals`` names an unknown signal, a sample
                has no available signal, or a label is ``>= n_classes``.
        """
        use_signals = kwargs.get("use_signals")
        if use_signals is not None:
            unknown = set(use_signals) - set(self.signal_keys)
            if unknown:
                raise ValueError(
                    f"Unknown signals in use_signals: {sorted(unknown)}. "
                    f"The model's signals are {list(self.signal_keys)}."
                )
        signals, missing = {}, []
        for key in self.signal_keys:
            x = kwargs[key].to(self.device).float()
            absent = ~torch.isfinite(x).flatten(1).any(dim=1)
            if use_signals is not None and key not in use_signals:
                absent = torch.ones_like(absent)
            x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
            if self.training and self.flip_polarity:
                sign = torch.randint(0, 2, (len(x), 1, 1), device=x.device) * 2 - 1
                x = x * sign
            signals[key] = x
            missing.append(absent)
        missing = torch.stack(missing, dim=1)
        if missing.all(dim=1).any():
            raise ValueError("Every sample needs at least one available signal.")
        if self.training and self.masking != "none":
            missing = self._mask(missing)

        out = self.encode(signals, missing)
        y_true = kwargs[self.label_key].to(self.device).flatten()
        scored = y_true >= 0
        logits = out["logit"].flatten(0, 1)[scored]
        y_true = y_true[scored]
        if len(y_true) and int(y_true.max()) >= self.n_classes:
            raise ValueError(
                f"Label {int(y_true.max())} is out of range for "
                f"n_classes={self.n_classes}."
            )
        if len(y_true):
            loss = self._label_processor.loss(logits, y_true)
        else:
            loss = out["logit"].sum() * 0.0
        results = {
            "loss": loss,
            "y_prob": self._label_processor.activation(logits),
            "y_true": y_true,
            "logit": logits,
        }
        if kwargs.get("embed", False):
            results["embed"] = out["embed"].flatten(0, 1)[scored]
        return results
