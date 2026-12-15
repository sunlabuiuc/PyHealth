from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.processors import LabelProcessor, MultiClassLabelProcessor

from .base_model import BaseModel


class _ConvBN(nn.Module):
    """Convolution with "same" padding, ReLU, then BatchNorm (the reference order)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels, out_channels, kernel_size, padding="same", dilation=dilation
        )
        self.bn = nn.BatchNorm1d(out_channels, eps=1e-3, momentum=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(F.relu(self.conv(x)))


def _upsample(x: torch.Tensor, length: int) -> torch.Tensor:
    """Linear interpolation to ``length`` (TensorFlow's bilinear resize, half-pixel)."""
    return F.interpolate(x, size=length, mode="linear", align_corners=False)


def _per_epoch_mean(x: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Averages ``(batch, channels, length)`` over each epoch's span: ``(batch, channels, seq_len)``.

    The spans are those of ``F.adaptive_avg_pool1d``, which MPS does not
    support when ``seq_len`` does not divide ``length``.
    """
    length = x.shape[-1]
    if length % seq_len == 0:
        return x.view(*x.shape[:-1], seq_len, length // seq_len).mean(dim=-1)
    starts = [j * length // seq_len for j in range(seq_len)]
    ends = [-(-(j + 1) * length // seq_len) for j in range(seq_len)]
    weights = torch.zeros(seq_len, length, dtype=x.dtype, device=x.device)
    for j, (start, end) in enumerate(zip(starts, ends)):
        weights[j, start:end] = 1.0 / (end - start)
    return x @ weights.T


class _UUnit(nn.Module):
    """U-unit: a small U-Net of depth ``depth`` with a residual connection.

    The first convolution maps the input to ``filters`` channels; the encoder
    and decoder in between use ``inner_filters``; the output has ``filters``
    channels and is added to the first convolution's output.
    """

    def __init__(
        self,
        in_channels: int,
        filters: int,
        inner_filters: int,
        depth: int,
        kernel_size: int,
        pool_size: int,
    ):
        super().__init__()
        self.pool_size = pool_size
        self.first = _ConvBN(in_channels, filters, kernel_size)
        self.encoder = nn.ModuleList(
            _ConvBN(filters if d == 0 else inner_filters, inner_filters, kernel_size)
            for d in range(depth - 1)
        )
        self.bottom = _ConvBN(inner_filters, inner_filters, kernel_size)
        self.decoder = nn.ModuleList(
            _ConvBN(2 * inner_filters, filters if d == 1 else inner_filters, kernel_size)
            for d in range(depth - 1, 0, -1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first = h = self.first(x)
        skips = []
        for d, conv in enumerate(self.encoder):
            h = conv(h)
            skips.append(h)
            if d != len(self.encoder) - 1:
                h = F.max_pool1d(h, self.pool_size)
        h = self.bottom(h)
        for conv in self.decoder:
            skip = skips.pop()
            h = conv(torch.cat([_upsample(h, skip.shape[-1]), skip], dim=1))
        return h + first


class _MSE(nn.Module):
    """Multi-scale extraction: dilated convolutions, concatenated, then a bottleneck."""

    def __init__(self, in_channels: int, filters: int, kernel_size: int, dilations: Sequence[int]):
        super().__init__()
        self.branches = nn.ModuleList(
            _ConvBN(in_channels, filters, kernel_size, dilation=d) for d in dilations
        )
        self.down1 = nn.Conv1d(len(dilations) * filters, 2 * filters, kernel_size, padding="same")
        self.down2 = nn.Conv1d(2 * filters, filters, kernel_size, padding="same")
        self.bn = nn.BatchNorm1d(filters, eps=1e-3, momentum=0.01)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.bn(F.relu(self.down2(F.relu(self.down1(h)))))


class _Stream(nn.Module):
    """One stream: the U-unit encoder, its MSE modules and the U-unit decoder."""

    def __init__(
        self,
        in_channels: int,
        filters: Sequence[int],
        inner_filters: int,
        mse_filters: Sequence[int],
        kernel_size: int,
        pools: Sequence[int],
        dilations: Sequence[int],
        depth: int,
    ):
        super().__init__()
        n_units = len(pools)
        self.pools = pools
        reduced = [f // 2 for f in filters[:n_units]]
        self.encoder = nn.ModuleList()
        self.reduce = nn.ModuleList()
        channels = in_channels
        for i in range(n_units):
            self.encoder.append(
                _UUnit(channels, filters[i], inner_filters, depth, kernel_size, pools[i])
            )
            self.reduce.append(nn.Conv1d(filters[i], reduced[i], 1))
            channels = reduced[i]
        self.mse = nn.ModuleList(
            _MSE(reduced[i], mse_filters[i], kernel_size, dilations) for i in range(n_units)
        )
        self.decoder = nn.ModuleList()
        self.decoder_reduce = nn.ModuleList()
        channels = mse_filters[n_units - 1]
        for i in range(n_units - 2, -1, -1):
            self.decoder.append(
                _UUnit(
                    channels + mse_filters[i],
                    filters[i],
                    inner_filters,
                    depth,
                    kernel_size,
                    pools[i],
                )
            )
            if i > 0:
                self.decoder_reduce.append(nn.Conv1d(filters[i], reduced[i], 1))
                channels = reduced[i]

    def forward(
        self, h: torch.Tensor
    ) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        """Returns the decoder output and the encoder and MSE outputs of each level."""
        levels = []
        for i, (unit, reduce) in enumerate(zip(self.encoder, self.reduce)):
            if i > 0:
                h = F.max_pool1d(h, self.pools[i - 1])
            h = F.relu(reduce(unit(h)))
            levels.append(h)
        multi_scale = [mse(level) for mse, level in zip(self.mse, levels)]

        h = multi_scale[-1]
        reduces = iter(self.decoder_reduce)
        for unit, i in zip(self.decoder, range(len(self.pools) - 2, -1, -1)):
            skip = multi_scale[i]
            h = unit(torch.cat([_upsample(h, skip.shape[-1]), skip], dim=1))
            if i > 0:
                h = F.relu(next(reduces)(h))
        return h, levels, multi_scale


class _MMA(nn.Module):
    """Multimodal attention: fuses two streams, then reweights the channels.

    ``a + b + a * b`` (paper, Eq. 7), then squeeze-and-excitation channel
    attention: the time average through two linear layers, with ReLU and
    sigmoid (Eqs. 8-9).
    """

    def __init__(self, channels: int):
        super().__init__()
        self.squeeze = nn.Linear(channels, channels // 4)
        self.excite = nn.Linear(channels // 4, channels)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        fused = a + b + a * b
        weights = torch.sigmoid(self.excite(F.relu(self.squeeze(fused.mean(dim=-1)))))
        return fused * weights.unsqueeze(-1)


_STREAM_MODULES = ("encoder.", "reduce.", "mse.", "decoder.", "decoder_reduce.")


def _load_single_stream_keys(state_dict, prefix, *args):
    """Loads checkpoints saved before the stream modules moved into ``streams.0``."""
    for key in list(state_dict):
        name = key[len(prefix) :]
        if key.startswith(prefix) and name.startswith(_STREAM_MODULES):
            state_dict[f"{prefix}streams.0.{name}"] = state_dict.pop(key)


class SalientSleepNet(BaseModel):
    """SalientSleepNet: a nested U-structure for sequence-to-sequence sleep staging.

    Paper: Ziyu Jia, Youfang Lin, Jing Wang, Xuehui Wang, Peiyi Xie, and
    Yingbin Zhang. "SalientSleepNet: Multimodal Salient Wave Detection
    Network for Sleep Staging." IJCAI 2021, pp. 2614-2620.
    https://arxiv.org/abs/2105.13864

    Rebuilt in PyTorch from the paper and the layout of the authors' Keras
    code (https://github.com/ziyujia/SalientSleepNet). By default it is the
    single-stream model of one EEG channel, as used by SleepKD (Liang et al.,
    IJCAI 2023); with ``two_stream=True`` it is the paper's two-stream model
    of an EEG and an EOG channel. The epochs of a sequence are joined into
    one signal of ``seq_len * epoch_len`` points. Each stream goes through:

    - an encoder of ``n_units`` U-units, each a small U-Net of depth
      ``depth`` with a residual connection, followed by a 1x1 convolution
      halving its channels and, between units, max-pooling;
    - one multi-scale extraction (MSE) module per encoder level: dilated
      convolutions (rates ``dilations``) concatenated and narrowed by two
      convolutions;
    - a decoder of ``n_units - 1`` U-units, each reading the upsampled
      output of the level below and the MSE output of its own level.

    With two streams, the multimodal attention module (MMA) fuses their
    decoder outputs ``a`` and ``b`` into ``a + b + a * b`` and reweights its
    channels with squeeze-and-excitation attention (paper, Eqs. 7-9). Then a
    1x1 convolution with tanh, an average over the points of each epoch and
    a convolution over the epochs give ``n_classes`` scores.

    As in the authors' code, convolutions have "same" padding. Those of the
    U-units and the dilated MSE branches are followed by ReLU and then
    BatchNorm; the two that narrow each MSE module's output are followed by
    ReLU, with BatchNorm after the second; the 1x1 convolutions that halve
    the U-unit outputs have ReLU only. Upsampling is linear. The defaults
    are the paper's hyperparameters (filters 16 to 256, kernel 5, max-pool
    sizes 10, 8, 6 and 4, dilation rates 1 to 4, U-unit depth 4). Neither
    paper gives the U-units' inner filters or the MSE filters: with 8 and 16,
    the 5-unit model has 484,157 parameters counted as Keras does (with
    BatchNorm's running statistics), near the 474,662 of the SleepKD
    teacher (Table 4), and the two-stream model 967,785, near the paper's
    948,795.

    ``n_units`` sizes the model for SleepKD, which counts U-units and MSE
    modules: its teacher has 5, its teacher assistant 3 and its student 2.
    The smaller models here keep the first ``n_units`` levels of the teacher
    (108,925 and 55,165 parameters, counted as above); the paper's student
    has 120,181 and the paper does not say how it was made smaller.

    For SleepKD, U-units carry epoch-level and MSE modules sequence-level
    knowledge (Liang et al., Section 5.3). :meth:`encode` returns as
    ``epoch_feature`` the outputs of the encoder's U-units (after the 1x1
    convolution), and as ``sequence_feature`` the outputs of the MSE
    modules, each averaged over every epoch's span of its level and
    concatenated over the levels (and over the two streams, EEG first).

    The dataset needs one input, a ``(seq_len, n_channels, epoch_len)`` float
    tensor per sample, and one label, a ``(seq_len,)`` long tensor of class
    indices, as produced by
    :class:`~pyhealth.tasks.SleepStagingSequenceSleepEDF`. A single stream
    reads all ``n_channels`` channels together; two streams need channel 0
    to be the EEG and channel 1 the EOG, as given by that task with
    ``channel=["EEG Fpz-Cz", "EOG horizontal"]``. The per-epoch
    predictions are flattened, so ``y_prob`` is ``(batch * seq_len,
    n_classes)`` and ``y_true`` is ``(batch * seq_len,)``, and
    :class:`~pyhealth.trainer.Trainer` scores every epoch as a multiclass
    label.

    Args:
        dataset: The dataset to train the model.
        n_classes: Number of sleep stages. Default is 5 (W, N1, N2, N3, REM).
        n_units: Number of encoder U-units and MSE modules. Default is 5.
        filters: Channels of the U-units of each level. Default is
            ``(16, 32, 64, 128, 256)``.
        inner_filters: Channels inside the U-units. Default is 8.
        mse_filters: Channels of the MSE modules, one number for every level
            or one per level. Default is 16.
        kernel_size: Kernel size of the convolutions. Default is 5.
        pool_sizes: Max-pooling size of each level, inside its U-units and
            after it; levels past the end use the last one. Default is
            ``(10, 8, 6, 4)``.
        dilations: Dilation rates of the MSE modules. Default is
            ``(1, 2, 3, 4)``.
        depth: Depth of the U-units. Default is 4.
        class_weights: Optional weights of the stages in the cross-entropy;
            the paper uses ``(1.0, 1.8, 1.0, 1.2, 1.25)``. Default is None
            (unweighted).
        two_stream: Whether to run the EEG (channel 0) and the EOG (channel 1)
            through separate streams fused by the multimodal attention
            module. Default is False (one stream).

    Examples:
        >>> import numpy as np
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import SalientSleepNet
        >>> samples = [
        ...     {
        ...         "patient_id": str(i),
        ...         "signal": np.random.randn(4, 1, 3000).astype("float32"),
        ...         "label": np.array([0, 1, 2, 4]),
        ...     }
        ...     for i in range(2)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"signal": "tensor"},
        ...     output_schema={"label": ("tensor", {"dtype": torch.long})},
        ... )
        >>> model = SalientSleepNet(dataset=dataset, n_units=2)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> output = model(**batch)
        >>> output["y_prob"].shape
        torch.Size([8, 5])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        n_classes: int = 5,
        n_units: int = 5,
        filters: Sequence[int] = (16, 32, 64, 128, 256),
        inner_filters: int = 8,
        mse_filters: int | Sequence[int] = 16,
        kernel_size: int = 5,
        pool_sizes: Sequence[int] = (10, 8, 6, 4),
        dilations: Sequence[int] = (1, 2, 3, 4),
        depth: int = 4,
        class_weights: Sequence[float] | None = None,
        two_stream: bool = False,
    ):
        super().__init__(dataset=dataset)
        if len(self.feature_keys) != 1 or len(self.label_keys) != 1:
            raise ValueError(
                "SalientSleepNet needs one input and one label field, got inputs "
                f"{self.feature_keys} and labels {self.label_keys}."
            )
        if n_units < 2:
            raise ValueError(f"n_units must be at least 2, got {n_units}.")
        if len(filters) < n_units:
            raise ValueError(
                f"filters needs one entry per unit ({n_units}), got {list(filters)}."
            )
        if depth < 2:
            raise ValueError(f"depth must be at least 2, got {depth}.")
        if isinstance(mse_filters, int):
            mse_filters = [mse_filters] * n_units
        if len(mse_filters) < n_units:
            raise ValueError(
                f"mse_filters needs one entry per unit ({n_units}), got {list(mse_filters)}."
            )
        if class_weights is not None and len(class_weights) != n_classes:
            raise ValueError(
                f"class_weights needs {n_classes} entries, got {len(class_weights)}."
            )
        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self.n_classes = n_classes
        self.n_units = n_units
        self._label_processor = MultiClassLabelProcessor(labels=n_classes)
        if class_weights is None:
            self.class_weights = None
        else:
            self.register_buffer(
                "class_weights", torch.tensor(class_weights, dtype=torch.float)
            )

        shape = tuple(dataset[0][self.feature_key].shape)
        if len(shape) != 3:
            raise ValueError(
                f"'{self.feature_key}' must be a (seq_len, n_channels, epoch_len) "
                f"tensor per sample, got shape {shape}."
            )
        seq_len, in_channels, epoch_len = shape
        pools = [pool_sizes[min(i, len(pool_sizes) - 1)] for i in range(n_units)]
        length = seq_len * epoch_len
        for i in range(n_units):
            # the deepest point inside a U-unit is depth - 2 poolings down
            if length // pools[i] ** (depth - 2) < 1:
                raise ValueError(
                    f"A {seq_len}-epoch input is too short for {n_units} units: "
                    f"level {i + 1} has {length} points, fewer than its U-unit "
                    f"pools away. Use fewer units or smaller pool_sizes."
                )
            length //= pools[i]
        self.pools = pools

        if two_stream and in_channels != 2:
            raise ValueError(
                f"two_stream needs 2 channels (EEG, EOG) per epoch, got {in_channels}."
            )
        self.two_stream = two_stream
        self.streams = nn.ModuleList(
            _Stream(
                1 if two_stream else in_channels,
                filters,
                inner_filters,
                mse_filters,
                kernel_size,
                pools,
                dilations,
                depth,
            )
            for _ in range(2 if two_stream else 1)
        )
        self.mma = _MMA(filters[0]) if two_stream else None
        self.head = nn.Conv1d(filters[0], filters[0], 1)
        self.classifier = nn.Conv1d(filters[0], n_classes, kernel_size, padding="same")
        n_streams = len(self.streams)
        self.epoch_dim = n_streams * sum(f // 2 for f in filters[:n_units])
        self.sequence_dim = n_streams * sum(mse_filters[:n_units])
        self._register_load_state_dict_pre_hook(_load_single_stream_keys)

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """The per-epoch label kind used by :class:`~pyhealth.trainer.Trainer`.

        The label is a ``"tensor"`` of one class per epoch, which is not a
        label processor. SalientSleepNet flattens its per-epoch outputs and
        supplies a multiclass label processor for them, so the Trainer scores
        every epoch (accuracy, macro-F1, ...).
        """
        return {self.label_key: self._label_processor}

    def encode(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """Runs the network on a batch of epoch sequences.

        Args:
            x: A ``(batch, seq_len, n_channels, epoch_len)`` signal.

        Returns:
            A dict with ``epoch_feature`` ``(batch, seq_len, epoch_dim)``, the
            encoder U-unit outputs; ``sequence_feature`` ``(batch, seq_len,
            sequence_dim)``, the MSE outputs (both averaged per epoch and
            concatenated over levels, see the class docstring); and ``logit``
            ``(batch, seq_len, n_classes)``.
        """
        batch, seq_len, n_channels, epoch_len = x.shape
        h = x.permute(0, 2, 1, 3).reshape(batch, n_channels, seq_len * epoch_len)
        inputs = h.split(1, dim=1) if self.two_stream else [h]
        outputs, levels, multi_scale = [], [], []
        for stream, stream_input in zip(self.streams, inputs):
            out, stream_levels, stream_multi_scale = stream(stream_input)
            outputs.append(out)
            levels += stream_levels
            multi_scale += stream_multi_scale
        h = self.mma(*outputs) if self.two_stream else outputs[0]

        h = torch.tanh(self.head(h))
        h = h.view(batch, -1, seq_len, epoch_len).mean(dim=-1)
        logit = self.classifier(h).transpose(1, 2)

        def per_epoch(features):
            pooled = [_per_epoch_mean(f, seq_len) for f in features]
            return torch.cat(pooled, dim=1).transpose(1, 2)

        return {
            "epoch_feature": per_epoch(levels),
            "sequence_feature": per_epoch(multi_scale),
            "logit": logit,
        }

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Returns:
            A dict with ``loss``, ``y_prob`` and ``logit`` of shape
            ``(batch * seq_len, n_classes)``, and ``y_true`` of shape
            ``(batch * seq_len,)``. With ``embed=True``, also ``embed``, the
            ``(batch * seq_len, sequence_dim)`` sequence features.
        """
        x = kwargs[self.feature_key].to(self.device)
        out = self.encode(x)
        logits = out["logit"].flatten(0, 1)
        y_true = kwargs[self.label_key].to(self.device).flatten()
        if self.class_weights is None:
            loss = self._label_processor.loss(logits, y_true)
        else:
            loss = F.cross_entropy(logits, y_true, weight=self.class_weights)
        results = {
            "loss": loss,
            "y_prob": self._label_processor.activation(logits),
            "y_true": y_true,
            "logit": logits,
        }
        if kwargs.get("embed", False):
            results["embed"] = out["sequence_feature"].flatten(0, 1)
        return results
