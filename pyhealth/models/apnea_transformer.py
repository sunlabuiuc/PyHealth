"""Multimodal transformer for pediatric sleep apnea detection.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

:class:`ApneaTransformer` classifies a 30 second window of a sleep study, as
produced by :class:`~pyhealth.tasks.SleepApneaDetection`, as containing an
apnea or hypopnea or not. Its input is the task's ``signal``: one channel per
modality (EOG, EEG, airflow, SpO2, CO2) plus the R-R interval and R-peak
amplitude from the ECG, or any subset of them.

The model has four steps:

1. :class:`ChannelNormalization` standardizes each channel with a mean and
   standard deviation computed once from the training windows, because the
   channels keep their own units (microvolts, percent, seconds).
2. :class:`PatchEmbedding` cuts the window into equal patches in time (30
   patches of one second by default) and projects each patch, all channels
   together, to an embedding.
3. :class:`ApneaTransformerEncoder` runs a transformer encoder over the
   sequence of patch embeddings.
4. :class:`ApneaClassificationHead` flattens the encoded patches and maps
   them to one logit.

Because the channels are mixed in the first projection, a missing modality
has to be filled in before the model sees it; the ablations of
:mod:`pyhealth.tasks.sleep_apnea_ablations` fill it with the training mean.
"""

from collections.abc import Iterable

import numpy as np
import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.processors import BinaryLabelProcessor, TensorProcessor


class ChannelNormalization(nn.Module):
    """Standardize each channel with fixed statistics from training windows.

    The channels of a sleep study window have very different scales (EEG in
    microvolts, SpO2 near 97 percent, R-R intervals near 0.6 seconds), so
    without this step the channels with large values dominate the patch
    projection. The mean and standard deviation of each channel are computed
    once by :meth:`fit` and stored as buffers, so they are saved and loaded
    with the model's weights and are not trained.

    Args:
        num_channels: Number of input channels.
        eps: A channel whose standard deviation is at most ``eps`` is only
            centered, not scaled, so a constant channel does not divide by
            zero.

    Raises:
        ValueError: If ``num_channels`` is not a positive integer or ``eps``
            is negative.

    Example:
        >>> norm = ChannelNormalization(num_channels=2)
        >>> norm.fit([torch.tensor([[1.0, 3.0], [100.0, 300.0]])])
        >>> norm(torch.tensor([[[1.0, 3.0], [100.0, 300.0]]]))
        tensor([[[-1.,  1.],
                 [-1.,  1.]]])
    """

    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels <= 0
        ):
            raise ValueError(
                f"num_channels must be a positive integer, got {num_channels!r}."
            )
        if not eps >= 0:
            raise ValueError(f"eps must be non-negative, got {eps!r}.")
        self.num_channels = num_channels
        self.eps = float(eps)
        self.register_buffer("mean", torch.zeros(1, num_channels, 1))
        self.register_buffer("std", torch.ones(1, num_channels, 1))

    @torch.no_grad()
    def fit(self, signals: Iterable[torch.Tensor]) -> None:
        """Set the statistics from windows of shape ``(num_channels, n_times)``.

        Args:
            signals: Windows, or batches of shape
                ``(batch_size, num_channels, n_times)``.

        Raises:
            ValueError: If a window has the wrong number of channels or no
                window is given.
        """
        count = 0
        total = torch.zeros(self.num_channels, dtype=torch.float64)
        squares = torch.zeros(self.num_channels, dtype=torch.float64)
        for signal in signals:
            values = torch.as_tensor(signal, dtype=torch.float64)
            if values.ndim == 2:
                values = values.unsqueeze(0)
            if values.ndim != 3 or values.shape[1] != self.num_channels:
                raise ValueError(
                    f"Expected windows with {self.num_channels} channels, got "
                    f"shape {tuple(signal.shape)}; set num_channels to match "
                    "the task's channels."
                )
            values = values.transpose(0, 1).reshape(self.num_channels, -1)
            count += values.shape[1]
            total += values.sum(dim=1)
            squares += values.square().sum(dim=1)
        if count == 0:
            raise ValueError("Normalization needs at least one window to fit.")
        mean = total / count
        std = (squares / count - mean.square()).clamp(min=0).sqrt()
        std = torch.where(std > self.eps, std, torch.ones_like(std))
        self.mean.copy_(mean.view(1, -1, 1))
        self.std.copy_(std.view(1, -1, 1))

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Return ``(signal - mean) / std`` per channel.

        Args:
            signal: Tensor of shape ``(batch_size, num_channels, n_times)``.

        Returns:
            The standardized tensor, of the same shape.

        Raises:
            ValueError: If the tensor rank or channel count is invalid.
        """
        if signal.ndim != 3 or signal.shape[1] != self.num_channels:
            raise ValueError(
                f"Expected signal shape (batch_size, {self.num_channels}, "
                f"n_times), got {tuple(signal.shape)}."
            )
        return (signal - self.mean) / self.std


class PatchEmbedding(nn.Module):
    """Project equal, non-overlapping patches of a multichannel signal.

    Args:
        num_channels: Number of input channels.
        signal_length: Number of time samples per channel.
        num_patches: Number of temporal patches per signal.
        embedding_dim: Number of features per output patch.

    Raises:
        ValueError: If any argument is not a positive integer or
            ``signal_length`` is not divisible by ``num_patches``.

    Example:
        >>> embed = PatchEmbedding(num_channels=3, signal_length=1920, num_patches=30)
        >>> embed(torch.zeros(2, 3, 1920)).shape  # 30 patches of 64 samples
        torch.Size([2, 30, 32])
    """

    def __init__(
        self,
        num_channels: int = 7,
        signal_length: int = 1920,
        num_patches: int = 30,
        embedding_dim: int = 32,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_channels", num_channels),
            ("signal_length", signal_length),
            ("num_patches", num_patches),
            ("embedding_dim", embedding_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if signal_length % num_patches:
            raise ValueError(
                f"signal_length ({signal_length}) must be divisible by "
                f"num_patches ({num_patches})."
            )

        self.num_channels = num_channels
        self.signal_length = signal_length
        self.patch_length = signal_length // num_patches
        self.projection = nn.Linear(num_channels * self.patch_length, embedding_dim)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        """Embed each temporal patch using all its channels.

        Args:
            signal: Tensor of shape ``(batch_size, num_channels, signal_length)``.

        Returns:
            Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Raises:
            TypeError: If ``signal`` is not a tensor.
            ValueError: If the tensor rank, channel count, or length is invalid.
        """
        if not isinstance(signal, torch.Tensor):
            raise TypeError("signal must be a torch.Tensor.")
        expected_dims = (self.num_channels, self.signal_length)
        if signal.ndim != 3 or signal.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected signal shape (batch_size, {self.num_channels}, "
                f"{self.signal_length}), got {tuple(signal.shape)}."
            )

        # Group the channels within each temporal patch before flattening.
        patches = signal.unfold(-1, self.patch_length, self.patch_length)
        patches = patches.transpose(1, 2).flatten(start_dim=2)
        return self.projection(patches)


class ApneaTransformerEncoder(nn.Module):
    """Encode a sequence of embedded signal patches.

    Args:
        embedding_dim: Number of features per patch.
        num_heads: Number of attention heads per layer.
        num_layers: Number of transformer encoder layers.
        feedforward_dim: Hidden dimension of each feedforward network.
        dropout: Dropout probability in the encoder layers.
        num_patches: Number of patches per signal.
        use_positional_embedding: Whether to learn an embedding per patch position.

    Raises:
        ValueError: If any dimension or count is not a positive integer,
            ``embedding_dim`` is not divisible by ``num_heads``, or
            ``dropout`` is not a probability.
        TypeError: If ``use_positional_embedding`` is not a boolean.

    Example:
        >>> encoder = ApneaTransformerEncoder(embedding_dim=32, num_layers=2)
        >>> encoder(torch.zeros(2, 30, 32)).shape
        torch.Size([2, 30, 32])
    """

    def __init__(
        self,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 5,
        feedforward_dim: int = 128,
        dropout: float = 0.25,
        num_patches: int = 30,
        use_positional_embedding: bool = False,
    ) -> None:
        super().__init__()
        for name, value in (
            ("embedding_dim", embedding_dim),
            ("num_heads", num_heads),
            ("num_layers", num_layers),
            ("feedforward_dim", feedforward_dim),
            ("num_patches", num_patches),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if embedding_dim % num_heads:
            raise ValueError(
                f"embedding_dim ({embedding_dim}) must be divisible by "
                f"num_heads ({num_heads})."
            )
        if isinstance(dropout, bool) or not (
            isinstance(dropout, (int, float)) and 0 <= dropout <= 1
        ):
            raise ValueError(f"dropout must be in [0, 1], got {dropout!r}.")
        if not isinstance(use_positional_embedding, bool):
            raise TypeError("use_positional_embedding must be a boolean.")

        self.num_patches = num_patches
        self.embedding_dim = embedding_dim
        self.positional_embedding = None
        if use_positional_embedding:
            self.positional_embedding = nn.Parameter(
                torch.empty(1, num_patches, embedding_dim)
            )
            nn.init.normal_(self.positional_embedding, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=False,
        )
        self.encoder = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        # Draw fresh weights for each clone and retain the default biases and norms.
        for encoder_layer in self.encoder.layers:
            nn.init.xavier_uniform_(encoder_layer.self_attn.in_proj_weight)
            nn.init.xavier_uniform_(encoder_layer.self_attn.out_proj.weight)
            nn.init.xavier_uniform_(encoder_layer.linear1.weight)
            nn.init.xavier_uniform_(encoder_layer.linear2.weight)

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Encode patches while preserving their batch, patch, and feature axes.

        Args:
            patches: Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Returns:
            Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Raises:
            TypeError: If ``patches`` is not a tensor.
            ValueError: If the tensor rank, patch count, or feature size is invalid.
        """
        if not isinstance(patches, torch.Tensor):
            raise TypeError("patches must be a torch.Tensor.")
        expected_dims = (self.num_patches, self.embedding_dim)
        if patches.ndim != 3 or patches.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected patches shape (batch_size, {self.num_patches}, "
                f"{self.embedding_dim}), got {tuple(patches.shape)}."
            )

        if self.positional_embedding is not None:
            # Share the learned patch positions across the batch.
            patches = patches + self.positional_embedding
        return self.encoder(patches)


class ApneaClassificationHead(nn.Module):
    """Map encoded patches to one raw apnea detection logit per signal.

    Args:
        num_patches: Number of patches per signal.
        embedding_dim: Number of features per patch.
        hidden_dim: Number of features in the hidden layer.
        dropout: Dropout probability after the hidden activation.

    Raises:
        ValueError: If any dimension is not a positive integer or
            ``dropout`` is not a probability.

    Example:
        >>> head = ApneaClassificationHead(num_patches=30, embedding_dim=32)
        >>> head(torch.zeros(2, 30, 32)).shape  # one logit per window
        torch.Size([2, 1])
    """

    def __init__(
        self,
        num_patches: int = 30,
        embedding_dim: int = 32,
        hidden_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        for name, value in (
            ("num_patches", num_patches),
            ("embedding_dim", embedding_dim),
            ("hidden_dim", hidden_dim),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer, got {value!r}.")
        if isinstance(dropout, bool) or not (
            isinstance(dropout, (int, float)) and 0 <= dropout <= 1
        ):
            raise ValueError(f"dropout must be in [0, 1], got {dropout!r}.")

        self.num_patches = num_patches
        self.embedding_dim = embedding_dim
        self.classifier = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Linear(num_patches * embedding_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Classify each signal from its encoded patches.

        Args:
            patches: Tensor of shape ``(batch_size, num_patches, embedding_dim)``.

        Returns:
            Raw logits of shape ``(batch_size, 1)``.

        Raises:
            TypeError: If ``patches`` is not a tensor.
            ValueError: If the tensor rank, patch count, or feature size is invalid.
        """
        if not isinstance(patches, torch.Tensor):
            raise TypeError("patches must be a torch.Tensor.")
        expected_dims = (self.num_patches, self.embedding_dim)
        if patches.ndim != 3 or patches.shape[1:] != expected_dims:
            raise ValueError(
                f"Expected patches shape (batch_size, {self.num_patches}, "
                f"{self.embedding_dim}), got {tuple(patches.shape)}."
            )

        return self.classifier(patches)


class ApneaTransformer(BaseModel):
    """Detect apnea or hypopnea in a window of multichannel sleep signals.

    Args:
        dataset: Sample dataset with a tensor ``signal`` and one binary ``label``.
        num_channels: Number of signal channels. None (the default) reads it
            from the first window of ``dataset``, so any subset of the task's
            modalities works without setting it.
        signal_length: Number of time samples per channel. None (the
            default) reads it from the first window of ``dataset``.
        num_patches: Number of equal temporal patches.
        embedding_dim: Number of features per embedded patch.
        num_heads: Number of attention heads per encoder layer.
        num_layers: Number of transformer encoder layers.
        feedforward_dim: Hidden dimension of each encoder feedforward network.
        classifier_hidden_dim: Hidden dimension of the classification head.
        dropout: Dropout probability in the encoder and classification head.
        use_positional_embedding: Whether to learn an embedding per patch position.
        normalize_input: Whether to standardize each channel before the patch
            projection, with a mean and standard deviation computed from
            ``dataset`` when the model is built (see
            :class:`ChannelNormalization`). Build the model from the training
            split so that no test window shapes the statistics.
        max_normalization_windows: Largest number of windows, spaced evenly
            through ``dataset``, used to compute the statistics; None uses
            all of them.

    Raises:
        ValueError: If the dataset processors or architecture settings are
            incompatible, the dataset is empty, or its windows do not have
            ``num_channels`` channels.
        TypeError: If ``normalize_input`` or ``use_positional_embedding`` is
            not a boolean.

    Example:
        >>> from pyhealth.tasks import SleepApneaDetection
        >>> task = SleepApneaDetection(modalities=["spo2", "ecg"])
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
        >>> train, val, test = split_by_patient(  # doctest: +SKIP
        ...     samples, [0.6, 0.2, 0.2]
        ... )
        >>> model = ApneaTransformer(train)  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        num_channels: int | None = None,
        signal_length: int | None = None,
        num_patches: int = 30,
        embedding_dim: int = 32,
        num_heads: int = 4,
        num_layers: int = 5,
        feedforward_dim: int = 128,
        classifier_hidden_dim: int = 64,
        dropout: float = 0.25,
        use_positional_embedding: bool = False,
        normalize_input: bool = True,
        max_normalization_windows: int | None = 10_000,
    ) -> None:
        super().__init__(dataset=dataset)
        if "signal" not in dataset.input_schema or not isinstance(
            dataset.input_processors.get("signal"), TensorProcessor
        ):
            raise ValueError("ApneaTransformer requires a tensor input named 'signal'.")
        if set(dataset.output_schema) != {"label"} or not isinstance(
            dataset.output_processors.get("label"), BinaryLabelProcessor
        ):
            raise ValueError(
                "ApneaTransformer requires one binary output named 'label'."
            )
        if not isinstance(normalize_input, bool):
            raise TypeError("normalize_input must be a boolean.")
        if max_normalization_windows is not None and (
            isinstance(max_normalization_windows, bool)
            or not isinstance(max_normalization_windows, int)
            or max_normalization_windows <= 0
        ):
            raise ValueError(
                "max_normalization_windows must be a positive integer or None, "
                f"got {max_normalization_windows!r}."
            )
        if num_channels is None or signal_length is None:
            shape = self._signal_shape(dataset)
            num_channels = shape[0] if num_channels is None else num_channels
            signal_length = shape[1] if signal_length is None else signal_length

        self.normalization = None
        if normalize_input:
            self.normalization = ChannelNormalization(num_channels)
            self.normalization.fit(
                self._normalization_windows(dataset, max_normalization_windows)
            )

        self.patch_embedding = PatchEmbedding(
            num_channels=num_channels,
            signal_length=signal_length,
            num_patches=num_patches,
            embedding_dim=embedding_dim,
        )
        self.encoder = ApneaTransformerEncoder(
            embedding_dim=embedding_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            feedforward_dim=feedforward_dim,
            dropout=dropout,
            num_patches=num_patches,
            use_positional_embedding=use_positional_embedding,
        )
        self.classification_head = ApneaClassificationHead(
            num_patches=num_patches,
            embedding_dim=embedding_dim,
            hidden_dim=classifier_hidden_dim,
            dropout=dropout,
        )

    @staticmethod
    def _signal_shape(dataset: SampleDataset) -> tuple[int, int]:
        """Channels and samples of the first window of ``dataset``.

        Args:
            dataset: The dataset the model is built from.

        Returns:
            ``(num_channels, signal_length)``.

        Raises:
            ValueError: If the dataset is empty or its signal is not 2-D.
        """
        if len(dataset) == 0:
            raise ValueError(
                "Cannot read num_channels and signal_length from an empty "
                "dataset; pass them explicitly."
            )
        shape = tuple(torch.as_tensor(dataset[0]["signal"]).shape)
        if len(shape) != 2:
            raise ValueError(
                f"Expected windows of shape (num_channels, signal_length), got {shape}."
            )
        return int(shape[0]), int(shape[1])

    @staticmethod
    def _normalization_windows(
        dataset: SampleDataset, max_windows: int | None
    ) -> Iterable[torch.Tensor]:
        """Yield the signals of evenly spaced windows of ``dataset``.

        Args:
            dataset: The dataset the model is built from.
            max_windows: Largest number of windows to yield; None for all.

        Yields:
            Signal tensors of shape ``(num_channels, n_times)``.
        """
        n = len(dataset)
        if max_windows is None or max_windows >= n:
            indices = range(n)
        else:
            indices = np.unique(np.linspace(0, n - 1, max_windows).round().astype(int))
        for index in indices:
            yield dataset[int(index)]["signal"]

    def forward(
        self,
        signal: torch.Tensor,
        label: torch.Tensor | None = None,
        **kwargs: object,
    ) -> dict[str, torch.Tensor]:
        """Score a batch of windows and compute loss when labels are present.

        Args:
            signal: Tensor of shape ``(batch_size, num_channels, signal_length)``.
            label: Optional processed binary targets of shape ``(batch_size, 1)``.
            **kwargs: Additional batch fields such as patient and record IDs.

        Returns:
            ``logit`` and ``y_prob`` of shape ``(batch_size, 1)``, plus
            scalar ``loss`` and ``y_true`` when labels are provided.

        Raises:
            TypeError: If the signal or label is not a tensor, or the label
                tensor is not floating-point.
            ValueError: If the signal or label shape is incompatible.
        """
        if not isinstance(signal, torch.Tensor):
            raise TypeError("signal must be a torch.Tensor.")
        if label is not None and not isinstance(label, torch.Tensor):
            raise TypeError("label must be a torch.Tensor.")

        signal = signal.to(
            device=self.device, dtype=self.patch_embedding.projection.weight.dtype
        )
        if self.normalization is not None:
            signal = self.normalization(signal)
        patches = self.patch_embedding(signal)
        logits = self.classification_head(self.encoder(patches))
        processor = self.label_processor
        results = {"logit": logits, "y_prob": processor.activation(logits)}
        if label is not None:
            if label.shape != logits.shape:
                raise ValueError(
                    f"Expected label shape {tuple(logits.shape)} (batch_size, 1), "
                    f"got {tuple(label.shape)}."
                )
            if not label.is_floating_point():
                raise TypeError(
                    "label must be a floating-point tensor of binary targets."
                )
            y_true = label.to(self.device)
            results["loss"] = processor.loss(logits, y_true)
            results["y_true"] = y_true
        return results
