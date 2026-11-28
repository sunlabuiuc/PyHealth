"""CNN Transformer for seizure onset zone localization from SPES responses.

Author: Brandon Moretti

A sample is a set of evoked responses (tokens), one per recording or
stimulation site, as built by :class:`~pyhealth.tasks.SPESSOZLocalization`.
Every response is embedded by a multi-scale 1D residual CNN shared by all
tokens, a learnable ``[CLS]`` token is prepended, and an encoder-only
Transformer lets the tokens attend to each other. The ``[CLS]`` output goes
through an MLP head. Samples have different numbers of tokens, so they are
padded and a key-padding mask hides the padding.

References:
    - Norris, J., Chari, A., van Blooijs, D., Cooray, G., Tisdall, M.,
      Friston, K., Rosch, R. Localising the Seizure Onset Zone from
      Single-Pulse Electrical Stimulation Responses with a CNN
      Transformer. Proceedings of Machine Learning Research 252, 2024.
"""

from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel


class ResBlock1D(nn.Module):
    """Residual block of two 1D convolutions with batch normalization.

    The first convolution has stride ``stride``; a 1x1 convolution on the
    shortcut matches the shape when the stride or the width changes.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        kernel_size: Odd kernel size of the two convolutions.
        stride: Stride of the first convolution.

    Examples:
        >>> import torch
        >>> block = ResBlock1D(8, 16, kernel_size=7, stride=2)
        >>> block(torch.randn(5, 8, 100)).shape
        torch.Size([5, 16, 50])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 7,
        stride: int = 2,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size, stride, padding, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.act1 = nn.ELU()
        self.conv2 = nn.Conv1d(
            out_channels, out_channels, kernel_size, 1, padding, bias=False
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.act2 = nn.ELU()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor ``(batch, in_channels, length)``.

        Returns:
            Tensor ``(batch, out_channels, ceil(length / stride))``.
        """
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.act2(out + self.shortcut(x))


class _Branch(nn.Module):
    """One scale of the token encoder: a strided stem, three residual blocks
    and global average pooling."""

    def __init__(self, kernel_size: int, base_channels: int) -> None:
        super().__init__()
        c = base_channels
        self.stem = nn.Sequential(
            nn.Conv1d(1, c, kernel_size, 4, kernel_size // 2, bias=False),
            nn.BatchNorm1d(c),
            nn.ELU(),
        )
        self.blocks = nn.Sequential(
            ResBlock1D(c, 2 * c, kernel_size, 2),
            ResBlock1D(2 * c, 4 * c, kernel_size, 2),
            ResBlock1D(4 * c, 4 * c, kernel_size, 2),
        )
        self.out_dim = 4 * c

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.stem(x)).mean(dim=-1)


class SPESTokenEncoder(nn.Module):
    """Embeds each response (a 1D signal) with parallel CNNs of several
    kernel sizes and a linear projection of their concatenated features.

    Args:
        embedding_dim: Size of the token embedding.
        kernel_sizes: Odd kernel size of each parallel branch.
        base_channels: Width of the first convolution of a branch.

    Examples:
        >>> import torch
        >>> encoder = SPESTokenEncoder(embedding_dim=16)
        >>> encoder(torch.randn(10, 1, 256)).shape
        torch.Size([10, 16])
    """

    def __init__(
        self,
        embedding_dim: int = 16,
        kernel_sizes: Sequence[int] = (7, 15, 31),
        base_channels: int = 8,
    ) -> None:
        super().__init__()
        self.branches = nn.ModuleList(_Branch(k, base_channels) for k in kernel_sizes)
        self.proj = nn.Linear(sum(b.out_dim for b in self.branches), embedding_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass.

        Args:
            x: Tensor ``(tokens, 1, time)``.

        Returns:
            Tensor ``(tokens, embedding_dim)``.
        """
        return self.proj(torch.cat([branch(x) for branch in self.branches], dim=-1))


class SPESCNNTransformer(BaseModel):
    """CNN Transformer for classifying an electrode from its SPES responses.

    Input of a sample: ``signal`` of shape ``(max_tokens, time)``, one
    response per row, and ``channel_mask`` of shape ``(max_tokens,)``, 1 for a
    response and 0 for padding, as built by
    :class:`~pyhealth.tasks.SPESSOZLocalization`. The padding is never fed to
    the CNN, and the Transformer does not attend to it. There is no
    positional encoding, so the output does not depend on the order of the
    tokens.

    During training, as in Norris et al. (2024), Gaussian noise of standard
    deviation ``noise_std`` is added to the signal, and for each sample a
    dropout rate is drawn uniformly from ``[0, max_channel_dropout]`` and that
    share of its tokens is left out (at least one token is kept). Both are
    off in evaluation mode. The signal is expected to be standardised by the
    caller with the statistics of the training patients, so that the noise
    has the meaning it has in the paper.

    The loss is binary cross-entropy with logits. ``pos_weight`` weights the
    positive class; the paper uses the ratio of negatives to positives of the
    training set. Without it, the loss is the one of the dataset's label
    processor.

    Args:
        dataset: Sample dataset with one ``binary`` label.
        signal_key: Input key of the responses. Defaults to ``"signal"``.
        mask_key: Input key of the token mask. Defaults to
            ``"channel_mask"``.
        embedding_dim: Token embedding size. Default 16, as in the paper.
        num_layers: Transformer encoder layers. Default 2.
        num_heads: Attention heads. Defaults to ``embedding_dim // 8``, at
            least 1, as in the paper.
        dim_feedforward: Hidden size of the Transformer feed-forward layers.
            Defaults to ``4 * embedding_dim``.
        dropout: Dropout rate of the Transformer and the head. Default 0.46.
        kernel_sizes: Odd kernel size of each CNN branch.
        base_channels: Width of the first convolution of a CNN branch.
        noise_std: Standard deviation of the training noise. 0 turns it off.
        max_channel_dropout: Upper bound of the training token dropout rate,
            in ``[0, 1)``. 0 turns it off.
        pos_weight: Weight of the positive class in the loss, or None.

    Raises:
        ValueError: If the dataset's label is not a single ``binary`` label,
            a kernel size is even, ``num_heads`` does not divide
            ``embedding_dim``, or a number is out of range.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import SPESCNNTransformer
        >>> samples = [
        ...     {"patient_id": f"p{i}", "signal": np.random.randn(6, 128).astype("f"),
        ...      "channel_mask": np.array([1, 1, 1, 1, 0, 0], "f"), "label": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"signal": "tensor", "channel_mask": "tensor"},
        ...     {"label": "binary"})
        >>> model = SPESCNNTransformer(dataset)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> sorted(model(**batch))
        ['logit', 'loss', 'y_prob', 'y_true']
    """

    def __init__(
        self,
        dataset: SampleDataset,
        signal_key: str = "signal",
        mask_key: str = "channel_mask",
        embedding_dim: int = 16,
        num_layers: int = 2,
        num_heads: int | None = None,
        dim_feedforward: int | None = None,
        dropout: float = 0.46,
        kernel_sizes: Sequence[int] = (7, 15, 31),
        base_channels: int = 8,
        noise_std: float = 0.1,
        max_channel_dropout: float = 0.5,
        pos_weight: float | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1 or self.mode != "binary":
            raise ValueError(
                "SPESCNNTransformer needs a dataset with exactly one binary label, "
                f"got label keys {self.label_keys} with mode {self.mode!r}."
            )
        if num_heads is None:
            num_heads = max(1, embedding_dim // 8)
        if embedding_dim < 1 or embedding_dim % num_heads != 0:
            raise ValueError(
                f"num_heads={num_heads} must divide embedding_dim={embedding_dim}."
            )
        if any(k < 1 or k % 2 == 0 for k in kernel_sizes) or not kernel_sizes:
            raise ValueError(
                f"kernel_sizes must be odd positive numbers, got {tuple(kernel_sizes)}."
            )
        if num_layers < 1 or base_channels < 1:
            raise ValueError("num_layers and base_channels must be at least 1.")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {dropout}.")
        if noise_std < 0:
            raise ValueError(f"noise_std must be >= 0, got {noise_std}.")
        if not 0.0 <= max_channel_dropout < 1.0:
            raise ValueError(
                f"max_channel_dropout must be in [0, 1), got {max_channel_dropout}."
            )
        if pos_weight is not None and not pos_weight > 0:
            raise ValueError(f"pos_weight must be positive, got {pos_weight}.")

        self.signal_key = signal_key
        self.mask_key = mask_key
        self.embedding_dim = embedding_dim
        self.noise_std = float(noise_std)
        self.max_channel_dropout = float(max_channel_dropout)
        self.register_buffer(
            "pos_weight",
            None if pos_weight is None else torch.tensor([float(pos_weight)]),
        )

        self.encoder = SPESTokenEncoder(embedding_dim, kernel_sizes, base_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        nn.init.normal_(self.cls_token, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=dim_feedforward or 4 * embedding_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embedding_dim),
            enable_nested_tensor=False,
        )
        self.head = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, self.label_processor.output_size()),
        )

    def _augment(
        self, signal: torch.Tensor, valid: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Training noise and random token dropout.

        Args:
            signal: Tensor ``(batch, tokens, time)``.
            valid: Bool tensor ``(batch, tokens)``, True for a token.

        Returns:
            ``(signal, valid)`` with noise added and some tokens switched off.
            A sample that had a token keeps at least one.
        """
        if self.noise_std > 0:
            signal = signal + self.noise_std * torch.randn_like(signal)
        if self.max_channel_dropout > 0:
            rate = torch.rand(valid.shape[0], 1, device=valid.device)
            rate = rate * self.max_channel_dropout
            keep = valid & (torch.rand(valid.shape, device=valid.device) >= rate)
            emptied = valid.any(dim=1) & ~keep.any(dim=1)
            rows = emptied.nonzero(as_tuple=True)[0]
            if rows.numel() > 0:
                first = valid.float().argmax(dim=1)
                keep[rows, first[rows]] = True
            valid = keep
        return signal, valid

    def _embed_tokens(self, signal: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """Embeds the tokens of ``valid`` only; padding stays 0."""
        embedded = signal.new_zeros(*valid.shape, self.embedding_dim)
        if bool(valid.any()):
            embedded[valid] = self.encoder(signal[valid].unsqueeze(1))
        return embedded

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: The batch of the dataloader: ``signal`` ``(batch,
                tokens, time)``, ``channel_mask`` ``(batch, tokens)``, the
                label (optional), and ``embed=True`` to also return the
                ``[CLS]`` representation.

        Returns:
            Dict with ``logit`` ``(batch, 1)`` and ``y_prob``; with the label
            also ``loss`` and ``y_true``; with ``embed=True`` also ``embed``
            ``(batch, embedding_dim)``.

        Raises:
            ValueError: If the signal is not ``(batch, tokens, time)`` or the
                mask does not match it.
        """
        signal = kwargs[self.signal_key].to(self.device).float()
        valid = kwargs[self.mask_key].to(self.device) > 0.5
        if signal.dim() != 3 or tuple(valid.shape) != tuple(signal.shape[:2]):
            raise ValueError(
                f"signal must be (batch, tokens, time) and {self.mask_key} "
                f"(batch, tokens); got {tuple(signal.shape)} and {tuple(valid.shape)}."
            )
        if self.training:
            signal, valid = self._augment(signal, valid)

        tokens = self._embed_tokens(signal, valid)
        batch = tokens.shape[0]
        x = torch.cat([self.cls_token.expand(batch, -1, -1), tokens], dim=1)
        # True marks what attention ignores; the [CLS] token is always seen.
        ignore = torch.cat([valid.new_zeros(batch, 1), ~valid], dim=1)
        x = self.transformer(x, src_key_padding_mask=ignore)
        embed = x[:, 0]
        logits = self.head(embed)

        results = {
            "logit": logits,
            "y_prob": self.label_processor.activation(logits),
        }
        label_key = self.label_keys[0]
        if label_key in kwargs:
            y_true = kwargs[label_key].to(self.device)
            if self.pos_weight is not None:
                loss = F.binary_cross_entropy_with_logits(
                    logits, y_true.float(), pos_weight=self.pos_weight
                )
            else:
                loss = self.label_processor.loss(logits, y_true)
            results["loss"] = loss
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = embed
        return results
