"""LaBraM: Large Brain Model, an EEG foundation model.

Author: Axel Coiffard-Donaty
Paper: W.-B. Jiang, L.-M. Zhao, B.-L. Lu. "Large Brain Model for Learning
    Generic Representations with Tremendous EEG Data in BCI". International
    Conference on Learning Representations (ICLR), 2024.
Paper link: https://openreview.net/forum?id=QzTpTRVtrP (preprint:
    https://arxiv.org/abs/2405.18765)
Description: Port of the fine-tuning encoder of LaBraM (``NeuralTransformer``
    in ``modeling_finetune.py`` of https://github.com/935963004/LaBraM, MIT
    License, Copyright (c) 2024 Weibang Jiang), without the ``timm``
    dependency. Parameter names match the official ones, so the released
    ``labram-base.pth`` checkpoint loads directly. The neural tokenizer
    (VQ-NSP) and the masked pre-training are not ported.
"""

import argparse
import logging
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel

logger = logging.getLogger(__name__)

# Channel vocabulary of the official code (``standard_1020`` in ``utils.py``),
# in the official order: the position of a name in this tuple, plus one, is
# the row of the spatial embedding that the pre-trained weights learned for
# that electrode. The order must not change.
LABRAM_CHANNELS: tuple[str, ...] = (
    "FP1", "FPZ", "FP2",
    "AF9", "AF7", "AF5", "AF3", "AF1", "AFZ", "AF2", "AF4", "AF6", "AF8", "AF10",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "P8", "P10",
    "PO9", "PO7", "PO5", "PO3", "PO1", "POZ", "PO2", "PO4", "PO6", "PO8", "PO10",
    "O1", "OZ", "O2", "O9", "CB1", "CB2",
    "IZ", "O10", "T3", "T5", "T4", "T6", "M1", "M2", "A1", "A2",
    "CFC1", "CFC2", "CFC3", "CFC4", "CFC5", "CFC6", "CFC7", "CFC8",
    "CCP1", "CCP2", "CCP3", "CCP4", "CCP5", "CCP6", "CCP7", "CCP8",
    "T1", "T2", "FTT9h", "TTP7h", "TPP9h", "FTT10h", "TPP8h", "TPP10h",
    "FP1-F7", "F7-T7", "T7-P7", "P7-O1", "FP2-F8", "F8-T8", "T8-P8", "P8-O2",
    "FP1-F3", "F3-C3", "C3-P3", "P3-O1", "FP2-F4", "F4-C4", "C4-P4", "P4-O2",
)  # fmt: skip

# Sizes of the embedding tables of the official architecture. They bound the
# inputs the pre-trained weights can take: 128 electrode positions (the
# spatial table has one more row, for the class token) and 16 patches in time.
N_SPATIAL_POSITIONS = 128
MAX_TIME_PATCHES = 16
# LayerNorm epsilon of the official model factories.
LAYER_NORM_EPS = 1e-6
# Shape of the first convolution of the temporal encoder (kernel, stride,
# padding along time). They set how many samples a patch is reduced to.
TEMPORAL_KERNEL, TEMPORAL_STRIDE, TEMPORAL_PADDING = 15, 8, 7
# The official training and evaluation loops divide the signal, in
# microvolts, by 100 before the model (``engine_for_finetuning.py``).
OFFICIAL_SIGNAL_SCALE = 100.0
# Standard deviation of the truncated normal initialization.
INIT_STD = 0.02

# ``labram-base.pth`` is a full pre-training checkpoint: besides the weights
# it stores the argparse namespace and NumPy scalars of the training run.
# These types hold data only, so they are allowed for ``weights_only=True``
# loading instead of falling back to unrestricted unpickling.
_NUMPY_SCALAR = np._core.multiarray.scalar
_CHECKPOINT_SAFE_GLOBALS: list[Any] = [
    argparse.Namespace,
    np.dtype,
    type(np.dtype(np.float64)),
    type(np.dtype(np.float32)),
    type(np.dtype(np.int64)),
    (_NUMPY_SCALAR, "numpy.core.multiarray.scalar"),
    (_NUMPY_SCALAR, "numpy._core.multiarray.scalar"),
]
# Checkpoint entries with no counterpart in the fine-tuning encoder: the mask
# token and the token-prediction head of the pre-training, the final norm
# (replaced by ``fc_norm`` with mean pooling) and any classification head.
_PRETRAINING_ONLY_PREFIXES = ("mask_token", "lm_head.", "norm.", "head.")
# Prefix of the encoder weights inside a pre-training checkpoint.
_STUDENT_PREFIX = "student."


def channel_indices(ch_names: Sequence[str]) -> list[int]:
    """Map channel names to rows of the LaBraM spatial embedding.

    The match ignores case. Row 0 is the class token, so the first electrode
    of :data:`~pyhealth.models.labram.LABRAM_CHANNELS` maps to 1.

    Args:
        ch_names: Electrode names, in the order of the signal channels.

    Returns:
        One row index per name, without the class token.

    Raises:
        ValueError: If ``ch_names`` is empty, has a duplicate, has a name
            outside :data:`~pyhealth.models.labram.LABRAM_CHANNELS`, or has a
            name beyond the 128 positions of the spatial embedding (the
            bipolar names at the end of the official list).

    Examples:
        >>> channel_indices(["FP1", "Fp2", "A1"])
        [1, 3, 95]
    """
    if len(ch_names) == 0:
        raise ValueError("ch_names is empty.")
    lookup = {name.upper(): i + 1 for i, name in enumerate(LABRAM_CHANNELS)}
    indices = []
    for name in ch_names:
        index = lookup.get(str(name).upper())
        if index is None:
            raise ValueError(
                f"Unknown channel {name!r}. LaBraM indexes its spatial "
                "embedding by electrode name; valid names are in "
                "pyhealth.models.labram.LABRAM_CHANNELS."
            )
        if index > N_SPATIAL_POSITIONS:
            raise ValueError(
                f"Channel {name!r} is entry {index} of the official list, "
                f"but the spatial embedding has {N_SPATIAL_POSITIONS} "
                "positions, so it has no pre-trained embedding."
            )
        indices.append(index)
    if len(set(indices)) != len(indices):
        raise ValueError(f"ch_names has duplicates: {list(ch_names)}.")
    return indices


def drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    """Drop whole samples of a residual branch (stochastic depth).

    Same computation as ``timm.models.layers.drop_path`` with its default
    ``scale_by_keep=True``: a kept sample is divided by the keep probability.

    Args:
        x: Branch output, with the batch on dim 0.
        drop_prob: Probability of zeroing a sample.
        training: Whether the model is training; the input is returned as is
            otherwise.

    Returns:
        A tensor shaped like ``x``.

    Examples:
        >>> x = torch.ones(4, 3)
        >>> bool((drop_path(x, 0.5, training=False) == x).all())
        True
    """
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.dim() - 1)
    mask = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0:
        mask.div_(keep_prob)
    return x * mask


class TemporalConv(nn.Module):
    """Temporal encoder that turns each one-second patch into a token.

    Three convolutions along time, each followed by group norm and GELU. The
    first one strides by 8, so a patch of ``patch_size`` samples becomes
    ``out_chans * n_steps`` features with
    ``n_steps = (patch_size - 1) // 8 + 1`` (25 for 200 samples).

    Args:
        out_chans: Number of convolution filters. Default is 8.

    Examples:
        >>> conv = TemporalConv(out_chans=8)
        >>> conv(torch.randn(2, 3, 4, 200)).shape
        torch.Size([2, 12, 200])
    """

    def __init__(self, out_chans: int = 8) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            1,
            out_chans,
            kernel_size=(1, TEMPORAL_KERNEL),
            stride=(1, TEMPORAL_STRIDE),
            padding=(0, TEMPORAL_PADDING),
        )
        self.gelu1 = nn.GELU()
        self.norm1 = nn.GroupNorm(4, out_chans)
        self.conv2 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.gelu2 = nn.GELU()
        self.norm2 = nn.GroupNorm(4, out_chans)
        self.conv3 = nn.Conv2d(out_chans, out_chans, kernel_size=(1, 3), padding=(0, 1))
        self.norm3 = nn.GroupNorm(4, out_chans)
        self.gelu3 = nn.GELU()

    @staticmethod
    def n_steps(patch_size: int) -> int:
        """Number of time steps a patch is reduced to.

        Args:
            patch_size: Samples per patch.

        Returns:
            The output length of the first convolution.
        """
        return (
            patch_size + 2 * TEMPORAL_PADDING - TEMPORAL_KERNEL
        ) // TEMPORAL_STRIDE + 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode patches.

        Args:
            x: Signal of shape ``(batch, channels, patches, patch_size)``.

        Returns:
            Tokens of shape ``(batch, channels * patches, out_chans *
            n_steps)``, ordered channel by channel.
        """
        batch, n_channels, n_patches, patch_size = x.shape
        x = x.reshape(batch, 1, n_channels * n_patches, patch_size)
        x = self.gelu1(self.norm1(self.conv1(x)))
        x = self.gelu2(self.norm2(self.conv2(x)))
        x = self.gelu3(self.norm3(self.conv3(x)))
        # (batch, filters, tokens, steps) -> (batch, tokens, steps * filters)
        return x.permute(0, 2, 3, 1).flatten(2)


class LaBraMAttention(nn.Module):
    """Multi-head self-attention with layer-normalized queries and keys.

    As in the released LaBraM models, the query/key/value projection has no
    bias and each head normalizes its queries and keys before the dot
    product.

    Args:
        dim: Token dimension.
        num_heads: Number of heads; must divide ``dim``.
        attn_drop: Dropout on the attention weights. Default is 0.
        proj_drop: Dropout after the output projection. Default is 0.

    Examples:
        >>> attn = LaBraMAttention(dim=40, num_heads=4)
        >>> attn(torch.randn(2, 5, 40)).shape
        torch.Size([2, 5, 40])
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} is not divisible by num_heads={num_heads}.")
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_norm = nn.LayerNorm(head_dim, eps=LAYER_NORM_EPS)
        self.k_norm = nn.LayerNorm(head_dim, eps=LAYER_NORM_EPS)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, return_attention: bool = False) -> torch.Tensor:
        """Apply self-attention.

        Args:
            x: Tokens of shape ``(batch, tokens, dim)``.
            return_attention: Return the attention weights instead of the
                output tokens.

        Returns:
            Tokens of shape ``(batch, tokens, dim)``, or the weights of shape
            ``(batch, heads, tokens, tokens)``.
        """
        batch, n_tokens, _ = x.shape
        qkv = self.qkv(x).reshape(batch, n_tokens, 3, self.num_heads, -1)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q = self.q_norm(q) * self.scale
        k = self.k_norm(k)
        attn = (q @ k.transpose(-2, -1)).softmax(dim=-1)
        attn = self.attn_drop(attn)
        if return_attention:
            return attn
        x = (attn @ v).transpose(1, 2).reshape(batch, n_tokens, -1)
        return self.proj_drop(self.proj(x))


class LaBraMMlp(nn.Module):
    """Feed-forward layer of a LaBraM block.

    Args:
        dim: Token dimension.
        hidden_dim: Hidden dimension.
        drop: Dropout after the second linear layer. Default is 0.

    Examples:
        >>> LaBraMMlp(dim=40, hidden_dim=160)(torch.randn(2, 5, 40)).shape
        torch.Size([2, 5, 40])
    """

    def __init__(self, dim: int, hidden_dim: int, drop: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the layer.

        Args:
            x: Tokens of shape ``(batch, tokens, dim)``.

        Returns:
            Tokens of the same shape.
        """
        return self.drop(self.fc2(self.act(self.fc1(x))))


class LaBraMBlock(nn.Module):
    """Pre-norm transformer block with layer scale and stochastic depth.

    Args:
        dim: Token dimension.
        num_heads: Number of attention heads.
        mlp_ratio: Hidden size of the feed-forward layer, as a multiple of
            ``dim``. Default is 4.
        drop: Dropout of the projections. Default is 0.
        attn_drop: Dropout of the attention weights. Default is 0.
        drop_path_rate: Stochastic depth rate of this block. Default is 0.
        layer_scale_init: Initial value of the two layer-scale vectors.
            Default is 0.1.

    Examples:
        >>> block = LaBraMBlock(dim=40, num_heads=4)
        >>> block(torch.randn(2, 5, 40)).shape
        torch.Size([2, 5, 40])
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.attn = LaBraMAttention(
            dim, num_heads=num_heads, attn_drop=attn_drop, proj_drop=drop
        )
        self.drop_path_rate = drop_path_rate
        self.norm2 = nn.LayerNorm(dim, eps=LAYER_NORM_EPS)
        self.mlp = LaBraMMlp(dim, int(dim * mlp_ratio), drop=drop)
        self.gamma_1 = nn.Parameter(layer_scale_init * torch.ones(dim))
        self.gamma_2 = nn.Parameter(layer_scale_init * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block.

        Args:
            x: Tokens of shape ``(batch, tokens, dim)``.

        Returns:
            Tokens of the same shape.
        """
        attn = self.gamma_1 * self.attn(self.norm1(x))
        x = x + drop_path(attn, self.drop_path_rate, self.training)
        mlp = self.gamma_2 * self.mlp(self.norm2(x))
        return x + drop_path(mlp, self.drop_path_rate, self.training)


class LaBraMEncoder(nn.Module):
    """LaBraM encoder: temporal patches, spatial and temporal embeddings.

    Each channel is cut into patches of ``patch_size`` samples. A patch is
    encoded by ``TemporalConv``, receives the embedding of its electrode
    and of its position in time, and the tokens of all channels go through
    the transformer blocks together. The output is the layer-normalized mean
    of the patch tokens. Parameter names follow ``NeuralTransformer`` of the
    official code.

    Args:
        patch_size: Samples per patch. Default is 200 (one second at 200 Hz).
        embed_dim: Token dimension. It must equal ``temporal_conv_channels *
            TemporalConv.n_steps(patch_size)``. Default is 200.
        depth: Number of transformer blocks. Default is 12.
        num_heads: Number of attention heads. Default is 10.
        mlp_ratio: Hidden size of the feed-forward layers, as a multiple of
            ``embed_dim``. Default is 4.
        temporal_conv_channels: Filters of the temporal encoder. Default is 8.
        drop_rate: Dropout of the embeddings and projections. Default is 0.
        attn_drop_rate: Dropout of the attention weights. Default is 0.
        drop_path_rate: Stochastic depth rate of the last block; it grows
            linearly from 0 at the first block. Default is 0.
        layer_scale_init: Initial value of the layer-scale vectors. Default
            is 0.1.

    Raises:
        ValueError: If ``embed_dim`` does not match the output of the
            temporal encoder.

    Examples:
        >>> encoder = LaBraMEncoder(
        ...     embed_dim=40, depth=2, num_heads=4, temporal_conv_channels=4,
        ...     patch_size=80,
        ... )
        >>> signal = torch.randn(2, 3, 5, 80)  # 3 channels, 5 patches
        >>> channels = torch.tensor([0, 1, 3, 95])  # class token + 3 electrodes
        >>> encoder(signal, channels).shape
        torch.Size([2, 40])
    """

    def __init__(
        self,
        patch_size: int = 200,
        embed_dim: int = 200,
        depth: int = 12,
        num_heads: int = 10,
        mlp_ratio: float = 4.0,
        temporal_conv_channels: int = 8,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.0,
        layer_scale_init: float = 0.1,
    ) -> None:
        super().__init__()
        token_dim = temporal_conv_channels * TemporalConv.n_steps(patch_size)
        if token_dim != embed_dim:
            raise ValueError(
                f"embed_dim={embed_dim} must equal temporal_conv_channels * "
                f"{TemporalConv.n_steps(patch_size)} = {token_dim} for "
                f"patch_size={patch_size}: the temporal encoder output is "
                "used as the token without a projection."
            )
        self.patch_size = patch_size
        self.embed_dim = embed_dim

        self.patch_embed = TemporalConv(out_chans=temporal_conv_channels)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(
            torch.zeros(1, N_SPATIAL_POSITIONS + 1, embed_dim)
        )
        self.time_embed = nn.Parameter(torch.zeros(1, MAX_TIME_PATCHES, embed_dim))
        self.pos_drop = nn.Dropout(drop_rate)
        rates = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList(
            LaBraMBlock(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
                drop_path_rate=rates[i],
                layer_scale_init=layer_scale_init,
            )
            for i in range(depth)
        )
        self.fc_norm = nn.LayerNorm(embed_dim, eps=LAYER_NORM_EPS)
        self._init_weights()

    def _init_weights(self) -> None:
        """Initialize as the official code does when training from scratch."""
        for tensor in (self.pos_embed, self.time_embed, self.cls_token):
            nn.init.trunc_normal_(tensor, std=INIT_STD)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=INIT_STD)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        # Deeper blocks start with smaller residual branches (BEiT rule).
        with torch.no_grad():
            for layer_id, block in enumerate(self.blocks, start=1):
                block.attn.proj.weight.div_(math.sqrt(2.0 * layer_id))
                block.mlp.fc2.weight.div_(math.sqrt(2.0 * layer_id))

    def forward(
        self,
        x: torch.Tensor,
        input_chans: torch.Tensor,
        return_patch_tokens: bool = False,
    ) -> torch.Tensor:
        """Encode a batch of patched signals.

        Args:
            x: Signal of shape ``(batch, channels, patches, patch_size)``.
            input_chans: Rows of the spatial embedding, of shape
                ``(channels + 1,)``: 0 for the class token, then one row per
                channel (see :func:`~pyhealth.models.labram.channel_indices`).
            return_patch_tokens: Return every patch token instead of their
                mean.

        Returns:
            Embeddings of shape ``(batch, embed_dim)``, or patch tokens of
            shape ``(batch, channels * patches, embed_dim)``.

        Raises:
            ValueError: If the shape of ``x`` does not fit the embedding
                tables or ``input_chans``.
        """
        batch, n_channels, n_patches, patch_size = x.shape
        if patch_size != self.patch_size:
            raise ValueError(
                f"Expected patches of {self.patch_size} samples, got {patch_size}."
            )
        if n_patches > MAX_TIME_PATCHES:
            raise ValueError(
                f"Got {n_patches} patches per channel; the temporal embedding "
                f"has {MAX_TIME_PATCHES} positions."
            )
        if input_chans.numel() != n_channels + 1:
            raise ValueError(
                f"input_chans has {input_chans.numel()} entries for "
                f"{n_channels} channels; expected {n_channels + 1}."
            )

        tokens = self.patch_embed(x)
        pos = self.pos_embed[:, input_chans]
        # One spatial row per channel, repeated over its patches; one
        # temporal row per patch, repeated over the channels.
        spatial = pos[:, 1:].unsqueeze(2).expand(batch, -1, n_patches, -1)
        temporal = self.time_embed[:, :n_patches].unsqueeze(1)
        tokens = tokens + (spatial + temporal).flatten(1, 2)
        cls = (self.cls_token + pos[:, :1]).expand(batch, -1, -1)
        tokens = self.pos_drop(torch.cat((cls, tokens), dim=1))

        for block in self.blocks:
            tokens = block(tokens)

        patch_tokens = tokens[:, 1:]
        if return_patch_tokens:
            return self.fc_norm(patch_tokens)
        return self.fc_norm(patch_tokens.mean(dim=1))


def load_labram_state_dict(
    checkpoint_path: str, map_location: str | torch.device = "cpu"
) -> dict[str, torch.Tensor]:
    """Read the encoder weights of a LaBraM checkpoint.

    Accepts the official pre-training checkpoint (weights under the ``model``
    key, with a ``student.`` prefix) as well as a plain state dict. The file
    is read with ``weights_only=True``; the argparse namespace and the NumPy
    scalars stored in the official file are the only extra types allowed.
    Entries used only by the pre-training (mask token, token-prediction head,
    final norm) and any classification head are dropped.

    Args:
        checkpoint_path: Path to the checkpoint.
        map_location: Device to map the tensors to. Default is ``"cpu"``.

    Returns:
        A state dict for :class:`~pyhealth.models.labram.LaBraMEncoder`.

    Raises:
        ValueError: If the file holds no encoder weight.

    Examples:
        >>> from pyhealth.models.labram import load_labram_state_dict
        >>> state_dict = load_labram_state_dict("labram-base.pth")  # doctest: +SKIP
        >>> state_dict["pos_embed"].shape  # doctest: +SKIP
        torch.Size([1, 129, 200])
    """
    with torch.serialization.safe_globals(_CHECKPOINT_SAFE_GLOBALS):
        checkpoint = torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    state_dict = checkpoint
    for key in ("model", "module", "state_dict", "model_state_dict"):
        if isinstance(checkpoint, dict) and key in checkpoint:
            state_dict = checkpoint[key]
            break
    if any(key.startswith(_STUDENT_PREFIX) for key in state_dict):
        state_dict = {
            key[len(_STUDENT_PREFIX) :]: value
            for key, value in state_dict.items()
            if key.startswith(_STUDENT_PREFIX)
        }
    state_dict = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(_PRETRAINING_ONLY_PREFIXES)
    }
    if not state_dict:
        raise ValueError(f"No LaBraM encoder weight found in {checkpoint_path}.")
    return state_dict


class LaBraM(BaseModel):
    """LaBraM EEG foundation model (Jiang et al., ICLR 2024), for fine-tuning.

    The input is one signal feature of shape ``(channels, time)`` per sample,
    sampled at 200 Hz and expressed in microvolts. The model cuts it into
    one-second patches, encodes them with
    :class:`~pyhealth.models.labram.LaBraMEncoder` and classifies the mean
    patch token with a linear head.

    Channels: LaBraM has no fixed montage. It indexes a learned spatial
    embedding by electrode name, so ``ch_names`` must give the name of every
    row of the signal, in order, taken from
    :data:`~pyhealth.models.labram.LABRAM_CHANNELS`. The authors fine-tune on
    TUAB and TUEV with 23 referential channels. The 16 bipolar channels that
    :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGAbnormalTUAB` and
    :class:`~pyhealth.tasks.temple_university_EEG_tasks.EEGEventsTUEV`
    produce are not electrodes of that list: use
    :class:`~pyhealth.tasks.tuh_referential_tasks.EEGAbnormalTUABReferential`
    or :class:`~pyhealth.tasks.tuh_referential_tasks.EEGEventsTUEVReferential`,
    which keep the referential channels.

    Scaling: the official loops divide the signal by 100 before the model;
    this class does it in ``forward`` (``signal_scale``). Give it signals in
    microvolts and leave the task ``normalization`` off, or set
    ``signal_scale=1`` if the task already divides by 100.

    Limits of the pre-trained embeddings: at most 16 patches per channel
    (16 s) and 128 electrode names.

    The defaults are LaBraM-Base, the only size with released weights.
    LaBraM-Large is ``embed_dim=400, depth=24, num_heads=16,
    temporal_conv_channels=16`` and LaBraM-Huge is ``embed_dim=800, depth=48,
    num_heads=16, temporal_conv_channels=32``.

    Differences with the official fine-tuning code: the released models use
    no query/value bias and no relative position bias, and neither is ported;
    the binary TUAB head and the layer-wise learning-rate decay belong to the
    training script, not to this class.

    Args:
        dataset: The :class:`~pyhealth.datasets.SampleDataset` to train on.
            It must have exactly one label key and one signal feature key
            (an ``"stft"`` key, if present, is ignored).
        ch_names: Electrode name of each signal channel, in order.
        embed_dim: Token dimension. Default is 200.
        depth: Number of transformer blocks. Default is 12.
        num_heads: Number of attention heads. Default is 10.
        mlp_ratio: Hidden size of the feed-forward layers, as a multiple of
            ``embed_dim``. Default is 4.
        temporal_conv_channels: Filters of the temporal encoder. Default is 8.
        patch_size: Samples per patch. Default is 200.
        drop_rate: Dropout of the embeddings and projections. Default is 0.
        attn_drop_rate: Dropout of the attention weights. Default is 0.
        drop_path_rate: Stochastic depth rate of the last block. Default is
            0.1, the value of the official fine-tuning recipe.
        layer_scale_init: Initial value of the layer-scale vectors. Default
            is 0.1.
        signal_scale: The signal is divided by this value. Default is 100.
        head_init_scale: Factor applied to the initial weights of the
            classification head. Default is 0.001.

    Raises:
        ValueError: If the dataset does not have exactly one label key and
            one signal feature key, if a channel name is invalid, or if the
            signal shape does not fit ``ch_names``, ``patch_size`` or the 16
            temporal positions.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import LaBraM
        >>> rng = np.random.default_rng(0)
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "signal": rng.standard_normal((3, 400)).astype(np.float32),
        ...         "label": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"signal": "tensor"},
        ...     output_schema={"label": "binary"},
        ...     dataset_name="labram_demo",
        ... )
        >>> model = LaBraM(dataset=dataset, ch_names=["FP1", "FP2", "CZ"], depth=2)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> out = model(**batch)
        >>> sorted(out)
        ['logit', 'loss', 'y_prob', 'y_true']
        >>> tuple(out["y_prob"].shape)
        (4, 1)
        >>> tuple(model.get_embeddings(**batch)["embeddings"].shape)
        (4, 200)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        ch_names: Sequence[str],
        embed_dim: int = 200,
        depth: int = 12,
        num_heads: int = 10,
        mlp_ratio: float = 4.0,
        temporal_conv_channels: int = 8,
        patch_size: int = 200,
        drop_rate: float = 0.0,
        attn_drop_rate: float = 0.0,
        drop_path_rate: float = 0.1,
        layer_scale_init: float = 0.1,
        signal_scale: float = OFFICIAL_SIGNAL_SCALE,
        head_init_scale: float = 0.001,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1:
            raise ValueError("LaBraM supports exactly one label key.")
        # The TUH tasks also emit a precomputed "stft"; LaBraM reads the raw
        # signal only.
        self.feature_keys = [k for k in self.feature_keys if k != "stft"]
        if len(self.feature_keys) != 1:
            raise ValueError(
                "LaBraM supports exactly one signal feature key, got "
                f"{self.feature_keys}."
            )
        if signal_scale <= 0:
            raise ValueError("signal_scale must be positive.")

        self.ch_names = [str(name) for name in ch_names]
        self.patch_size = patch_size
        self.signal_scale = float(signal_scale)
        indices = channel_indices(self.ch_names)
        # Row 0 of the spatial embedding is the class token.
        self.register_buffer(
            "input_chans", torch.tensor([0] + indices, dtype=torch.long)
        )
        self._check_signal_shape(self._infer_input_shape())

        self.encoder = LaBraMEncoder(
            patch_size=patch_size,
            embed_dim=embed_dim,
            depth=depth,
            num_heads=num_heads,
            mlp_ratio=mlp_ratio,
            temporal_conv_channels=temporal_conv_channels,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            layer_scale_init=layer_scale_init,
        )
        self.embedding_dim = embed_dim
        self.head = nn.Linear(embed_dim, self.label_processor.output_size())
        nn.init.trunc_normal_(self.head.weight, std=INIT_STD)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.weight.mul_(head_init_scale)

    def _infer_input_shape(self) -> tuple[int, ...]:
        """Read the signal shape from the first sample of the dataset.

        Returns:
            The shape of the signal feature, without the batch.

        Raises:
            ValueError: If no sample has the feature.
        """
        key = self.feature_keys[0]
        for sample in self.dataset:
            if key in sample:
                return tuple(sample[key].shape)
        raise ValueError(f"No sample in the dataset has the feature {key!r}.")

    def _check_signal_shape(self, shape: tuple[int, ...]) -> None:
        """Check that a ``(channels, time)`` shape fits the model.

        Args:
            shape: Shape of one signal, without the batch.

        Raises:
            ValueError: If the shape is not ``(len(ch_names), time)`` with
                ``time`` a multiple of ``patch_size`` covering 1 to 16
                patches.
        """
        if len(shape) != 2:
            raise ValueError(
                f"LaBraM expects a (channels, time) signal, got shape {shape}."
            )
        n_channels, n_times = shape
        if n_channels != len(self.ch_names):
            raise ValueError(
                f"The signal has {n_channels} channels but ch_names has "
                f"{len(self.ch_names)} names."
            )
        n_patches, remainder = divmod(n_times, self.patch_size)
        if remainder != 0 or n_patches == 0:
            raise ValueError(
                f"The signal has {n_times} samples, which is not a positive "
                f"multiple of patch_size={self.patch_size}."
            )
        if n_patches > MAX_TIME_PATCHES:
            raise ValueError(
                f"The signal has {n_patches} patches of {self.patch_size} "
                f"samples; LaBraM has {MAX_TIME_PATCHES} temporal positions. "
                "Use shorter windows."
            )

    def load_pretrained_weights(
        self,
        checkpoint_path: str,
        strict: bool = False,
        map_location: str | None = None,
    ) -> None:
        """Load pre-trained encoder weights, for example ``labram-base.pth``.

        The classification head is never loaded. The official pre-training
        checkpoint has no ``fc_norm`` (the norm applied after mean pooling),
        which keeps its initialization, as in the official fine-tuning.

        Args:
            checkpoint_path: Path to the checkpoint. The official one is at
                https://github.com/935963004/LaBraM/tree/main/checkpoints.
            strict: Require every encoder parameter to be in the checkpoint.
                Default is False, since ``fc_norm`` is absent from the
                official file.
            map_location: Device to map the tensors to. Default is the
                device of the model.

        Raises:
            RuntimeError: If a tensor has the wrong shape, if the checkpoint
                has a weight the encoder does not have, or if it lacks one
                other than ``fc_norm`` (any missing one with ``strict``).
        """
        if map_location is None:
            map_location = str(self.device)
        state_dict = load_labram_state_dict(checkpoint_path, map_location)
        result = self.encoder.load_state_dict(state_dict, strict=False)
        missing = [
            key
            for key in result.missing_keys
            if strict or not key.startswith("fc_norm.")
        ]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"{checkpoint_path} does not match this LaBraM configuration: "
                f"missing {missing}, unexpected {list(result.unexpected_keys)}."
            )
        logger.info("Loaded LaBraM encoder weights from %s", checkpoint_path)

    def _encode(self, **kwargs: Any) -> torch.Tensor:
        """Scale, patch and encode the signal of a batch.

        Args:
            **kwargs: A batch holding the signal feature.

        Returns:
            Embeddings of shape ``(batch, embed_dim)``.
        """
        x = kwargs[self.feature_keys[0]].to(self.device).float()
        self._check_signal_shape(tuple(x.shape[1:]))
        x = x / self.signal_scale
        # (batch, channels, time) -> (batch, channels, patches, patch_size)
        x = x.reshape(x.shape[0], x.shape[1], -1, self.patch_size)
        return self.encoder(x, self.input_chans)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run LaBraM on a batch.

        Args:
            **kwargs: A batch from ``pyhealth.datasets.get_dataloader``:
                the signal feature of shape ``(batch, channels, time)`` and,
                optionally, the label. Pass ``embed=True`` to also return the
                embeddings.

        Returns:
            A dict with ``y_prob`` and ``logit`` of shape
            ``(batch, output_size)``, ``loss`` (scalar) and ``y_true`` when
            the batch has the label, and ``embed`` of shape
            ``(batch, embed_dim)`` when requested.
        """
        emb = self._encode(**kwargs)
        logits = self.head(emb)
        results = {
            "y_prob": self.label_processor.activation(logits),
            "logit": logits,
        }
        # Inference batches may come without labels; loss needs them.
        if self.label_keys[0] in kwargs:
            y_true = kwargs[self.label_keys[0]].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = emb
        return results

    def get_embeddings(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return the encoder embeddings of a batch.

        Args:
            **kwargs: A batch holding the signal feature of shape
                ``(batch, channels, time)``.

        Returns:
            A dict with ``embeddings`` of shape ``(batch, embed_dim)``.
        """
        return {"embeddings": self._encode(**kwargs)}
