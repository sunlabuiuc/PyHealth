"""WILLIE-MINI for wound classification on the WILLIE benchmark.

Author: Ruolong Mao (NetID: ruolong2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization
Paper link: https://arxiv.org/abs/2610.05341
Original code (MIT license): https://github.com/Qian-Group-HRI/Willie,
    notebook ``06_WILLIE_MINI.ipynb``.

This file holds the WILLIE-MINI network used by the example. MINI is the
smallest WILLIE model: one DINOv2-Small backbone (22.1M parameters), a
feature pyramid, wound-aware cross-scale attention (WA-CSA), a
mixture-of-experts classifier, a FiLM-conditioned segmentation decoder and an
anchor-free detection head, 34.3M parameters in total and 12.3M outside the
backbone. Boxes are not regressed: they come from connected components of the
predicted mask (see :func:`pyhealth.datasets.willie_wound.masks_to_boxes`).

Module and attribute names follow the released implementation so that the
published checkpoint (``QianGroup/willie-weights``, ``mini/``) loads with
``strict=True``; the released fold was trained at 518x518, the model trained
here uses 224x224 by default.

Experiments (the paper does not run either of them):

1. Medetec on/off. MINI is trained on all 918 training images and again on
   AZH only, and pressure and venous F1 are compared on the same 234 AZH test
   images (Appendix F notes the source imbalance but does not retrain).
   The same comparison is also run with an existing PyHealth model,
   ``pyhealth.models.TorchvisionModel`` (ResNet-18, ImageNet weights,
   ``--baseline resnet18``), on the identical data, splits and test images.
2. Mask-to-box sweep: threshold and minimum component size on the 400 FUSeg
   validation masks. The binary ground truth is shrunk to the working size
   with bilinear interpolation so the threshold has an effect, and AP@0.5 is
   measured against boxes from the full-resolution mask (0.5 / 20 pixels). A
   20-pixel component at 512x512 is about 4 pixels at 224x224.

Training follows the proposal: 224x224 input, batch size 8, AdamW with
1.5e-5 on the backbone and 1e-4 on the heads, at most 50 epochs, weighted
cross-entropy for classification, an equal mix of BCE and Dice for
segmentation and the router load-balancing term. Classification and
segmentation batches alternate; the checkpoint with the best
``0.4 * accuracy + 0.4 * Dice + 0.2 * AP@0.5`` on the validation data is kept.
Boxes are never regressed: they come from the predicted mask.

Not reproduced from the paper's recipe: data augmentation (flips, rotation,
colour jitter, random erasing), the exponential moving average of the
weights, weighted sampling, label smoothing, five-fold cross-validation with
an ensemble, and test-time augmentation. The schedule is a single cosine
decay without restarts. The missing augmentation probably contributes to the
overfitting noted below.

Results (Colab T4; 234 AZH test images with 62 venous, 50 no wound, 46
diabetic, 42 surgical and 34 pressure). First MINI run, seed 42:

=============  =======  =====  ======  ===========  ========  ========
Training set   Images   Acc.   Macro   Pressure F1  Venous    Best
                                F1                   F1        epoch
=============  =======  =====  ======  ===========  ========  ========
All (Medetec)  918      0.726  0.717   0.556        0.748     36
AZH only       596      0.645  0.632   0.408        0.763     39
=============  =======  =====  ======  ===========  ========  ========

Medetec adds 142 pressure and 111 venous training images to the 87 and 159
from AZH. In this first run pressure F1 rises by 0.15 and venous F1 does not
move (-0.015), but that is one seed and 34 pressure test images, so it is
repeated below with three seeds.

Three seeds (42, 43, 44; mean and sample standard deviation over the seeds,
same 234 test images, MINI at 224x224, ResNet-18 from
``pyhealth.models.TorchvisionModel`` with ImageNet weights, AdamW 1e-4, batch
8, at most 50 epochs, early stopping on validation accuracy with patience
12)::

    model / training set  Acc.          Macro-F1      Pressure F1   Venous F1
    MINI, all (Medetec)   0.694+-0.057  0.687+-0.048  0.478+-0.073  0.728+-0.042
    MINI, AZH only        0.672+-0.024  0.658+-0.029  0.401+-0.055  0.739+-0.022
    ResNet-18, all        0.774+-0.015  0.731+-0.026  0.442+-0.066  0.830+-0.017
    ResNet-18, AZH only   0.783+-0.037  0.743+-0.050  0.425+-0.146  0.828+-0.029

The Medetec effect on pressure F1 is not robust. For MINI the paired gap is
+0.15, +0.12 and -0.04 (mean +0.08, about one standard deviation); for
ResNet-18 it is +0.07, -0.08 and +0.06 (mean +0.02). Venous F1 and accuracy
barely change. With three seeds and 34 pressure images this does not show
that Medetec helps, only that MINI leans that way. At 224x224 and 50 epochs
the ResNet-18 baseline reaches a higher test accuracy (0.77 to 0.78) than the
MINI trained here (0.67 to 0.69), so these MINI runs do not match the paper's
claim of a clear advantage for the larger model.

Both arms trained at 224x224 and
stay below the released fold 0, which was trained at 518x518 and scores 0.880
accuracy, 0.859 macro-F1, 0.655 pressure F1 and 0.894 venous F1 on the same
images (loaded with ``strict=True``).

Against the paper's MINI (88.90% accuracy as a five-fold ensemble, Dice 81.80
and AP@0.5 84.60, the figures quoted in the proposal) the runs here
are lower, as expected for one fold at 224x224. Validation scores of the
best-epoch checkpoints, seed 42 (segmentation on the 400 FUSeg validation masks at
224x224, boxes from the predicted mask with 0.5 and 20 pixels; the
classification validation sets hold 162 and 100 images, so those two
accuracies are not comparable):

=============  ==========  =====  ======
Training set   Val. acc.   Dice   AP@0.5
=============  ==========  =====  ======
All (Medetec)  0.784       0.754  0.757
AZH only       0.730       0.738  0.755
=============  ==========  =====  ======

The classification loss on the training images is below 6e-4 at the best
epoch while validation accuracy is 0.73 to 0.78, so the classifier overfits
the 918 and 596 training images. Dice is 6 to 8 points and AP@0.5 about 9
points below the paper's MINI.

Mask-to-box sweep, AP@0.5 on the 400 FUSeg validation masks (rows: threshold,
columns: minimum component size in pixels of the 224x224 mask)::

    thr \\ min_px     0      5     10     20     40     80
    0.3            0.998  1.000  0.990  0.967  0.928  0.844
    0.5            0.984  0.989  0.971  0.951  0.920  0.819
    0.7            0.967  0.974  0.960  0.941  0.903  0.803

The threshold moves AP by about 0.03 over 0.3 to 0.7; the minimum size
matters more, because components that are small in the ground truth are
dropped. The paper's rule (0.5 and 20 pixels at 512x512, about 5 pixels at
224x224) scores 0.989. This uses shrunken ground-truth masks, so it bounds
the sensitivity of the rule and does not measure a trained network.

Usage::

    # parameter counts, and a strict load of a released fold
    python examples/willie_wound_classification_willie_mini.py
    python examples/willie_wound_classification_willie_mini.py \\
        --checkpoint willie_mini_fold0_best.pt

    # train both arms of experiment 1 (resumes from --out-dir if interrupted)
    python examples/willie_wound_classification_willie_mini.py \\
        --root /content/willie --out-dir /content/drive/MyDrive/willie/runs

    # the same Medetec on/off comparison with an existing PyHealth model
    python examples/willie_wound_classification_willie_mini.py \\
        --root /content/willie --baseline resnet18 --out-dir runs

    # released fold 0, scored once on the 234 AZH test images at 518x518
    python examples/willie_wound_classification_willie_mini.py \\
        --root /content/willie --eval-released \\
        --checkpoint willie_mini_fold0_best.pt --out-dir runs

    # experiment 2: mask-to-box threshold / minimum-size sweep
    python examples/willie_wound_classification_willie_mini.py \\
        --root /content/willie --box-sweep --out-dir runs

    # one-minute smoke test on a synthetic dataset
    python examples/willie_wound_classification_willie_mini.py --synthetic \\
        --epochs 1 --image-size 28 --batch-size 2 --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn
from torch.utils.data import DataLoader

from pyhealth.datasets import WillieWoundDataset, get_dataloader
from pyhealth.datasets.willie_wound import (
    WILLIE_WOUND_CLASSES,
    average_precision_at_iou,
    masks_to_boxes,
)
from pyhealth.tasks import WillieWoundClassification, WillieWoundSegmentation

RELEASED_IMG_SIZE = 518
"""Input size of the released MINI checkpoints (37 x 37 DINOv2 patches)."""


@dataclass
class WillieMiniConfig:
    """Hyper-parameters of WILLIE-MINI.

    Defaults match the MINI variant of the released code, except ``img_size``
    which defaults to the 224 used for training in this example. Use
    :meth:`released` for the configuration of the published checkpoints.

    Args:
        backbone_name: DINOv2 entry point in ``facebookresearch/dinov2``.
        backbone_dim: Channel width of the backbone tokens.
        backbone_layers: Indices of the transformer blocks that feed the
            feature pyramid.
        img_size: Input resolution; must be a multiple of ``patch_size``.
        patch_size: DINOv2 patch size.
        fpn_dim: Channel width of the feature pyramid (multiple of 32).
        fpn_levels: Number of pyramid levels (equal to ``len(backbone_layers)``).
        wa_csa_layers: Number of WA-CSA layers.
        wa_csa_heads: Attention heads in WA-CSA (divides ``fpn_dim``).
        wa_csa_dropout: Attention dropout of WA-CSA.
        num_classes: Number of wound classes.
        num_experts: Experts in the classification mixture.
        top_k_experts: Experts used per image.
        cls_embed_dim: Width of the wound embedding passed to the decoder.
        seg_out_channels: Channels of the segmentation logits.
        pscse_reduction: Channel reduction of the P-scSE blocks.

    Raises:
        ValueError: If ``img_size`` is not a multiple of ``patch_size`` or the
            number of pyramid levels does not match ``backbone_layers``.

    Examples:
        >>> WillieMiniConfig().grid_size
        16
        >>> WillieMiniConfig.released().grid_size
        37
    """

    backbone_name: str = "dinov2_vits14"
    backbone_dim: int = 384
    backbone_layers: tuple[int, ...] = (2, 5, 8, 11)
    img_size: int = 224
    patch_size: int = 14
    fpn_dim: int = 256
    fpn_levels: int = 4
    wa_csa_layers: int = 1
    wa_csa_heads: int = 8
    wa_csa_dropout: float = 0.1
    num_classes: int = 5
    num_experts: int = 2
    top_k_experts: int = 2
    cls_embed_dim: int = 128
    seg_out_channels: int = 1
    pscse_reduction: int = 16

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if self.img_size % self.patch_size != 0:
            raise ValueError(
                f"img_size ({self.img_size}) must be a multiple of "
                f"patch_size ({self.patch_size})."
            )
        if self.fpn_levels != len(self.backbone_layers):
            raise ValueError(
                f"fpn_levels ({self.fpn_levels}) must equal "
                f"len(backbone_layers) ({len(self.backbone_layers)})."
            )

    @property
    def grid_size(self) -> int:
        """Side length of the DINOv2 patch grid."""
        return self.img_size // self.patch_size

    @classmethod
    def released(cls) -> WillieMiniConfig:
        """Return the configuration of the published MINI checkpoints."""
        return cls(img_size=RELEASED_IMG_SIZE)


class _Dinov2MultiScale(nn.Module):
    """DINOv2 backbone with forward hooks exposing intermediate patch maps.

    Args:
        cfg: Model configuration.
        pretrained: Download the DINOv2 weights through ``torch.hub``. Use
            ``False`` when the weights come from a WILLIE checkpoint.
        backbone: Ready-made backbone (exposes ``blocks``); skips ``torch.hub``.
    """

    def __init__(
        self,
        cfg: WillieMiniConfig,
        pretrained: bool = True,
        backbone: nn.Module | None = None,
    ) -> None:
        """Load the DINOv2 backbone and hook the blocks in ``cfg.backbone_layers``."""
        super().__init__()
        self.cfg = cfg
        self.features: dict[int, torch.Tensor] = {}
        if backbone is None:
            backbone = torch.hub.load(
                "facebookresearch/dinov2", cfg.backbone_name, pretrained=pretrained
            )
        self.backbone = backbone
        self._hook_handles = []
        for idx in cfg.backbone_layers:
            handle = self.backbone.blocks[idx].register_forward_hook(
                self._make_hook(idx)
            )
            self._hook_handles.append(handle)

    def _make_hook(self, idx: int) -> Any:
        """Build the hook that stores the patch tokens of block ``idx``."""

        def hook(module: nn.Module, inputs: Any, output: torch.Tensor) -> None:
            """Store the patch tokens of the block as a ``(B, C, G, G)`` map."""
            grid = self.cfg.grid_size
            self.features[idx] = rearrange(
                output[:, 1:, :], "b (h w) d -> b d h w", h=grid, w=grid
            )

        return hook

    def set_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze every backbone parameter."""
        for param in self.backbone.parameters():
            param.requires_grad = not frozen

    def forward(self, images: torch.Tensor) -> list[torch.Tensor]:
        """Return one ``(B, C, G, G)`` map per hooked block."""
        self.features.clear()
        if images.shape[-1] != self.cfg.img_size:
            images = F.interpolate(
                images,
                size=self.cfg.img_size,
                mode="bilinear",
                align_corners=False,
            )
        self.backbone(images)
        return [self.features[idx] for idx in self.cfg.backbone_layers]


class _FeaturePyramidNeck(nn.Module):
    """Top-down feature pyramid over the hooked backbone maps."""

    def __init__(self, cfg: WillieMiniConfig) -> None:
        """Create the lateral and top-down convolutions of the pyramid."""
        super().__init__()
        in_dim, dim = cfg.backbone_dim, cfg.fpn_dim
        self.laterals = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(in_dim, dim, 1, bias=False),
                    nn.GroupNorm(32, dim),
                    nn.GELU(),
                )
                for _ in range(cfg.fpn_levels)
            ]
        )
        self.smooth = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, dim, 3, padding=1, bias=False),
                    nn.GroupNorm(32, dim),
                    nn.GELU(),
                )
                for _ in range(cfg.fpn_levels)
            ]
        )

    def forward(self, features: list[torch.Tensor]) -> list[torch.Tensor]:
        """Fuse the maps from coarse to fine and smooth each level."""
        laterals = [self.laterals[i](features[i]) for i in range(len(features))]
        pyramid: list[torch.Tensor | None] = [None] * len(features)
        pyramid[-1] = laterals[-1]
        for i in range(len(features) - 2, -1, -1):
            up = F.interpolate(
                pyramid[i + 1],
                size=laterals[i].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pyramid[i] = laterals[i] + up
        return [self.smooth[i](pyramid[i]) for i in range(len(features))]


class _WoundAwareCrossScaleAttention(nn.Module):
    """Bidirectional cross-attention between two pyramid levels (WA-CSA).

    Args:
        cfg: Model configuration.
        level_idx: Index of the level pair. Pairs after the first use
            ``scaled_dot_product_attention``, as in the released code.
    """

    def __init__(self, cfg: WillieMiniConfig, level_idx: int = 0) -> None:
        """Create the attention layers for pyramid level ``level_idx``."""
        super().__init__()
        dim = cfg.fpn_dim
        self.heads = cfg.wa_csa_heads
        self.head_dim = dim // self.heads
        self.scale = self.head_dim**-0.5
        self.use_sdpa = level_idx > 0
        self.dropout_p = cfg.wa_csa_dropout

        self.q_f = nn.Linear(dim, dim, bias=False)
        self.k_c = nn.Linear(dim, dim, bias=False)
        self.v_c = nn.Linear(dim, dim, bias=False)
        self.q_c = nn.Linear(dim, dim, bias=False)
        self.k_f = nn.Linear(dim, dim, bias=False)
        self.v_f = nn.Linear(dim, dim, bias=False)
        self.out_f = nn.Linear(dim, dim, bias=False)
        self.out_c = nn.Linear(dim, dim, bias=False)

        self.gate_f = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, 1),
            nn.Sigmoid(),
        )
        self.gate_c = nn.Sequential(
            nn.Conv2d(dim, dim // 4, 1),
            nn.GELU(),
            nn.Conv2d(dim // 4, 1, 1),
            nn.Sigmoid(),
        )

        self.alpha_f = nn.Parameter(torch.zeros(1))
        self.alpha_c = nn.Parameter(torch.zeros(1))
        self.norm_f = nn.LayerNorm(dim)
        self.norm_c = nn.LayerNorm(dim)
        self.drop = nn.Dropout(cfg.wa_csa_dropout)

    def _attend(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
    ) -> torch.Tensor:
        """Multi-head attention over ``(B, N, C)`` token sequences."""
        query = rearrange(query, "b n (h d) -> b h n d", h=self.heads)
        key = rearrange(key, "b n (h d) -> b h n d", h=self.heads)
        value = rearrange(value, "b n (h d) -> b h n d", h=self.heads)
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(
                query,
                key,
                value,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            weights = (query @ key.transpose(-2, -1)) * self.scale
            out = self.drop(weights.softmax(-1)) @ value
        return rearrange(out, "b h n d -> b n (h d)")

    def forward(
        self, fine: torch.Tensor, coarse: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exchange information between a fine and a coarse level."""
        height = fine.shape[2]
        fine_seq = self.norm_f(rearrange(fine, "b c h w -> b (h w) c"))
        coarse_seq = self.norm_c(rearrange(coarse, "b c h w -> b (h w) c"))

        fine_up = rearrange(
            self.out_f(
                self._attend(
                    self.q_f(fine_seq), self.k_c(coarse_seq), self.v_c(coarse_seq)
                )
            ),
            "b (h w) c -> b c h w",
            h=height,
        )
        coarse_up = rearrange(
            self.out_c(
                self._attend(
                    self.q_c(coarse_seq), self.k_f(fine_seq), self.v_f(fine_seq)
                )
            ),
            "b (h w) c -> b c h w",
            h=height,
        )
        return (
            fine + torch.tanh(self.alpha_f) * fine_up * self.gate_f(fine),
            coarse + torch.tanh(self.alpha_c) * coarse_up * self.gate_c(coarse),
        )


class _WaCsaStack(nn.Module):
    """Stack of WA-CSA layers applied to neighbouring pyramid levels."""

    def __init__(self, cfg: WillieMiniConfig) -> None:
        """Create ``cfg.wa_csa_layers`` WA-CSA layers."""
        super().__init__()
        pairs = cfg.fpn_levels - 1
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [_WoundAwareCrossScaleAttention(cfg, p) for p in range(pairs)]
                )
                for _ in range(cfg.wa_csa_layers)
            ]
        )

    def forward(self, pyramid: list[torch.Tensor]) -> list[torch.Tensor]:
        """Apply every layer to every neighbouring pair of levels."""
        for layer in self.layers:
            levels = list(pyramid)
            for i, attention in enumerate(layer):
                levels[i], levels[i + 1] = attention(levels[i], levels[i + 1])
            pyramid = levels
        return pyramid


class _Expert(nn.Module):
    """One MLP expert of the classification mixture."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int) -> None:
        """Create the two-layer expert network."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hidden, d_out),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Map ``(N, d_in)`` features to ``(N, d_out)`` logits."""
        return self.net(inputs)


class _TopKRouter(nn.Module):
    """Top-k softmax router that stores a load-balancing loss."""

    def __init__(self, d_in: int, num_experts: int, top_k: int = 2) -> None:
        """Create the router that picks ``top_k`` of ``num_experts``."""
        super().__init__()
        self.num_experts, self.top_k = num_experts, top_k
        self.gate = nn.Linear(d_in, num_experts, bias=False)
        self.aux_loss: torch.Tensor | float = 0.0

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the normalised top-k weights and expert indices."""
        probs = F.softmax(self.gate(inputs), -1)
        weights, indices = torch.topk(probs, self.top_k, -1)
        weights = weights / weights.sum(-1, keepdim=True)
        uniform = torch.ones(self.num_experts, device=inputs.device)
        self.aux_loss = F.mse_loss(probs.mean(0), uniform / self.num_experts)
        return weights, indices


class _ClassificationDecoder(nn.Module):
    """Multi-scale pooling, mixture of experts, logits and wound embedding."""

    def __init__(self, cfg: WillieMiniConfig) -> None:
        """Create the pooling, router, experts and classifier."""
        super().__init__()
        dim = cfg.fpn_dim
        self.cfg = cfg
        self.pools = nn.ModuleList(
            [
                nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(1))
                for _ in range(cfg.fpn_levels)
            ]
        )
        self.scale_attn = nn.Sequential(
            nn.Linear(cfg.fpn_levels, cfg.fpn_levels), nn.Softmax(-1)
        )
        self.pre = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.GELU())
        self.experts = nn.ModuleList(
            [_Expert(dim, dim * 2, cfg.num_classes) for _ in range(cfg.num_experts)]
        )
        self.router = _TopKRouter(dim, cfg.num_experts, cfg.top_k_experts)
        self.embed_head = nn.Sequential(
            nn.Linear(dim, cfg.cls_embed_dim),
            nn.LayerNorm(cfg.cls_embed_dim),
            nn.GELU(),
        )

    def forward(self, pyramid: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return class logits ``(B, C)`` and the wound embedding."""
        batch = pyramid[0].shape[0]
        pooled = torch.stack(
            [self.pools[i](pyramid[i]) for i in range(self.cfg.fpn_levels)], 1
        )
        scale_weights = self.scale_attn(
            torch.ones(batch, self.cfg.fpn_levels, device=pooled.device)
        )
        fused = self.pre((pooled * scale_weights.unsqueeze(-1)).sum(1))
        weights, indices = self.router(fused)
        logits = torch.zeros(batch, self.cfg.num_classes, device=fused.device)
        for k in range(self.cfg.top_k_experts):
            for expert_id in range(self.cfg.num_experts):
                chosen = indices[:, k] == expert_id
                if chosen.any():
                    logits[chosen] += weights[chosen, k : k + 1] * self.experts[
                        expert_id
                    ](fused[chosen])
        return logits, self.embed_head(fused)


class _ChannelSE(nn.Module):
    """Squeeze-and-excitation over channels."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        """Create the channel squeeze-and-excitation gate."""
        super().__init__()
        mid = max(channels // reduction, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(channels, mid, bias=False),
            nn.ReLU(True),
            nn.Linear(mid, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Rescale the channels of ``inputs``."""
        return inputs * self.fc(inputs).view(inputs.shape[0], -1, 1, 1)


class _SpatialSE(nn.Module):
    """Squeeze-and-excitation over space."""

    def __init__(self, channels: int) -> None:
        """Create the spatial squeeze-and-excitation gate."""
        super().__init__()
        self.conv = nn.Conv2d(channels, 1, 1, bias=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Rescale every position of ``inputs``."""
        return inputs * torch.sigmoid(self.conv(inputs))


class _ParallelScSE(nn.Module):
    """P-scSE: additive plus maxout of channel and spatial SE (FUSegNet).

    Args:
        channels: Number of channels.
        reduction: Channel reduction of the channel SE.
        shortened: Use only the additive branch (top decoder stage).
    """

    def __init__(
        self, channels: int, reduction: int = 16, shortened: bool = False
    ) -> None:
        """Create the parallel channel and spatial gates."""
        super().__init__()
        self.shortened = shortened
        self.cse_a = _ChannelSE(channels, reduction)
        self.sse_a = _SpatialSE(channels)
        if not shortened:
            self.cse_m = _ChannelSE(channels, reduction)
            self.sse_m = _SpatialSE(channels)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Combine the channel and spatial excitation branches."""
        added = self.cse_a(inputs) + self.sse_a(inputs)
        if self.shortened:
            return added
        return added + torch.max(self.cse_m(inputs), self.sse_m(inputs))


class _FiLMConditioner(nn.Module):
    """Feature-wise modulation of decoder features by the wound embedding."""

    def __init__(self, embed_dim: int, feat_dim: int) -> None:
        """Create the FiLM scale and shift projections."""
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(embed_dim, feat_dim), nn.Sigmoid())
        self.beta = nn.Linear(embed_dim, feat_dim)

    def forward(self, features: torch.Tensor, embed: torch.Tensor) -> torch.Tensor:
        """Scale and shift ``features`` using ``embed``."""
        gamma = self.gamma(embed).unsqueeze(-1).unsqueeze(-1) + 1.0
        beta = self.beta(embed).unsqueeze(-1).unsqueeze(-1)
        return gamma * features + beta


class _PscSEDecoderStage(nn.Module):
    """Conv, P-scSE, Conv. The top stage uses the shortened P-scSE."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        reduction: int = 16,
        shortened: bool = False,
    ) -> None:
        """Create the two convolutions and the P-scSE block of one stage."""
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )
        self.pscse = _ParallelScSE(out_channels, reduction, shortened)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(True),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run the stage."""
        return self.conv2(self.pscse(self.conv1(inputs)))


class _SegmentationDecoder(nn.Module):
    """Progressive coarse-to-fine decoder conditioned on the wound embedding."""

    def __init__(self, cfg: WillieMiniConfig) -> None:
        """Create the FiLM-conditioned mask decoder."""
        super().__init__()
        self.cfg = cfg
        dim = cfg.fpn_dim
        self.films = nn.ModuleList(
            [_FiLMConditioner(cfg.cls_embed_dim, dim) for _ in range(cfg.fpn_levels)]
        )
        self.stages = nn.ModuleList(
            [
                _PscSEDecoderStage(
                    dim * 2,
                    dim,
                    cfg.pscse_reduction,
                    shortened=(i == cfg.fpn_levels - 2),
                )
                for i in range(cfg.fpn_levels - 1)
            ]
        )
        self.head = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 2),
            nn.ReLU(True),
            nn.Conv2d(dim // 2, dim // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(dim // 4),
            nn.ReLU(True),
            nn.Conv2d(dim // 4, cfg.seg_out_channels, 1),
        )

    def forward(
        self,
        pyramid: list[torch.Tensor],
        wound_embed: torch.Tensor,
        target_size: int | None = None,
    ) -> torch.Tensor:
        """Return mask logits ``(B, 1, S, S)`` with ``S = target_size``."""
        if target_size is None:
            target_size = self.cfg.img_size
        levels = self.cfg.fpn_levels
        conditioned = [self.films[i](pyramid[i], wound_embed) for i in range(levels)]
        x = conditioned[-1]
        for step in range(levels - 1):
            skip = conditioned[levels - 2 - step]
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = self.stages[step](torch.cat([x, skip], 1))
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.head(x)


class _DetectionDecoder(nn.Module):
    """Anchor-free detection head.

    The released checkpoint contains it, so it is kept for strict loading and
    for the 34.3M parameter count. WILLIE takes boxes from the mask and puts
    no box loss in the joint objective, so training here never uses it.
    """

    def __init__(self, cfg: WillieMiniConfig) -> None:
        """Create the anchor-free detection head."""
        super().__init__()
        dim = cfg.fpn_dim
        self.level_w = nn.Parameter(torch.ones(cfg.fpn_levels) / cfg.fpn_levels)
        self.shared = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, 3, padding=1, bias=False),
            nn.GroupNorm(32, dim),
            nn.GELU(),
        )
        self.obj = nn.Conv2d(dim, 1, 1)
        self.bbox = nn.Sequential(
            nn.Conv2d(dim, dim // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(dim // 2, 4, 1),
            nn.Sigmoid(),
        )
        self.cls = nn.Conv2d(dim, cfg.num_classes, 1)

    def forward(self, pyramid: list[torch.Tensor]) -> dict[str, torch.Tensor]:
        """Return objectness, normalised box and class maps."""
        weights = F.softmax(self.level_w, 0)
        target = pyramid[0].shape[-2:]
        fused = sum(
            weights[i]
            * (
                F.interpolate(p, target, mode="bilinear", align_corners=False)
                if p.shape[-2:] != target
                else p
            )
            for i, p in enumerate(pyramid)
        )
        features = self.shared(fused)
        return {
            "objectness": self.obj(features),
            "bbox": self.bbox(features),
            "det_cls": self.cls(features),
        }


class WillieMini(nn.Module):
    """WILLIE-MINI: DINOv2-Small, pyramid, WA-CSA and three task heads.

    The classification head produces logits and a wound embedding that
    conditions the segmentation decoder (the WTCS bridge). Localization boxes
    are derived from the predicted mask with :meth:`predict_boxes`.

    Args:
        cfg: Model configuration. Defaults to :class:`WillieMiniConfig`.
        pretrained_backbone: Download the DINOv2 weights through
            ``torch.hub``. Use ``False`` when loading a WILLIE checkpoint.
        backbone: Ready-made backbone, used instead of ``torch.hub`` (tests).
        freeze_backbone: Freeze the DINOv2 weights. The proposal fine-tunes
            the backbone with a smaller learning rate, so the default is
            ``False``.

    Examples:
        >>> model = WillieMini(WillieMiniConfig(img_size=224))  # doctest: +SKIP
        >>> out = model(torch.randn(2, 3, 224, 224))  # doctest: +SKIP
        >>> out["cls_logits"].shape  # doctest: +SKIP
        torch.Size([2, 5])
    """

    def __init__(
        self,
        cfg: WillieMiniConfig | None = None,
        pretrained_backbone: bool = True,
        backbone: nn.Module | None = None,
        freeze_backbone: bool = False,
    ) -> None:
        """Build WILLIE-MINI from ``cfg`` (default :class:`WillieMiniConfig`)."""
        super().__init__()
        self.cfg = cfg if cfg is not None else WillieMiniConfig()
        self.encoder = _Dinov2MultiScale(self.cfg, pretrained_backbone, backbone)
        self.fpn = _FeaturePyramidNeck(self.cfg)
        self.wa_csa = _WaCsaStack(self.cfg)
        self.cls_decoder = _ClassificationDecoder(self.cfg)
        self.seg_decoder = _SegmentationDecoder(self.cfg)
        self.det_decoder = _DetectionDecoder(self.cfg)
        self.set_backbone_frozen(freeze_backbone)

    def set_backbone_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze the DINOv2 backbone."""
        self.encoder.set_frozen(frozen)

    def backbone_parameters(self) -> list[nn.Parameter]:
        """Parameters of the DINOv2 backbone."""
        return list(self.encoder.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        """Parameters of everything except the DINOv2 backbone."""
        return [
            param
            for name, param in self.named_parameters()
            if not name.startswith("encoder.")
        ]

    def parameter_counts(self) -> dict[str, int]:
        """Return the total, backbone and head parameter counts."""
        backbone = sum(p.numel() for p in self.backbone_parameters())
        heads = sum(p.numel() for p in self.head_parameters())
        return {"total": backbone + heads, "backbone": backbone, "heads": heads}

    @property
    def router_aux_loss(self) -> torch.Tensor | float:
        """Load-balancing loss of the expert router from the last forward."""
        return self.cls_decoder.router.aux_loss

    def forward(
        self,
        images: torch.Tensor,
        target_seg_size: int | None = None,
        with_segmentation: bool = True,
        with_detection: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Run the network.

        Args:
            images: Normalised RGB batch ``(B, 3, H, W)``. It is resized to
                ``cfg.img_size`` when ``H`` differs.
            target_seg_size: Side length of the mask logits. Defaults to
                ``cfg.img_size``.
            with_segmentation: Also compute the mask logits.
            with_detection: Also compute the detection head outputs.

        Returns:
            ``cls_logits`` ``(B, num_classes)``, ``wound_embed`` and, when
            requested, ``seg_mask`` logits ``(B, 1, S, S)`` and the detection
            maps ``det_objectness``, ``det_bbox`` and ``det_cls``.
        """
        pyramid = self.wa_csa(self.fpn(self.encoder(images)))
        logits, embed = self.cls_decoder(pyramid)
        out = {"cls_logits": logits, "wound_embed": embed}
        if with_segmentation:
            out["seg_mask"] = self.seg_decoder(pyramid, embed, target_seg_size)
        if with_detection:
            det = self.det_decoder(pyramid)
            out["det_objectness"] = det["objectness"]
            out["det_bbox"] = det["bbox"]
            out["det_cls"] = det["det_cls"]
        return out

    @torch.no_grad()
    def predict_boxes(
        self,
        seg_logits: torch.Tensor,
        threshold: float = 0.5,
        min_component_pixels: int = 20,
    ) -> list[list[tuple[float, float, float, float]]]:
        """Turn mask logits into boxes with the WILLIE mask-to-box rule.

        Args:
            seg_logits: Mask logits ``(B, 1, S, S)``.
            threshold: Probability threshold of the mask.
            min_component_pixels: Components smaller than this are dropped.

        Returns:
            Per image, the ``(x1, y1, x2, y2)`` pixel boxes of the kept
            connected components.
        """
        probabilities = torch.sigmoid(seg_logits).float().cpu().numpy()[:, 0]
        return [
            masks_to_boxes(
                probability,
                threshold=threshold,
                min_component_pixels=min_component_pixels,
            )
            for probability in probabilities
        ]


def _numpy_safe_globals() -> list[Any]:
    """Return the numpy types that ``torch.load(weights_only=True)`` may use.

    The released checkpoints store their validation metrics as numpy scalars.
    """
    core = getattr(np, "_core", None) or getattr(np, "core", None)
    scalar = getattr(getattr(core, "multiarray", None), "scalar", None)
    dtypes = getattr(np, "dtypes", None)
    found = [scalar, np.dtype] + [
        getattr(dtypes, name)
        for name in dir(dtypes or object())
        if name.endswith("DType")
    ]
    return [item for item in found if item is not None]


def load_released_checkpoint(
    model: WillieMini,
    path: str | Path,
    map_location: str = "cpu",
    trusted: bool = False,
) -> dict[str, Any]:
    """Load a released WILLIE-MINI checkpoint with ``strict=True``.

    The file is read with ``weights_only=True`` first, which accepts tensors,
    plain containers and numpy scalars only. A file that needs other Python
    objects is refused unless ``trusted=True``.

    Args:
        model: A :class:`WillieMini` built from
            :meth:`WillieMiniConfig.released` for the published weights.
        path: Path to ``willie_mini_fold*_best.pt``.
        map_location: Device for the loaded tensors.
        trusted: Allow full unpickling. Only for files from a trusted source.

    Returns:
        The checkpoint dictionary (``config``, ``metrics``, ``epoch`` ...).

    Raises:
        RuntimeError: If the file needs ``trusted=True``.
        FileNotFoundError: If ``path`` does not exist.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {path}")
    if trusted:
        checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    else:
        try:
            with torch.serialization.safe_globals(_numpy_safe_globals()):
                checkpoint = torch.load(
                    path, map_location=map_location, weights_only=True
                )
        except pickle.UnpicklingError as error:
            raise RuntimeError(
                f"{path} holds objects other than tensors; pass trusted=True "
                "only if you trust the file."
            ) from error
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return checkpoint


LR_BACKBONE = 1.5e-5
"""AdamW learning rate of the DINOv2 backbone (proposal)."""
LR_HEAD = 1e-4
"""AdamW learning rate of everything outside the backbone (proposal)."""
WEIGHT_DECAY = 1e-4
AUX_LOSS_WEIGHT = 0.01
"""Weight of the router load-balancing loss (value of the released code)."""
GRAD_CLIP = 1.0
BATCH_SIZE = 8
MAX_EPOCHS = 50
PATIENCE = 12
IMAGE_SIZE = 224
MASK_THRESHOLD = 0.5
MIN_COMPONENT_PIXELS = 20
SCORE_WEIGHTS = (0.4, 0.4, 0.2)
"""Weights of accuracy, Dice and AP@0.5 in the checkpoint score."""
ARMS: dict[str, bool] = {"with_medetec": True, "azh_only": False}
"""Experiment 1 arms and their ``include_medetec`` setting."""


@dataclass
class TrainConfig:
    """Training settings; the defaults are the ones of the proposal.

    Args:
        image_size: Input size; the mask logits use the same size.
        batch_size: Images per classification batch and per mask batch.
        epochs: Maximum number of epochs.
        patience: Epochs without a better score before stopping.
        lr_backbone: AdamW learning rate of the backbone.
        lr_head: AdamW learning rate of the heads.
        weight_decay: AdamW weight decay.
        aux_weight: Weight of the router load-balancing loss.
        grad_clip: Gradient-norm clip.
        seed: Seed for Python, NumPy, PyTorch and the loaders.
        num_workers: Data-loader workers.
        device: ``"auto"``, ``"cpu"`` or ``"cuda"``.
        amp: Use fp16 autocast when running on a GPU.
        max_samples: Cap on every split, for smoke tests only.
        out_dir: Folder for checkpoints and ``results.json`` (one sub-folder
            per arm). Put it on Google Drive in Colab.
        cache_dir: PyHealth cache directory.
    """

    image_size: int = IMAGE_SIZE
    batch_size: int = BATCH_SIZE
    epochs: int = MAX_EPOCHS
    patience: int = PATIENCE
    lr_backbone: float = LR_BACKBONE
    lr_head: float = LR_HEAD
    weight_decay: float = WEIGHT_DECAY
    aux_weight: float = AUX_LOSS_WEIGHT
    grad_clip: float = GRAD_CLIP
    seed: int = 42
    num_workers: int = 0
    device: str = "auto"
    amp: bool = True
    max_samples: int | None = None
    out_dir: str = "willie_mini_runs"
    cache_dir: str | None = None


def resolve_device(name: str) -> torch.device:
    """Return the torch device for ``name`` (``"auto"`` prefers CUDA)."""
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _autocast(device: torch.device, enabled: bool) -> Any:
    """Return an fp16 autocast context, or a no-op when disabled."""
    if not enabled:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=torch.float16)


def split_indices(samples: Any) -> dict[str, list[int]]:
    """Group the indices of a sample dataset by its ``split`` field."""
    buckets: dict[str, list[int]] = defaultdict(list)
    for index in range(len(samples)):
        buckets[str(samples[index]["split"])].append(index)
    return dict(buckets)


def make_loader(
    samples: Any,
    indices: Sequence[int],
    cfg: TrainConfig,
    shuffle: bool,
) -> DataLoader | None:
    """Build a loader over ``indices`` (``None`` when there are none)."""
    chosen = list(indices)
    if cfg.max_samples is not None:
        chosen = chosen[: max(0, cfg.max_samples)]
    if not chosen:
        return None
    return get_dataloader(
        samples.subset(chosen),
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        seed=cfg.seed,
        num_workers=cfg.num_workers,
    )


def compute_class_weights(
    samples: Any, indices: Sequence[int], num_classes: int
) -> torch.Tensor:
    """Balanced class weights ``n / (classes * count)`` from training labels."""
    counts = torch.zeros(num_classes)
    for index in indices:
        counts[int(samples[index]["label"])] += 1
    counts = counts.clamp(min=1.0)
    return counts.sum() / (num_classes * counts)


def dice_loss(
    logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0
) -> torch.Tensor:
    """Soft Dice loss averaged over the batch."""
    probs = torch.sigmoid(logits).flatten(1)
    truth = target.flatten(1)
    inter = (probs * truth).sum(1)
    union = probs.sum(1) + truth.sum(1)
    return 1.0 - ((2.0 * inter + smooth) / (union + smooth)).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Equal mix of binary cross-entropy and Dice (proposal)."""
    bce = F.binary_cross_entropy_with_logits(logits, target)
    return 0.5 * bce + 0.5 * dice_loss(logits, target)


def dice_per_image(
    probs: torch.Tensor, target: torch.Tensor, threshold: float = MASK_THRESHOLD
) -> list[float]:
    """Hard Dice per image; two empty masks score 1.0 as in the released code."""
    pred = (probs > threshold).float().flatten(1)
    truth = (target > 0.5).float().flatten(1)
    scores: list[float] = []
    for p, t in zip(pred, truth):
        union = float(p.sum() + t.sum())
        scores.append(1.0 if union == 0 else float(2.0 * (p * t).sum()) / union)
    return scores


def per_class_f1(
    y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]
) -> dict[str, float]:
    """One-vs-rest F1 for every class."""
    truth = np.asarray(y_true)
    pred = np.asarray(y_pred)
    scores: dict[str, float] = {}
    for index, name in enumerate(class_names):
        tp = int(((truth == index) & (pred == index)).sum())
        fp = int(((truth != index) & (pred == index)).sum())
        fn = int(((truth == index) & (pred != index)).sum())
        denominator = 2 * tp + fp + fn
        scores[name] = 2 * tp / denominator if denominator else 0.0
    return scores


def combined_score(accuracy: float, dice: float, ap50: float) -> float:
    """Checkpoint score: ``0.4 * accuracy + 0.4 * Dice + 0.2 * AP@0.5``."""
    w_acc, w_dice, w_ap = SCORE_WEIGHTS
    return w_acc * accuracy + w_dice * dice + w_ap * ap50


@torch.no_grad()
def evaluate_classification(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    logits_fn: Callable[[dict[str, Any]], torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Accuracy, macro-F1 and per-class F1 on a classification loader.

    Args:
        model: The network to evaluate.
        loader: Loader of ``image`` / ``label`` batches.
        device: Device of the model.
        use_amp: Run the forward pass under fp16 autocast.
        logits_fn: Maps a batch to class logits. Defaults to the classification
            output of :class:`WillieMini`.

    Returns:
        Accuracy, macro-F1 (over the classes that occur), per-class F1 and the
        number of images.
    """
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []
    for batch in loader:
        with _autocast(device, use_amp):
            if logits_fn is None:
                images = batch["image"].to(device)
                logits = model(images, with_segmentation=False)["cls_logits"]
            else:
                logits = logits_fn(batch)
        y_pred += logits.argmax(-1).cpu().tolist()
        y_true += batch["label"].long().tolist()
    per_class = per_class_f1(y_true, y_pred, WILLIE_WOUND_CLASSES)
    present = sorted(set(y_true) | set(y_pred))
    macro = float(np.mean([per_class[WILLIE_WOUND_CLASSES[i]] for i in present]))
    accuracy = float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))
    return {
        "accuracy": accuracy,
        "macro_f1": macro,
        "per_class_f1": per_class,
        "n": len(y_true),
    }


@torch.no_grad()
def evaluate_segmentation(
    model: WillieMini,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    image_size: int,
    threshold: float = MASK_THRESHOLD,
    min_component_pixels: int = MIN_COMPONENT_PIXELS,
) -> dict[str, float]:
    """Dice and AP@0.5 of mask-derived boxes on a segmentation loader."""
    model.eval()
    dice_scores: list[float] = []
    ap_scores: list[float] = []
    for batch in loader:
        images = batch["image"].to(device)
        with _autocast(device, use_amp):
            logits = model(images, target_seg_size=image_size)["seg_mask"]
        probs = torch.sigmoid(logits.float()).cpu()
        target = (batch["mask"] > 0.5).float()
        dice_scores += dice_per_image(probs, target, threshold)
        for prob, truth in zip(probs[:, 0].numpy(), target[:, 0].numpy()):
            predicted = masks_to_boxes(prob, threshold, min_component_pixels)
            reference = masks_to_boxes(truth, 0.5, min_component_pixels)
            ap_scores.append(average_precision_at_iou(predicted, reference, 0.5))
    return {
        "dice": float(np.mean(dice_scores)) if dice_scores else 0.0,
        "ap50": float(np.mean(ap_scores)) if ap_scores else 0.0,
        "n": len(dice_scores),
    }


class _Cycler:
    """Endless iterator over a loader (restarts it when it runs out)."""

    def __init__(self, loader: DataLoader) -> None:
        """Start iterating over ``loader``."""
        self.loader = loader
        self.iterator = iter(loader)

    def next(self) -> dict[str, Any]:
        """Return the next batch."""
        try:
            return next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            return next(self.iterator)


def build_optimizer(model: WillieMini, cfg: TrainConfig) -> torch.optim.AdamW:
    """AdamW with a smaller learning rate on the backbone (proposal)."""
    return torch.optim.AdamW(
        [
            {"params": model.backbone_parameters(), "lr": cfg.lr_backbone},
            {"params": model.head_parameters(), "lr": cfg.lr_head},
        ],
        weight_decay=cfg.weight_decay,
    )


def train_one_epoch(
    model: WillieMini,
    cls_loader: DataLoader,
    seg_cycler: _Cycler | None,
    optimizer: torch.optim.Optimizer,
    scaler: Any,
    class_weights: torch.Tensor,
    cfg: TrainConfig,
    device: torch.device,
    use_amp: bool,
) -> dict[str, float]:
    """One epoch: every classification batch is paired with a mask batch.

    A batch whose loss is not finite (possible in fp16) is skipped.
    """
    model.train()
    cls_total = seg_total = 0.0
    cls_steps = seg_steps = 0
    for batch in cls_loader:
        optimizer.zero_grad(set_to_none=True)
        images = batch["image"].to(device)
        labels = batch["label"].long().to(device)
        with _autocast(device, use_amp):
            logits = model(images, with_segmentation=False)["cls_logits"]
        cls_loss = F.cross_entropy(logits.float(), labels, weight=class_weights)
        if torch.isfinite(cls_loss):
            scaler.scale(cls_loss + cfg.aux_weight * model.router_aux_loss).backward()
            cls_total += float(cls_loss.detach())
            cls_steps += 1

        if seg_cycler is not None:
            seg_batch = seg_cycler.next()
            seg_images = seg_batch["image"].to(device)
            target = (seg_batch["mask"] > 0.5).float().to(device)
            with _autocast(device, use_amp):
                seg_logits = model(seg_images, target_seg_size=cfg.image_size)[
                    "seg_mask"
                ]
            seg_loss = segmentation_loss(seg_logits.float(), target)
            if torch.isfinite(seg_loss):
                scaler.scale(
                    seg_loss + cfg.aux_weight * model.router_aux_loss
                ).backward()
                seg_total += float(seg_loss.detach())
                seg_steps += 1

        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(optimizer)
        scaler.update()
    return {
        "cls_loss": cls_total / max(cls_steps, 1),
        "seg_loss": seg_total / max(seg_steps, 1),
    }


def _atomic_save(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` to ``path`` so an interrupted job never corrupts it."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def default_model_factory(cfg: WillieMiniConfig) -> WillieMini:
    """Build MINI with the pre-trained DINOv2-Small backbone."""
    return WillieMini(cfg, pretrained_backbone=True)


def train_arm(
    root: str | Path,
    include_medetec: bool,
    cfg: TrainConfig,
    model_factory: Callable[[WillieMiniConfig], WillieMini] | None = None,
) -> dict[str, Any]:
    """Train MINI for one Medetec setting and score it on the AZH test split.

    Training resumes from ``last.pt`` in the arm folder when it exists, so an
    interrupted Colab session can be restarted with the same command.

    Args:
        root: WILLIE root with ``data/`` and ``manifests/``.
        include_medetec: Keep Medetec images in training and validation.
        cfg: Training settings.
        model_factory: Builds the network from a :class:`WillieMiniConfig`;
            defaults to :func:`default_model_factory` (tests pass a stub).

    Returns:
        The results that are also written to ``results.json``: the best
        validation scores and the test accuracy, macro-F1 and per-class F1.

    Raises:
        ValueError: If the dataset has no training or no test images.
    """
    arm = "with_medetec" if include_medetec else "azh_only"
    arm_dir = Path(cfg.out_dir) / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    last_path, best_path = arm_dir / "last.pt", arm_dir / "best.pt"
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    started = time.time()

    dataset = WillieWoundDataset(
        root=str(root), cache_dir=cfg.cache_dir, include_medetec=include_medetec
    )
    cls_samples = dataset.set_task(
        WillieWoundClassification(image_size=cfg.image_size, imagenet_normalize=True),
        num_workers=1,
    )
    seg_samples = dataset.set_task(
        WillieWoundSegmentation(image_size=cfg.image_size, imagenet_normalize=True),
        num_workers=1,
    )
    try:
        cls_split = split_indices(cls_samples)
        seg_split = split_indices(seg_samples)
        train_ids = cls_split.get("train", [])
        val_ids = cls_split.get("val") or train_ids
        test_ids = cls_split.get("test", [])
        if not train_ids or not test_ids:
            raise ValueError("the dataset has no training or no test images")

        train_loader = make_loader(cls_samples, train_ids, cfg, shuffle=True)
        val_loader = make_loader(cls_samples, val_ids, cfg, shuffle=False)
        test_loader = make_loader(cls_samples, test_ids, cfg, shuffle=False)
        seg_train = make_loader(
            seg_samples, seg_split.get("train", []), cfg, shuffle=True
        )
        seg_val = make_loader(seg_samples, seg_split.get("val", []), cfg, shuffle=False)
        seg_cycler = _Cycler(seg_train) if seg_train is not None else None
        n_cls_classes = len(WILLIE_WOUND_CLASSES)
        class_weights = compute_class_weights(
            cls_samples,
            train_ids[: cfg.max_samples] if cfg.max_samples else train_ids,
            n_cls_classes,
        ).to(device)

        factory = model_factory or default_model_factory
        model = factory(WillieMiniConfig(img_size=cfg.image_size)).to(device)
        optimizer = build_optimizer(model, cfg)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(cfg.epochs, 1)
        )
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        state: dict[str, Any] = {
            "epoch": 0,
            "best_score": -1.0,
            "best_epoch": 0,
            "stale": 0,
            "history": [],
        }
        if last_path.exists():
            saved = torch.load(last_path, map_location="cpu", weights_only=True)
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])
            scaler.load_state_dict(saved["scaler"])
            state.update(saved["state"])
            print(f"[{arm}] resumed after epoch {state['epoch']}")

        while state["epoch"] < cfg.epochs and state["stale"] < cfg.patience:
            epoch_started = time.time()
            losses = train_one_epoch(
                model,
                train_loader,
                seg_cycler,
                optimizer,
                scaler,
                class_weights,
                cfg,
                device,
                use_amp,
            )
            scheduler.step()
            val_cls = evaluate_classification(model, val_loader, device, use_amp)
            if seg_val is not None:
                val_seg = evaluate_segmentation(
                    model, seg_val, device, use_amp, cfg.image_size
                )
            else:
                val_seg = {"dice": 0.0, "ap50": 0.0, "n": 0}
            score = combined_score(
                val_cls["accuracy"], val_seg["dice"], val_seg["ap50"]
            )
            state["epoch"] += 1
            record = {
                "epoch": state["epoch"],
                **losses,
                "val_accuracy": val_cls["accuracy"],
                "val_dice": val_seg["dice"],
                "val_ap50": val_seg["ap50"],
                "score": score,
            }
            state["history"].append(record)
            if score > state["best_score"]:
                state.update(best_score=score, best_epoch=state["epoch"], stale=0)
                _atomic_save({"model": model.state_dict(), "state": state}, best_path)
            else:
                state["stale"] += 1
            _atomic_save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "state": state,
                },
                last_path,
            )
            print(
                f"[{arm}] epoch {state['epoch']}/{cfg.epochs} "
                f"cls={losses['cls_loss']:.3f} seg={losses['seg_loss']:.3f} "
                f"val_acc={val_cls['accuracy']:.3f} dice={val_seg['dice']:.3f} "
                f"ap50={val_seg['ap50']:.3f} score={score:.3f} "
                f"best={state['best_score']:.3f}@{state['best_epoch']} "
                f"({time.time() - epoch_started:.0f}s)",
                flush=True,
            )

        best = torch.load(best_path, map_location="cpu", weights_only=True)
        model.load_state_dict(best["model"])
        test = evaluate_classification(model, test_loader, device, use_amp)
        best_record = state["history"][state["best_epoch"] - 1]
        results = {
            "arm": arm,
            "include_medetec": include_medetec,
            "epochs_run": state["epoch"],
            "best_epoch": state["best_epoch"],
            "best_score": state["best_score"],
            "best_val": best_record,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
            "test": test,
            "seconds": time.time() - started,
            "config": asdict(cfg),
        }
        (arm_dir / "results.json").write_text(json.dumps(results, indent=2))
        return results
    finally:
        cls_samples.close()
        seg_samples.close()


def _baseline_logits(model: nn.Module, batch: dict[str, Any]) -> torch.Tensor:
    """Class logits of a :class:`~pyhealth.models.TorchvisionModel` batch."""
    return model(**batch)["logit"]


def train_baseline_arm(
    root: str | Path,
    include_medetec: bool,
    cfg: TrainConfig,
    model_name: str = "resnet18",
    pretrained: bool = True,
) -> dict[str, Any]:
    """Medetec on/off with an existing PyHealth model, for comparison.

    Trains :class:`pyhealth.models.TorchvisionModel` (ImageNet weights) on the
    classification samples with the same data, splits, input size, batch size,
    epochs, early stopping and test images as :func:`train_arm`, and scores it
    on the AZH test split. It uses the model's own cross-entropy loss, one
    AdamW learning rate (``cfg.lr_head``) and no segmentation.

    Args:
        root: WILLIE root with ``data/`` and ``manifests/``.
        include_medetec: Keep Medetec images in training and validation.
        cfg: Training settings.
        model_name: Any name ``TorchvisionModel`` supports.
        pretrained: Start from the ImageNet weights (downloads them).

    Returns:
        The results that are also written to ``results.json``.

    Raises:
        ValueError: If the dataset has no training or no test images.

    Examples:
        >>> cfg = TrainConfig(epochs=1, device="cpu")  # doctest: +SKIP
        >>> train_baseline_arm("/data/willie", True, cfg)  # doctest: +SKIP
    """
    from pyhealth.models import TorchvisionModel

    arm = f"{model_name}_{'with_medetec' if include_medetec else 'azh_only'}"
    arm_dir = Path(cfg.out_dir) / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    use_amp = cfg.amp and device.type == "cuda"
    started = time.time()

    dataset = WillieWoundDataset(
        root=str(root), cache_dir=cfg.cache_dir, include_medetec=include_medetec
    )
    samples = dataset.set_task(
        WillieWoundClassification(image_size=cfg.image_size, imagenet_normalize=True),
        num_workers=1,
    )
    try:
        split = split_indices(samples)
        train_ids = split.get("train", [])
        val_ids = split.get("val") or train_ids
        test_ids = split.get("test", [])
        if not train_ids or not test_ids:
            raise ValueError("the dataset has no training or no test images")
        train_loader = make_loader(samples, train_ids, cfg, shuffle=True)
        val_loader = make_loader(samples, val_ids, cfg, shuffle=False)
        test_loader = make_loader(samples, test_ids, cfg, shuffle=False)

        weights = "DEFAULT" if pretrained else None
        model = TorchvisionModel(samples, model_name, {"weights": weights}).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.lr_head, weight_decay=cfg.weight_decay
        )
        scaler = torch.amp.GradScaler(device.type, enabled=use_amp)

        def logits_fn(batch: dict[str, Any]) -> torch.Tensor:
            """Logits of one batch."""
            return _baseline_logits(model, batch)

        best_accuracy, best_epoch, stale, epochs_run = -1.0, 0, 0, 0
        best_state: dict[str, Any] = {}
        while epochs_run < cfg.epochs and stale < cfg.patience:
            model.train()
            for batch in train_loader:
                if len(batch["label"]) < 2:
                    continue  # batch norm needs at least two images
                optimizer.zero_grad(set_to_none=True)
                with _autocast(device, use_amp):
                    loss = model(**batch)["loss"]
                if not torch.isfinite(loss):
                    continue
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            epochs_run += 1
            val = evaluate_classification(model, val_loader, device, use_amp, logits_fn)
            if val["accuracy"] > best_accuracy:
                best_accuracy, best_epoch, stale = val["accuracy"], epochs_run, 0
                best_state = {
                    k: v.detach().clone() for k, v in model.state_dict().items()
                }
            else:
                stale += 1
            print(
                f"[{arm}] epoch {epochs_run}/{cfg.epochs} "
                f"val_acc={val['accuracy']:.3f} best={best_accuracy:.3f}@{best_epoch}",
                flush=True,
            )

        model.load_state_dict(best_state)
        test = evaluate_classification(model, test_loader, device, use_amp, logits_fn)
        results = {
            "arm": arm,
            "model": model_name,
            "include_medetec": include_medetec,
            "epochs_run": epochs_run,
            "best_epoch": best_epoch,
            "best_val_accuracy": best_accuracy,
            "n_train": len(train_ids),
            "n_val": len(val_ids),
            "n_test": len(test_ids),
            "test": test,
            "seconds": time.time() - started,
            "config": asdict(cfg),
        }
        (arm_dir / "results.json").write_text(json.dumps(results, indent=2))
        return results
    finally:
        samples.close()


def format_arm_comparison(results: Sequence[dict[str, Any]]) -> str:
    """Table of test accuracy and pressure / venous F1 for each arm."""
    lines = [
        "arm                    n_train  accuracy  macro_f1  pressure_f1  venous_f1",
    ]
    for row in results:
        test = row["test"]
        lines.append(
            f"{row['arm']:<22} {row['n_train']:>7}  {test['accuracy']:>8.4f}  "
            f"{test['macro_f1']:>8.4f}  {test['per_class_f1']['pressure']:>11.4f}  "
            f"{test['per_class_f1']['venous']:>9.4f}"
        )
    return "\n".join(lines)


SWEEP_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)
"""Mask thresholds of experiment 2 (the paper uses 0.5)."""
SWEEP_MIN_PIXELS = (0, 5, 10, 20, 40, 80)
"""Minimum component sizes of experiment 2, in pixels of the sweep mask."""


def sweep_mask_to_box(
    root: str | Path,
    cache_dir: str | None = None,
    image_size: int = IMAGE_SIZE,
    thresholds: Sequence[float] = SWEEP_THRESHOLDS,
    min_pixels: Sequence[int] = SWEEP_MIN_PIXELS,
    max_masks: int | None = None,
) -> list[dict[str, Any]]:
    """Experiment 2: sensitivity of the mask-to-box rule on FUSeg masks.

    The ground-truth masks are binary, so thresholding them directly would
    make every threshold identical. Each mask is therefore shrunk to
    ``image_size`` with bilinear interpolation, which gives soft edges like
    the output of a network, and boxes are drawn from that soft mask. The
    reference boxes come from the full-resolution mask with the paper's
    rule (threshold 0.5, 20 pixels). Predicted boxes are scaled back to the
    full-resolution frame before the IoU test.

    Args:
        root: WILLIE root with ``data/`` and ``manifests/``.
        cache_dir: PyHealth cache directory.
        image_size: Side of the soft mask.
        thresholds: Mask thresholds to try.
        min_pixels: Minimum component sizes (pixels of the soft mask).
        max_masks: Use only the first ``max_masks`` validation masks.

    Returns:
        One row per ``(threshold, min_pixels)`` with the mean AP@0.5 over
        the FUSeg validation masks.
    """
    import pandas as pd

    from pyhealth.datasets.willie_wound import load_mask_array

    dataset = WillieWoundDataset(root=str(root), cache_dir=cache_dir)
    meta = pd.read_csv(dataset.metadata_path)
    rows = meta[(meta["mask_path"].fillna("") != "") & (meta["split"] == "val")]
    paths = rows["mask_path"].tolist()
    if max_masks is not None:
        paths = paths[:max_masks]
    if not paths:
        raise ValueError("no FUSeg validation masks found")

    soft_masks: list[np.ndarray] = []
    references: list[list[tuple[float, float, float, float]]] = []
    scales: list[tuple[float, float]] = []
    for path in paths:
        full = load_mask_array(path)
        references.append(masks_to_boxes(full, 0.5, MIN_COMPONENT_PIXELS))
        soft = F.interpolate(
            torch.from_numpy(full)[None, None],
            size=(image_size, image_size),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        )[0, 0].numpy()
        # antialiased resizing can overshoot 1.0, which masks_to_boxes would read
        # as a 0-255 mask
        soft_masks.append(np.clip(soft, 0.0, 1.0))
        scales.append((full.shape[1] / image_size, full.shape[0] / image_size))

    results: list[dict[str, Any]] = []
    for threshold in thresholds:
        for minimum in min_pixels:
            scores: list[float] = []
            for soft, reference, (sx, sy) in zip(soft_masks, references, scales):
                boxes = masks_to_boxes(soft, threshold, minimum)
                boxes = [
                    (x1 * sx, y1 * sy, x2 * sx, y2 * sy) for x1, y1, x2, y2 in boxes
                ]
                scores.append(average_precision_at_iou(boxes, reference, 0.5))
            results.append(
                {
                    "threshold": float(threshold),
                    "min_pixels": int(minimum),
                    "n_masks": len(scores),
                    "ap50": float(np.mean(scores)),
                }
            )
    return results


def format_sweep(results: Sequence[dict[str, Any]]) -> str:
    """Grid of AP@0.5 with thresholds as rows and minimum sizes as columns."""
    sizes = sorted({row["min_pixels"] for row in results})
    lookup = {(row["threshold"], row["min_pixels"]): row["ap50"] for row in results}
    lines = ["threshold \\ min_px " + "".join(f"{size:>8d}" for size in sizes)]
    for threshold in sorted({row["threshold"] for row in results}):
        cells = "".join(f"{lookup[(threshold, size)]:>8.4f}" for size in sizes)
        lines.append(f"{threshold:>13.2f} {cells}")
    return "\n".join(lines)


def evaluate_released(
    root: str | Path,
    checkpoint: str | Path,
    cache_dir: str | None = None,
    batch_size: int = 8,
    device: str = "auto",
    amp: bool = True,
    max_samples: int | None = None,
) -> dict[str, Any]:
    """Score a released MINI fold once on the AZH test images (518x518).

    Args:
        root: WILLIE root with ``data/`` and ``manifests/``.
        checkpoint: ``willie_mini_fold*_best.pt``.
        cache_dir: PyHealth cache directory.
        batch_size: Evaluation batch size.
        device: ``"auto"``, ``"cpu"`` or ``"cuda"``.
        amp: Use fp16 autocast on a GPU.
        max_samples: Cap on the test images (smoke tests only).

    Returns:
        Accuracy, macro-F1 and per-class F1 on the test split.
    """
    torch_device = resolve_device(device)
    use_amp = amp and torch_device.type == "cuda"
    model = WillieMini(WillieMiniConfig.released(), pretrained_backbone=False)
    load_released_checkpoint(model, checkpoint)
    model.to(torch_device)

    dataset = WillieWoundDataset(root=str(root), cache_dir=cache_dir)
    samples = dataset.set_task(
        WillieWoundClassification(
            image_size=RELEASED_IMG_SIZE, imagenet_normalize=True
        ),
        num_workers=1,
    )
    try:
        cfg = TrainConfig(
            image_size=RELEASED_IMG_SIZE,
            batch_size=batch_size,
            max_samples=max_samples,
        )
        test_ids = split_indices(samples).get("test", [])
        loader = make_loader(samples, test_ids, cfg, shuffle=False)
        if loader is None:
            raise ValueError("the dataset has no test images")
        return evaluate_classification(model, loader, torch_device, use_amp)
    finally:
        samples.close()


def describe(checkpoint: str | None) -> None:
    """Print the parameter counts and optionally load a released fold."""
    cfg = WillieMiniConfig.released() if checkpoint else WillieMiniConfig()
    model = WillieMini(cfg, pretrained_backbone=checkpoint is None)
    counts = model.parameter_counts()
    print(
        f"WILLIE-MINI img_size={cfg.img_size}: total={counts['total'] / 1e6:.1f}M "
        f"backbone={counts['backbone'] / 1e6:.1f}M "
        f"heads={counts['heads'] / 1e6:.1f}M"
    )
    if checkpoint:
        loaded = load_released_checkpoint(model, checkpoint)
        print(f"strict load OK (epoch {loaded.get('epoch')})")


def main() -> None:
    """Describe the model, or train the Medetec arms of experiment 1."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=None, help="WILLIE root (data/, manifests/).")
    parser.add_argument("--synthetic", action="store_true", help="Tiny fake data.")
    parser.add_argument(
        "--arm", choices=[*ARMS, "both"], default="both", help="Which arm to train."
    )
    parser.add_argument("--checkpoint", default=None, help="Released fold to load.")
    parser.add_argument(
        "--baseline",
        default=None,
        help="Train this torchvision model (e.g. resnet18) through "
        "pyhealth.models.TorchvisionModel instead of MINI.",
    )
    parser.add_argument(
        "--eval-released",
        action="store_true",
        help="Score --checkpoint once on the AZH test images at 518x518.",
    )
    parser.add_argument(
        "--box-sweep",
        action="store_true",
        help="Experiment 2: threshold / minimum-size sweep on FUSeg val masks.",
    )
    parser.add_argument("--out-dir", default="willie_mini_runs")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--patience", type=int, default=PATIENCE)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()

    if args.root is None and not args.synthetic:
        describe(args.checkpoint)
        return

    temp_dir: Path | None = None
    model_factory = None
    try:
        root = args.root
        cache_dir = args.cache_dir
        if args.synthetic:
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from tests.core.willie_wound_test_utils import build_willie_wound_root

            temp_dir = Path(tempfile.mkdtemp())
            root = str(build_willie_wound_root(temp_dir / "willie", True))
            cache_dir = str(temp_dir / "cache")
            model_factory = _synthetic_model_factory
        cfg = TrainConfig(
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            num_workers=args.num_workers,
            device=args.device,
            amp=not args.no_amp,
            max_samples=args.max_samples,
            out_dir=args.out_dir if not temp_dir else str(temp_dir / "runs"),
            cache_dir=cache_dir,
        )
        if args.eval_released or args.box_sweep:
            report: dict[str, Any] = {}
            out_dir = Path(args.out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.eval_released:
                if not args.checkpoint:
                    parser.error("--eval-released needs --checkpoint")
                released = evaluate_released(
                    root,
                    args.checkpoint,
                    cache_dir,
                    args.batch_size,
                    args.device,
                    not args.no_amp,
                    args.max_samples,
                )
                report["released_fold"] = released
                print(
                    f"released fold, {released['n']} test images at "
                    f"{RELEASED_IMG_SIZE}: accuracy={released['accuracy']:.4f} "
                    f"macro_f1={released['macro_f1']:.4f}"
                )
                print(json.dumps(released["per_class_f1"], indent=2))
            if args.box_sweep:
                sweep = sweep_mask_to_box(
                    root, cache_dir, args.image_size, max_masks=args.max_samples
                )
                report["box_sweep"] = sweep
                print("AP@0.5 of mask-derived boxes on FUSeg validation masks")
                print(format_sweep(sweep))
            (out_dir / "extra_results.json").write_text(json.dumps(report, indent=2))
            return
        arms = list(ARMS) if args.arm == "both" else [args.arm]
        if args.baseline:
            results = [
                train_baseline_arm(
                    root, ARMS[a], cfg, args.baseline, pretrained=not args.synthetic
                )
                for a in arms
            ]
        else:
            results = [train_arm(root, ARMS[a], cfg, model_factory) for a in arms]
        print("\nTest split: AZH (234 images in the real benchmark)")
        print(format_arm_comparison(results))
    finally:
        if temp_dir is not None:
            shutil.rmtree(temp_dir, ignore_errors=True)


class _SyntheticBlock(nn.Module):
    """Residual linear block of the synthetic-run backbone."""

    def __init__(self, dim: int) -> None:
        """Create the linear layer of the block."""
        super().__init__()
        self.linear = nn.Linear(dim, dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return the tokens plus a linear update."""
        return tokens + self.linear(tokens)


class _SyntheticBackbone(nn.Module):
    """Tiny ViT-like stand-in for DINOv2 used by ``--synthetic``."""

    def __init__(self, dim: int, patch_size: int, depth: int = 12) -> None:
        """Create the patch embedding and ``depth`` blocks."""
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch_size, stride=patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.blocks = nn.ModuleList([_SyntheticBlock(dim) for _ in range(depth)])

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return ``(B, 1 + N, dim)`` tokens."""
        tokens = self.patch_embed(images).flatten(2).transpose(1, 2)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)
        tokens = torch.cat([cls, tokens], dim=1)
        for block in self.blocks:
            tokens = block(tokens)
        return tokens


def _synthetic_model_factory(cfg: WillieMiniConfig) -> WillieMini:
    """Small MINI around a random backbone, for ``--synthetic`` runs."""
    small = WillieMiniConfig(
        backbone_dim=16,
        img_size=cfg.img_size,
        fpn_dim=32,
        wa_csa_heads=4,
        cls_embed_dim=8,
        pscse_reduction=4,
    )
    backbone = _SyntheticBackbone(small.backbone_dim, small.patch_size)
    return WillieMini(small, pretrained_backbone=False, backbone=backbone)


if __name__ == "__main__":
    main()
