"""WILLIE-MINI: unified wound classification, segmentation and localization.

Reproduction of the MINI variant of WILLIE (MLHC 2026) for PyHealth: a frozen
DINOv2 ViT-S/14 backbone, a feature pyramid with wound-aware cross-scale
attention (WA-CSA), a mixture-of-experts classifier, a FiLM-conditioned
segmentation decoder, and localization boxes derived from the predicted mask.

Original code: https://github.com/Qian-Group-HRI/Willie (notebook
``06_WILLIE_MINI.ipynb``). Weights: https://huggingface.co/QianGroup/willie-weights

The attribute names (``encoder``, ``fpn``, ``wa_csa``, ``cls_decoder``,
``seg_decoder``, ``det_decoder``) deliberately match the original
implementation, so the published checkpoints load with
:meth:`WILLIEMini.load_original_checkpoint` and the outputs can be compared
tensor by tensor.

Authors: Fanghui Xiang (fxiang4), Seyeon Kim (seyeon3), Yinan Rao (yinanr2)
Paper: WILLIE: A Unified Framework and Benchmark for Wound Classification,
    Segmentation, and Localization. https://arxiv.org/abs/2610.05341
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .base_model import BaseModel

# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────


@dataclass
class WILLIEConfig:
    """Hyper-parameters of WILLIE-MINI (defaults match the released weights).

    The defaults are the values stored in the published MINI checkpoint
    (``img_size=518``, 2 experts, top-k 2), not the values quoted in the README.

    Examples:
        >>> from pyhealth.models import WILLIEConfig
        >>> cfg = WILLIEConfig(img_size=224)
        >>> cfg.grid_size
        16
    """

    name: str = "MINI"
    backbone_name: str = "dinov2_vits14"
    backbone_dim: int = 384
    backbone_layers: list[int] = field(default_factory=lambda: [2, 5, 8, 11])
    img_size: int = 518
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

    @property
    def grid_size(self) -> int:
        """Side length of the DINOv2 patch grid."""
        return self.img_size // self.patch_size


# ──────────────────────────────────────────────────────────────────────────────
# Building blocks (names and structure follow the original implementation)
# ──────────────────────────────────────────────────────────────────────────────


class _DINOv2MultiScale(nn.Module):
    """DINOv2 backbone with forward hooks that expose four intermediate maps.

    Args:
        cfg: Model configuration.
        pretrained: Download the DINOv2 pre-trained weights through
            ``torch.hub``. Set to ``False`` when the weights come from a
            WILLIE checkpoint (which contains the backbone) or in tests.
        backbone: Optional ready-made backbone (anything exposing ``blocks``
            and returning tokens), used instead of ``torch.hub``.
    """

    def __init__(
        self,
        cfg: WILLIEConfig,
        pretrained: bool = True,
        backbone: nn.Module | None = None,
    ):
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
        self.set_frozen(True)

    def _make_hook(self, idx: int):
        def hook(module, inputs, output):
            tokens = output[:, 1:, :]
            grid = self.cfg.grid_size
            self.features[idx] = rearrange(
                tokens, "b (h w) d -> b d h w", h=grid, w=grid
            )

        return hook

    def set_frozen(self, frozen: bool) -> None:
        """Freezes (or unfreezes) every backbone parameter."""
        for param in self.backbone.parameters():
            param.requires_grad = not frozen

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        self.features.clear()
        if x.shape[-1] != self.cfg.img_size:
            x = F.interpolate(
                x, size=self.cfg.img_size, mode="bilinear", align_corners=False
            )
        self.backbone(x)
        return [self.features[idx] for idx in self.cfg.backbone_layers]


class _FeaturePyramidNeck(nn.Module):
    """Top-down feature pyramid over the four backbone maps."""

    def __init__(self, cfg: WILLIEConfig):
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
        lats = [self.laterals[i](features[i]) for i in range(len(features))]
        pyr: list[torch.Tensor | None] = [None] * len(features)
        pyr[-1] = lats[-1]
        for i in range(len(features) - 2, -1, -1):
            up = F.interpolate(
                pyr[i + 1],
                size=lats[i].shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            pyr[i] = lats[i] + up
        return [self.smooth[i](pyr[i]) for i in range(len(features))]


class _WoundAwareCrossScaleAttention(nn.Module):
    """Bidirectional cross-attention between two pyramid levels (WA-CSA)."""

    def __init__(self, cfg: WILLIEConfig, level_idx: int = 0):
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

    def _attn(self, q, k, v):
        q = rearrange(q, "b n (h d) -> b h n d", h=self.heads)
        k = rearrange(k, "b n (h d) -> b h n d", h=self.heads)
        v = rearrange(v, "b n (h d) -> b h n d", h=self.heads)
        if self.use_sdpa and hasattr(F, "scaled_dot_product_attention"):
            out = F.scaled_dot_product_attention(
                q, k, v, dropout_p=self.dropout_p if self.training else 0.0
            )
        else:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            out = self.drop(attn.softmax(-1)) @ v
        return rearrange(out, "b h n d -> b n (h d)")

    def forward(self, fine: torch.Tensor, coarse: torch.Tensor):
        _, _, height, _ = fine.shape
        f_seq = self.norm_f(rearrange(fine, "b c h w -> b (h w) c"))
        c_seq = self.norm_c(rearrange(coarse, "b c h w -> b (h w) c"))

        f_up = rearrange(
            self.out_f(self._attn(self.q_f(f_seq), self.k_c(c_seq), self.v_c(c_seq))),
            "b (h w) c -> b c h w",
            h=height,
        )
        c_up = rearrange(
            self.out_c(self._attn(self.q_c(c_seq), self.k_f(f_seq), self.v_f(f_seq))),
            "b (h w) c -> b c h w",
            h=height,
        )
        return (
            fine + torch.tanh(self.alpha_f) * f_up * self.gate_f(fine),
            coarse + torch.tanh(self.alpha_c) * c_up * self.gate_c(coarse),
        )


class _WA_CSA_Stack(nn.Module):
    """Stack of WA-CSA layers applied to neighbouring pyramid levels."""

    def __init__(self, cfg: WILLIEConfig):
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

    def forward(self, pyr: list[torch.Tensor]) -> list[torch.Tensor]:
        for layer in self.layers:
            level = list(pyr)
            for i, attn in enumerate(layer):
                level[i], level[i + 1] = attn(level[i], level[i + 1])
            pyr = level
        return pyr


class _Expert(nn.Module):
    """One MLP expert of the classification mixture."""

    def __init__(self, d_in: int, d_hid: int, d_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, d_hid),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_hid, d_out),
        )

    def forward(self, x):
        return self.net(x)


class _TopKRouter(nn.Module):
    """Top-k softmax router with a load-balancing auxiliary loss."""

    def __init__(self, d_in: int, n_exp: int, top_k: int = 2):
        super().__init__()
        self.n_exp, self.top_k = n_exp, top_k
        self.gate = nn.Linear(d_in, n_exp, bias=False)
        self.aux_loss = 0.0

    def forward(self, x):
        probs = F.softmax(self.gate(x), -1)
        weights, idx = torch.topk(probs, self.top_k, -1)
        weights = weights / weights.sum(-1, keepdim=True)
        self.aux_loss = F.mse_loss(
            probs.mean(0), torch.ones(self.n_exp, device=x.device) / self.n_exp
        )
        return weights, idx


class _ClassificationDecoder(nn.Module):
    """Multi-scale pooling, mixture of experts, logits and the wound embedding."""

    def __init__(self, cfg: WILLIEConfig):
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

    def forward(self, pyr: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        batch = pyr[0].shape[0]
        pooled = torch.stack(
            [self.pools[i](pyr[i]) for i in range(self.cfg.fpn_levels)], 1
        )
        scale_w = self.scale_attn(
            torch.ones(batch, self.cfg.fpn_levels, device=pooled.device)
        )
        fused = self.pre((pooled * scale_w.unsqueeze(-1)).sum(1))
        weights, idx = self.router(fused)
        logits = torch.zeros(batch, self.cfg.num_classes, device=fused.device)
        for k in range(self.cfg.top_k_experts):
            for e in range(self.cfg.num_experts):
                mask = idx[:, k] == e
                if mask.any():
                    logits[mask] += weights[mask, k : k + 1] * self.experts[e](
                        fused[mask]
                    )
        return logits, self.embed_head(fused)


class _ChannelSE(nn.Module):
    """Squeeze-and-excitation over channels."""

    def __init__(self, ch: int, r: int = 16):
        super().__init__()
        mid = max(ch // r, 4)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
            nn.Linear(ch, mid, bias=False),
            nn.ReLU(True),
            nn.Linear(mid, ch, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.fc(x).view(x.shape[0], -1, 1, 1)


class _SpatialSE(nn.Module):
    """Squeeze-and-excitation over space."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv = nn.Conv2d(ch, 1, 1, bias=False)

    def forward(self, x):
        return x * torch.sigmoid(self.conv(x))


class _ParallelScSE(nn.Module):
    """P-scSE of FUSegNet: additive + maxout of channel and spatial SE."""

    def __init__(self, ch: int, r: int = 16, shortened: bool = False):
        super().__init__()
        self.shortened = shortened
        self.cse_a, self.sse_a = _ChannelSE(ch, r), _SpatialSE(ch)
        if not shortened:
            self.cse_m, self.sse_m = _ChannelSE(ch, r), _SpatialSE(ch)

    def forward(self, x):
        add = self.cse_a(x) + self.sse_a(x)
        if self.shortened:
            return add
        return add + torch.max(self.cse_m(x), self.sse_m(x))


class _FiLMConditioner(nn.Module):
    """Feature-wise modulation of segmentation features by the wound embedding."""

    def __init__(self, embed_dim: int, feat_dim: int):
        super().__init__()
        self.gamma = nn.Sequential(nn.Linear(embed_dim, feat_dim), nn.Sigmoid())
        self.beta = nn.Linear(embed_dim, feat_dim)

    def forward(self, feat, embed):
        gamma = self.gamma(embed).unsqueeze(-1).unsqueeze(-1) + 1.0
        beta = self.beta(embed).unsqueeze(-1).unsqueeze(-1)
        return gamma * feat + beta


class _PscSEDecoderStage(nn.Module):
    """Conv, P-scSE, Conv. The top stage uses the shortened P-scSE."""

    def __init__(self, in_ch: int, out_ch: int, r: int = 16, shortened: bool = False):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )
        self.pscse = _ParallelScSE(out_ch, r, shortened)
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(True),
        )

    def forward(self, x):
        return self.conv2(self.pscse(self.conv1(x)))


class _SegmentationDecoder(nn.Module):
    """Progressive P4 to P1 decoder with FiLM conditioning and P-scSE stages."""

    def __init__(self, cfg: WILLIEConfig):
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

    def forward(self, pyr, wound_embed, target_size: int | None = None):
        if target_size is None:
            target_size = self.cfg.img_size
        cond = [self.films[i](pyr[i], wound_embed) for i in range(self.cfg.fpn_levels)]
        x = cond[-1]
        for s in range(self.cfg.fpn_levels - 1):
            skip = cond[self.cfg.fpn_levels - 2 - s]
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
            x = self.stages[s](torch.cat([x, skip], 1))
        x = F.interpolate(x, size=target_size, mode="bilinear", align_corners=False)
        return self.head(x)


class _DetectionDecoder(nn.Module):
    """Anchor-free detection head (kept so the released weights load strictly)."""

    def __init__(self, cfg: WILLIEConfig):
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

    def forward(self, pyr):
        weights = F.softmax(self.level_w, 0)
        target = pyr[0].shape[-2:]
        fused = sum(
            weights[i]
            * (
                F.interpolate(p, target, mode="bilinear", align_corners=False)
                if p.shape[-2:] != target
                else p
            )
            for i, p in enumerate(pyr)
        )
        feat = self.shared(fused)
        return {
            "objectness": self.obj(feat),
            "bbox": self.bbox(feat),
            "det_cls": self.cls(feat),
        }


# ──────────────────────────────────────────────────────────────────────────────
# Metrics used by the original evaluation (kept here so numbers are comparable)
# ──────────────────────────────────────────────────────────────────────────────


def mask_to_boxes(mask: np.ndarray, min_area: int = 50) -> list[list[float]]:
    """Converts a mask into one box per connected component.

    Components are 8-connected; each box is ``[x1, y1, x2, y2]`` normalised
    by the image width and height. This is how WILLIE derives localization
    from segmentation (the original code drops components under 50 pixels).

    Args:
        mask: ``(H, W)`` array; values above 0.5 are foreground.
        min_area: Components smaller than this many pixels are dropped.

    Returns:
        A list of boxes, one per kept component.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.models.willie_mini import mask_to_boxes
        >>> mask = np.zeros((10, 10))
        >>> mask[2:6, 4:8] = 1
        >>> mask_to_boxes(mask, min_area=4)
        [[0.4, 0.2, 0.8, 0.6]]
    """
    from scipy import ndimage

    binary = mask > 0.5
    if not binary.any():
        return []
    height, width = binary.shape
    labeled, _count = ndimage.label(binary, structure=np.ones((3, 3), dtype=int))
    boxes = []
    for i, sl in enumerate(ndimage.find_objects(labeled), start=1):
        if sl is None:
            continue
        area = int((labeled[sl] == i).sum())
        if area < min_area:
            continue
        y0, y1, x0, x1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        boxes.append([x0 / width, y0 / height, x1 / width, y1 / height])
    return boxes


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / (union + 1e-8)


def ap50_single(
    pred_boxes: list[list[float]],
    gt_boxes: list[list[float]],
    iou_thresh: float = 0.5,
) -> float:
    """Per-image AP@0.5 as the original notebook computes it.

    This is ``precision * recall`` at a single IoU threshold with every
    predicted box treated as equally confident; it is an approximation of
    the COCO AP, not the COCO AP itself.

    Args:
        pred_boxes: Predicted boxes ``[x1, y1, x2, y2]``.
        gt_boxes: Ground-truth boxes.
        iou_thresh: IoU needed for a match.

    Returns:
        ``precision * recall`` of greedy matching; 1.0 when both lists are
        empty and 0.0 when exactly one is.

    Examples:
        >>> from pyhealth.models.willie_mini import ap50_single
        >>> box = [0.1, 0.1, 0.5, 0.5]
        >>> round(ap50_single([box], [box]), 4)
        1.0
        >>> ap50_single([[0.6, 0.6, 0.9, 0.9]], [box])
        0.0
    """
    if not gt_boxes and not pred_boxes:
        return 1.0
    if not gt_boxes or not pred_boxes:
        return 0.0
    matched, tp, fp = set(), 0, 0
    for pb in pred_boxes:
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched:
                continue
            iou = _iou(pb, gb)
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    return precision * recall if (precision + recall) > 0 else 0.0


@torch.no_grad()
def dice_score(
    seg_logit: torch.Tensor, mask: torch.Tensor, threshold: float = 0.5
) -> list[float]:
    """Per-image Dice between ``sigmoid(seg_logit) > threshold`` and the mask.

    Args:
        seg_logit: ``(B, 1, H, W)`` segmentation logits.
        mask: ``(B, 1, H, W)`` ground truth; values above 0.5 are foreground.
        threshold: Probability threshold for the prediction.

    Returns:
        One Dice value per image (1.0 when both masks are empty).

    Note:
        This is separate from :func:`pyhealth.metrics.segmentation.dice_score`
        because WILLIE scores an image with an empty prediction and an empty
        mask as 1.0, as the original evaluation code does, and works on a
        batch of logits at once.

    Examples:
        >>> import torch
        >>> from pyhealth.models.willie_mini import dice_score
        >>> logit = torch.full((1, 1, 4, 4), 10.0)
        >>> dice_score(logit, torch.ones(1, 1, 4, 4))
        [1.0]
    """
    pred = (torch.sigmoid(seg_logit) > threshold).float().flatten(1)
    gt = (mask.to(pred.device) > 0.5).float().flatten(1)
    scores = []
    for p, g in zip(pred, gt):
        union = p.sum() + g.sum()
        if union == 0:
            scores.append(1.0)
        else:
            scores.append(float(2 * (p * g).sum() / (union + 1e-8)))
    return scores


@torch.no_grad()
def localization_ap50(
    seg_logit: torch.Tensor,
    mask: torch.Tensor,
    threshold: float = 0.5,
    min_area: int = 50,
) -> list[float]:
    """Per-image AP@0.5 of boxes derived from the predicted and true masks.

    Args:
        seg_logit: ``(B, 1, H, W)`` segmentation logits.
        mask: ``(B, 1, H, W)`` ground-truth masks.
        threshold: Probability threshold for the predicted mask.
        min_area: Minimum component size, in pixels, for both masks.

    Returns:
        One :func:`ap50_single` value per image.

    Examples:
        >>> import torch
        >>> from pyhealth.models.willie_mini import localization_ap50
        >>> mask = torch.zeros(1, 1, 32, 32)
        >>> mask[..., 8:24, 8:24] = 1
        >>> [round(v, 4) for v in localization_ap50(mask * 20 - 10, mask)]
        [1.0]
    """
    pred = (torch.sigmoid(seg_logit) > threshold).float().cpu().numpy()[:, 0]
    gt = mask.float().cpu().numpy()[:, 0]
    return [
        ap50_single(mask_to_boxes(p, min_area), mask_to_boxes(g, min_area))
        for p, g in zip(pred, gt)
    ]


# ──────────────────────────────────────────────────────────────────────────────
# PyHealth model
# ──────────────────────────────────────────────────────────────────────────────


def _numpy_safe_globals() -> list:
    """numpy types allowed in ``torch.load(weights_only=True)``.

    The released WILLIE checkpoints store their validation metrics as numpy
    scalars. Built on demand so that importing PyHealth never depends on numpy
    internals: ``multiarray`` moved from ``np.core`` to ``np._core`` in numpy 2,
    and ``np.dtypes`` only exists from numpy 1.25.
    """
    core = getattr(np, "_core", None) or getattr(np, "core", None)
    scalar = getattr(getattr(core, "multiarray", None), "scalar", None)
    dtypes = getattr(np, "dtypes", None)
    found = [scalar, np.dtype] + [
        getattr(dtypes, name)
        for name in dir(dtypes or object())
        if name.endswith("DType")
    ]
    return [g for g in found if g is not None]


def _dice_loss(pred: torch.Tensor, target: torch.Tensor, smooth: float = 1.0):
    p = torch.sigmoid(pred).flatten(1)
    t = target.flatten(1)
    inter = (p * t).sum(1)
    return 1.0 - ((2 * inter + smooth) / (p.sum(1) + t.sum(1) + smooth)).mean()


class WILLIEMini(BaseModel):
    """WILLIE-MINI: DINOv2 + FPN + WA-CSA with classification, segmentation
    and localization heads.

    The classification head is trained with the dataset's multiclass label
    (task :class:`~pyhealth.tasks.WILLIEClassification`); the segmentation
    head with the ``"mask"`` output of
    :class:`~pyhealth.tasks.WILLIESegmentation`. Localization boxes are
    derived from the predicted mask (:meth:`predict_boxes`), as in the
    original evaluation.

    Compared with the original multi-task training loop, each PyHealth
    dataset trains one task, so the learned uncertainty weighting between
    tasks is not used: the loss is the sum of the terms present in the batch
    (cross-entropy with label smoothing, BCE + Dice, detection objectness)
    plus ``aux_weight`` times the router load-balancing loss.

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` produced by one of
            the WILLIE tasks, or ``None`` to build the bare network.
        pretrained_backbone: Download DINOv2 weights through ``torch.hub``.
        backbone: Optional ready-made backbone module (used in tests).
        config: Optional :class:`WILLIEConfig`; ``num_classes`` is taken from
            the dataset's label processor when there is one.
        img_size: Input resolution (ignored when ``config`` is given).
        seg_size: Output resolution of the segmentation logits.
        label_smoothing: Label smoothing of the classification loss.
        aux_weight: Weight of the router load-balancing loss.

    Examples:
        >>> from pyhealth.datasets import WILLIEDataset, get_dataloader
        >>> from pyhealth.tasks import WILLIEClassification
        >>> dataset = WILLIEDataset(root="/content/Willie")
        >>> samples = dataset.set_task(WILLIEClassification(split="test"))
        >>> model = WILLIEMini(samples, pretrained_backbone=False)
        >>> ckpt = model.load_original_checkpoint("willie_mini_fold0_best.pt")
        >>> batch = next(iter(get_dataloader(samples, batch_size=4)))
        >>> out = model(**batch, return_seg=True)
        >>> boxes = model.predict_boxes(out["seg_logit"])
    """

    def __init__(
        self,
        dataset=None,
        pretrained_backbone: bool = True,
        backbone: nn.Module | None = None,
        config: WILLIEConfig | None = None,
        img_size: int = 518,
        seg_size: int = 512,
        label_smoothing: float = 0.1,
        aux_weight: float = 0.01,
    ):
        super().__init__(dataset=dataset)
        cfg = config if config is not None else WILLIEConfig(img_size=img_size)

        processors = self.label_processors if dataset is not None else {}
        self.cls_key: str | None = next(iter(processors), None)
        if self.cls_key is not None:
            cfg = replace(cfg, num_classes=processors[self.cls_key].output_size())
        self.mask_key: str | None = "mask" if "mask" in self.label_keys else None
        self.image_key: str = (
            "image"
            if "image" in self.feature_keys or not self.feature_keys
            else self.feature_keys[0]
        )

        self.cfg = cfg
        self.seg_size = seg_size
        self.label_smoothing = label_smoothing
        self.aux_weight = aux_weight

        self.encoder = _DINOv2MultiScale(cfg, pretrained_backbone, backbone)
        self.fpn = _FeaturePyramidNeck(cfg)
        self.wa_csa = _WA_CSA_Stack(cfg)
        self.cls_decoder = _ClassificationDecoder(cfg)
        self.seg_decoder = _SegmentationDecoder(cfg)
        self.det_decoder = _DetectionDecoder(cfg)

    # ── backbone freezing (the original recipe freezes it for 5 epochs) ──
    def freeze_backbone(self) -> None:
        """Freezes the DINOv2 backbone."""
        self.encoder.set_frozen(True)

    def unfreeze_backbone(self) -> None:
        """Unfreezes the DINOv2 backbone."""
        self.encoder.set_frozen(False)

    def backbone_parameters(self):
        """Parameters of the DINOv2 backbone (for a lower learning rate)."""
        return self.encoder.parameters()

    def head_parameters(self):
        """All parameters outside the backbone."""
        return [p for n, p in self.named_parameters() if not n.startswith("encoder.")]

    # ── forward ──
    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward pass.

        Args:
            **kwargs: Batch from a PyHealth dataloader. ``image`` is required;
                the multiclass label (classification task) and ``mask``
                (segmentation task) are optional and enable the losses.
                Pass ``return_seg=True`` to get the mask logits without a
                mask in the batch.

        Returns:
            ``logit``/``y_prob`` (classification), ``wound_embed``, and, when
            segmentation runs, ``seg_logit``, ``det_objectness``,
            ``det_bbox``, ``det_cls``. With labels or masks also ``loss`` and
            (for a class label) ``y_true``.
        """
        x = kwargs[self.image_key].to(self.device)
        pyr = self.wa_csa(self.fpn(self.encoder(x)))
        logits, embed = self.cls_decoder(pyr)

        if self.cls_key is not None:
            y_prob = self.label_processors[self.cls_key].activation(logits)
        else:
            y_prob = F.softmax(logits, dim=-1)
        out: dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
            "wound_embed": embed,
        }

        loss = None
        if self.cls_key is not None and self.cls_key in kwargs:
            y_true = kwargs[self.cls_key].to(self.device).long()
            out["y_true"] = y_true
            loss = F.cross_entropy(logits, y_true, label_smoothing=self.label_smoothing)

        has_mask = self.mask_key is not None and self.mask_key in kwargs
        if has_mask or kwargs.get("return_seg", False):
            seg = self.seg_decoder(pyr, embed, self.seg_size)
            det = self.det_decoder(pyr)
            out["seg_logit"] = seg
            out["det_objectness"] = det["objectness"]
            out["det_bbox"] = det["bbox"]
            out["det_cls"] = det["det_cls"]
            if has_mask:
                target = kwargs[self.mask_key].to(self.device).float()
                if target.shape[-2:] != seg.shape[-2:]:
                    target = F.interpolate(
                        target, seg.shape[-2:], mode="bilinear", align_corners=False
                    )
                out["y_true"] = target
                seg_loss = F.binary_cross_entropy_with_logits(seg, target) + _dice_loss(
                    seg, target
                )
                obj = det["objectness"]
                obj_target = F.interpolate(
                    target, obj.shape[-2:], mode="bilinear", align_corners=False
                )
                det_loss = F.binary_cross_entropy_with_logits(
                    obj, (obj_target > 0.3).float()
                )
                seg_total = seg_loss + det_loss
                loss = seg_total if loss is None else loss + seg_total

        if loss is not None:
            out["loss"] = loss + self.aux_weight * self.cls_decoder.router.aux_loss
        return out

    # ── helpers ──
    @torch.no_grad()
    def predict_boxes(
        self, seg_logit: torch.Tensor, threshold: float = 0.5, min_area: int = 50
    ) -> list[list[list[float]]]:
        """Boxes (normalised ``[x1, y1, x2, y2]``) from predicted masks."""
        masks = (torch.sigmoid(seg_logit) > threshold).float().cpu().numpy()[:, 0]
        return [mask_to_boxes(m, min_area) for m in masks]

    def load_original_checkpoint(
        self, path: str, map_location: str = "cpu", trusted: bool = False
    ) -> dict[str, Any]:
        """Loads a checkpoint released with the original WILLIE code.

        The file is read with ``torch.load(weights_only=True)``, which only
        accepts tensors, plain containers and, here, numpy scalars and dtypes
        (the released checkpoints store their metrics as numpy scalars). A
        file that holds any other Python object is rejected unless
        ``trusted=True``, which unpickles it in full; only do that for files
        from a source you trust.

        Args:
            path: Path to a ``.pt`` file with a ``model_state_dict`` entry,
                or to a bare state dict.
            map_location: Device to load the tensors on.
            trusted: Allow arbitrary pickled objects in the file.

        Returns:
            The checkpoint dictionary (``config``, ``metrics``, ``epoch`` ...).

        Raises:
            RuntimeError: If the file needs ``trusted=True``, or if any weight
                is missing or unexpected (apart from the PyHealth-only
                ``_dummy_param``).

        Examples:
            >>> model = WILLIEMini(pretrained_backbone=False)  # doctest: +SKIP
            >>> ckpt = model.load_original_checkpoint(  # doctest: +SKIP
            ...     "willie_mini_fold0_best.pt"
            ... )
        """
        if trusted:
            ckpt = torch.load(path, map_location=map_location, weights_only=False)
        else:
            try:
                with torch.serialization.safe_globals(_numpy_safe_globals()):
                    ckpt = torch.load(
                        path, map_location=map_location, weights_only=True
                    )
            except pickle.UnpicklingError as exc:
                raise RuntimeError(
                    f"{path} contains objects other than tensors. If you trust "
                    "the file, load it with trusted=True."
                ) from exc
        state = ckpt.get("model_state_dict", ckpt)
        result = self.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys if k != "_dummy_param"]
        if missing or result.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint does not match the model. Missing: {missing[:5]}, "
                f"unexpected: {list(result.unexpected_keys)[:5]}"
            )
        return ckpt
