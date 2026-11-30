"""MEDFAIR debiasing baselines for fair medical imaging classification.

Paper:
    Yongshuo Zong, Yongxin Yang, and Timothy Hospedales.
    "MEDFAIR: Benchmarking Fairness for Medical Imaging."
    International Conference on Learning Representations (ICLR 2023).
    https://arxiv.org/abs/2210.01725

Official code:
    https://github.com/ys-zong/MEDFAIR
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.models as tv_models
from torch import nn
from torch.utils.data import WeightedRandomSampler

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel

SUPPORTED_METHODS = ("erm", "group_dro", "domain_ind")
SUPPORTED_BACKBONES = ("simple_cnn", "resnet18", "densenet121")


class _SimpleCNNBackbone(nn.Module):
    """Lightweight 2D CNN feature extractor for fast CPU runs and unit tests."""

    def __init__(self, in_channels: int = 1, feature_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, feature_dim, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(feature_dim),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.out_dim = feature_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def _build_backbone(
    backbone: str, in_channels: int = 1, pretrained: bool = False
) -> tuple[nn.Module, int]:
    """Build an image feature extractor and return ``(module, feature_dim)``."""
    if backbone == "simple_cnn":
        net = _SimpleCNNBackbone(in_channels=in_channels)
        return net, net.out_dim

    if backbone == "resnet18":
        weights = tv_models.ResNet18_Weights.DEFAULT if pretrained else None
        net = tv_models.resnet18(weights=weights)
        if in_channels != 3:
            net.conv1 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        feature_dim = net.fc.in_features
        net.fc = nn.Identity()
        return net, feature_dim

    if backbone == "densenet121":
        weights = tv_models.DenseNet121_Weights.DEFAULT if pretrained else None
        net = tv_models.densenet121(weights=weights)
        if in_channels != 3:
            net.features.conv0 = nn.Conv2d(
                in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
        feature_dim = net.classifier.in_features
        net.classifier = nn.Identity()
        return net, feature_dim

    raise ValueError(
        f"Unsupported backbone {backbone!r}; expected one of {SUPPORTED_BACKBONES}."
    )


class GroupDROLoss(nn.Module):
    """Group Distributionally Robust Optimization (GroupDRO) loss.

    Implements the exponentiated-gradient group-robust loss from Sagawa et al.
    (ICLR 2020) as benchmarked in MEDFAIR (Zong et al., ICLR 2023). Maintains
    an adversarial probability distribution ``adv_probs`` over sensitive groups
    and upweights groups with higher empirical loss on each update.

    Args:
        num_groups: Number of demographic/sensitive groups.
        step_size: Exponentiated-gradient step size ``eta``. Default is 0.01.
        group_counts: Optional per-group training counts for group-size
            adjustment ``adj / sqrt(n_g)``.
        adj: Optional group-size adjustment constant ``C`` (applied when
            ``group_counts`` is provided and ``adj > 0``). Default is 0.0.
        normalize_loss: Whether to normalize group losses before updating
            ``adv_probs``. Default is False.

    Examples:
        >>> import torch
        >>> from pyhealth.models.medfair import GroupDROLoss
        >>> criterion = GroupDROLoss(num_groups=2, step_size=0.1)
        >>> per_sample = torch.tensor([0.1, 0.2, 2.0, 2.5])
        >>> groups = torch.tensor([0, 0, 1, 1])
        >>> loss = criterion(per_sample, groups)
        >>> bool(criterion.adv_probs[1] > criterion.adv_probs[0])
        True
    """

    def __init__(
        self,
        num_groups: int,
        step_size: float = 0.01,
        group_counts: Sequence[int] | None = None,
        adj: float = 0.0,
        normalize_loss: bool = False,
    ) -> None:
        super().__init__()
        if num_groups < 2:
            raise ValueError(f"num_groups must be >= 2, got {num_groups}.")
        self.num_groups = int(num_groups)
        self.step_size = float(step_size)
        self.adj = float(adj)
        self.normalize_loss = bool(normalize_loss)

        self.register_buffer(
            "adv_probs", torch.ones(self.num_groups) / self.num_groups
        )
        if group_counts is not None:
            counts = torch.as_tensor(group_counts, dtype=torch.float32)
            if counts.shape != (self.num_groups,):
                raise ValueError(
                    f"group_counts must have length {self.num_groups}, "
                    f"got {tuple(counts.shape)}."
                )
            self.register_buffer("group_counts", counts.clamp(min=1.0))
        else:
            self.group_counts: torch.Tensor | None = None

    def forward(
        self,
        per_sample_losses: torch.Tensor,
        group_idx: torch.Tensor,
        update_weights: bool = True,
    ) -> torch.Tensor:
        """Compute the group-weighted robust loss.

        Args:
            per_sample_losses: 1D tensor of per-sample losses of shape ``(B,)``.
            group_idx: 1D integer tensor of group indices in ``[0, num_groups)``.
            update_weights: Whether to update ``adv_probs`` (typically True
                during training and False during evaluation).

        Returns:
            Scalar GroupDRO loss tensor.
        """
        losses = per_sample_losses.reshape(-1)
        groups = group_idx.reshape(-1).long()
        group_ids = torch.arange(self.num_groups, device=losses.device).unsqueeze(1)
        group_map = (groups.unsqueeze(0) == group_ids).float()
        group_count = group_map.sum(dim=1)
        group_denom = group_count + (group_count == 0).float()
        group_loss = (group_map @ losses) / group_denom

        if update_weights:
            adjusted = group_loss.detach().clone()
            if self.adj > 0 and self.group_counts is not None:
                adjusted = adjusted + self.adj / torch.sqrt(self.group_counts)
            if self.normalize_loss:
                denom = adjusted.sum().clamp(min=1e-12)
                adjusted = adjusted / denom
            updated = self.adv_probs * torch.exp(self.step_size * adjusted)
            updated = updated / updated.sum().clamp(min=1e-12)
            self.adv_probs.copy_(updated)

        return torch.dot(group_loss, self.adv_probs)


def make_group_balanced_sampler(
    dataset: SampleDataset | Sequence[dict],
    sensitive_key: str = "sensitive_attr",
    label_key: str | None = "label",
    num_samples: int | None = None,
) -> WeightedRandomSampler:
    """Build a MEDFAIR inverse-frequency resampling ``WeightedRandomSampler``.

    Balances sampling across sensitive groups (or ``(sensitive_group, label)``
    strata when ``label_key`` is given), matching MEDFAIR's resampling baseline.

    Args:
        dataset: Dataset yielding dictionaries containing ``sensitive_key``.
        sensitive_key: Dictionary key holding the sensitive attribute.
        label_key: Optional label key to balance jointly across
            ``(group, label)`` pairs. Set to ``None`` to balance by group only.
        num_samples: Number of samples drawn per epoch. Defaults to
            ``len(dataset)``.

    Returns:
        A :class:`torch.utils.data.WeightedRandomSampler`.

    Examples:
        >>> from pyhealth.models.medfair import make_group_balanced_sampler
        >>> ds = [{"sensitive_attr": 0, "label": 0}] * 8 + [{"sensitive_attr": 1, "label": 1}] * 2
        >>> sampler = make_group_balanced_sampler(ds)
        >>> len(sampler)
        10
    """
    if len(dataset) == 0:
        raise ValueError("dataset must not be empty.")

    strata = []
    for i in range(len(dataset)):
        sample = dataset[i]
        g = sample[sensitive_key]
        if torch.is_tensor(g):
            g = g.item()
        if label_key is not None and label_key in sample:
            y = sample[label_key]
            if torch.is_tensor(y):
                y = y.item()
            strata.append((int(g), int(y)))
        else:
            strata.append(int(g))

    counts: dict = {}
    for s in strata:
        counts[s] = counts.get(s, 0) + 1

    weights = torch.tensor(
        [1.0 / counts[s] for s in strata], dtype=torch.double
    )
    n_draw = len(dataset) if num_samples is None else int(num_samples)
    return WeightedRandomSampler(weights=weights, num_samples=n_draw, replacement=True)


class MEDFAIRModel(BaseModel):
    """MEDFAIR image classifier supporting ERM, GroupDRO, and DomainInd.

    Provides three core debiasing baselines from MEDFAIR (Zong et al.,
    ICLR 2023) under a single PyHealth :class:`~pyhealth.models.BaseModel`
    interface compatible with :class:`~pyhealth.trainer.Trainer`:

    - ``method="erm"``: standard empirical risk minimization (BCE loss).
    - ``method="group_dro"``: GroupDRO (Sagawa et al., ICLR 2020) minimizing
      worst-group loss via :class:`GroupDROLoss`.
    - ``method="domain_ind"``: Domain Independent Training (Wang et al.,
      CVPR 2020), training one classifier head per sensitive group and summing
      domain logits at inference (``inference_sum_prob`` in MEDFAIR).

    Args:
        dataset: A :class:`~pyhealth.datasets.SampleDataset` with an image
            feature, a sensitive attribute key, and a binary label.
        method: Training/debiasing baseline: ``"erm"``, ``"group_dro"``, or
            ``"domain_ind"``. Default is ``"erm"``.
        backbone: Image feature extractor: ``"simple_cnn"``, ``"resnet18"``,
            or ``"densenet121"``. Default is ``"resnet18"``.
        num_groups: Number of sensitive groups. Default is 2.
        in_channels: Number of input image channels (1 for grayscale CXR,
            3 for RGB). Default is 1.
        pretrained: Whether to load torchvision pretrained backbone weights.
            Default is False.
        image_key: Input key for image tensors. Default is ``"image"``.
        sensitive_key: Input key for integer group IDs. Default is
            ``"sensitive_attr"``.
        dro_step_size: Step size for :class:`GroupDROLoss`. Default is 0.01.
        dro_adj: Group-size adjustment for :class:`GroupDROLoss`. Default is 0.0.
        group_counts: Optional per-group training counts for GroupDRO.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models.medfair import MEDFAIRModel
        >>> samples = [
        ...     {
        ...         "patient_id": f"p{i}",
        ...         "image": torch.randn(1, 32, 32),
        ...         "sensitive_attr": i % 2,
        ...         "label": i % 2,
        ...     }
        ...     for i in range(4)
        ... ]
        >>> ds = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"image": "raw", "sensitive_attr": "raw"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = MEDFAIRModel(ds, method="group_dro", backbone="simple_cnn")
        >>> out = model(
        ...     image=torch.randn(2, 1, 32, 32),
        ...     sensitive_attr=torch.tensor([0, 1]),
        ...     label=torch.tensor([[0.0], [1.0]]),
        ... )
        >>> tuple(out["y_prob"].shape)
        (2, 1)
    """

    def __init__(
        self,
        dataset: SampleDataset,
        method: str = "erm",
        backbone: str = "resnet18",
        num_groups: int = 2,
        in_channels: int = 1,
        pretrained: bool = False,
        image_key: str = "image",
        sensitive_key: str = "sensitive_attr",
        dro_step_size: float = 0.01,
        dro_adj: float = 0.0,
        group_counts: Sequence[int] | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        if method not in SUPPORTED_METHODS:
            raise ValueError(
                f"Unsupported method {method!r}; expected one of {SUPPORTED_METHODS}."
            )
        if num_groups < 2:
            raise ValueError(f"num_groups must be >= 2, got {num_groups}.")

        self.method = method
        self.backbone_name = backbone
        self.num_groups = int(num_groups)
        self.image_key = image_key
        self.sensitive_key = sensitive_key
        self.label_key = self.label_keys[0] if self.label_keys else "label"

        self.backbone, feature_dim = _build_backbone(
            backbone=backbone, in_channels=in_channels, pretrained=pretrained
        )
        head_out_dim = self.num_groups if method == "domain_ind" else 1
        self.classifier = nn.Linear(feature_dim, head_out_dim)

        if method == "group_dro":
            self.dro_loss = GroupDROLoss(
                num_groups=self.num_groups,
                step_size=dro_step_size,
                group_counts=group_counts,
                adj=dro_adj,
            )
        else:
            self.dro_loss = None

    def _to_image_tensor(self, images) -> torch.Tensor:
        if isinstance(images, (list, tuple)):
            images = torch.stack(
                [
                    img if torch.is_tensor(img) else torch.as_tensor(img)
                    for img in images
                ],
                dim=0,
            )
        return images.to(device=self.device, dtype=torch.float32)

    def _to_group_tensor(self, groups) -> torch.Tensor:
        if torch.is_tensor(groups):
            return groups.to(device=self.device, dtype=torch.long).reshape(-1)
        return torch.as_tensor(
            np.asarray(groups, dtype=np.int64),
            device=self.device,
            dtype=torch.long,
        ).reshape(-1)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Run forward pass and compute method-specific loss if labels are given."""
        x = self._to_image_tensor(kwargs[self.image_key])
        features = self.backbone(x)
        raw_logits = self.classifier(features)

        if self.method == "domain_ind":
            # MEDFAIR inference_sum_prob: sum per-domain logits across all groups
            pred_logit = raw_logits.sum(dim=1, keepdim=True)
        else:
            pred_logit = raw_logits

        y_prob = torch.sigmoid(pred_logit)
        output: dict[str, torch.Tensor] = {
            "logit": pred_logit,
            "y_prob": y_prob,
        }

        if self.label_key in kwargs:
            y_true = kwargs[self.label_key]
            if not torch.is_tensor(y_true):
                y_true = torch.as_tensor(y_true)
            y_true = y_true.to(device=self.device, dtype=torch.float32).reshape(-1, 1)

            if self.method == "erm":
                loss = F.binary_cross_entropy_with_logits(pred_logit, y_true)
            elif self.method == "group_dro":
                groups = self._to_group_tensor(kwargs[self.sensitive_key])
                per_sample = F.binary_cross_entropy_with_logits(
                    pred_logit, y_true, reduction="none"
                ).reshape(-1)
                loss = self.dro_loss(
                    per_sample, groups, update_weights=self.training
                )
            else:  # domain_ind
                groups = self._to_group_tensor(kwargs[self.sensitive_key])
                domain_logit = raw_logits.gather(1, groups.unsqueeze(1))
                loss = F.binary_cross_entropy_with_logits(domain_logit, y_true)

            output["loss"] = loss
            output["y_true"] = y_true

        return output
