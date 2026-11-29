"""Image only CaMCheX models for finding classification at the study level.

The multi view model adapts the view specific image encoders and Transformer
fusion from Sloan, Simpson and Mirmehdi (2026). It uses a linear classification
head and the PyHealth multilabel loss instead of the paper's ML Decoder and
asymmetric loss. It does not use clinical inputs or noisy student training.
https://proceedings.mlr.press/v297/sloan26a.html
"""

from collections.abc import Sequence
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence
from torchvision.models import (
    ConvNeXt_Small_Weights,
    ConvNeXt_Tiny_Weights,
    convnext_small,
    convnext_tiny,
)

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel

FRONTAL, LATERAL = 1, 2
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ViewEncoder(nn.Module):
    """Encode chest images as a grid of features without a classifier.

    Args:
        backbone: ``convnext_tiny`` or ``convnext_small``. Use ``tiny_cnn``
            only for smoke tests without pretrained weights.
        pretrained: Whether to use ImageNet weights. Torchvision downloads
            the weights if they are not already in the local cache.

    Examples:
        >>> encoder = ViewEncoder(backbone="tiny_cnn")
        >>> encoder(torch.zeros(2, 1, 32, 32)).shape
        torch.Size([2, 32, 2, 2])
    """

    def __init__(
        self, backbone: str = "convnext_tiny", pretrained: bool = False
    ) -> None:
        super().__init__()
        if backbone == "tiny_cnn":
            if pretrained:
                raise ValueError("tiny_cnn does not have pretrained weights.")
            self.features = nn.Sequential(
                nn.Conv2d(3, 16, kernel_size=5, stride=4, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, kernel_size=3, stride=4, padding=1),
                nn.GELU(),
            )
            self.out_channels = 32
        else:
            if backbone == "convnext_tiny":
                build, weights = convnext_tiny, ConvNeXt_Tiny_Weights.DEFAULT
            elif backbone == "convnext_small":
                build, weights = convnext_small, ConvNeXt_Small_Weights.DEFAULT
            else:
                raise ValueError(f"Unknown image backbone: {backbone!r}.")
            model = build(weights=weights if pretrained else None)
            self.features = model.features
            self.out_channels = model.classifier[-1].in_features
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Encode a batch of grayscale or RGB images scaled to [0, 1]."""
        if images.ndim != 4 or images.shape[1] not in (1, 3):
            raise ValueError("Expected images with shape (N, 1 or 3, H, W).")
        if images.shape[1] == 1:
            images = images.expand(-1, 3, -1, -1)
        return self.features((images - self.mean) / self.std)


def pad_study_images(
    studies: Sequence[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a PyHealth batch of ``time_image`` outputs along the image axis.

    Args:
        studies: One ``(images, timestamps, 'image')`` tuple per study.

    Returns:
        Images of shape ``(batch, max_images, C, H, W)`` and a boolean mask
        of shape ``(batch, max_images)`` that is true for each real image.

    Examples:
        >>> studies = [(torch.zeros(1, 1, 32, 32), torch.zeros(1), "image")]
        >>> images, mask = pad_study_images(studies)
        >>> mask.tolist()
        [[True]]
    """
    if not studies:
        raise ValueError("A batch must contain at least one study.")
    images = [item[0] for item in studies]
    for value in images:
        if value.ndim != 4 or len(value) == 0 or value.shape[1] not in (1, 3):
            raise ValueError("Each study needs images of shape (N, 1 or 3, H, W).")
        if value.shape[1:] != images[0].shape[1:]:
            raise ValueError(
                "Images must have the same channel and spatial dimensions."
            )
    padded = pad_sequence(images, batch_first=True)
    counts = torch.tensor([len(x) for x in images], device=padded.device)
    mask = torch.arange(padded.shape[1], device=padded.device) < counts[:, None]
    return padded, mask


class _CaMCheXBase(BaseModel):
    def __init__(self, dataset: SampleDataset, image_key: str) -> None:
        super().__init__(dataset=dataset)
        if image_key not in self.feature_keys:
            raise ValueError(f"Image field {image_key!r} is not a dataset input.")
        if self.mode != "multilabel":
            raise ValueError("CaMCheX requires exactly one multilabel output.")
        self.image_key = image_key
        self.label_key = next(iter(self.label_processors))

    def _output(self, logit: torch.Tensor, batch: dict[str, Any]) -> dict[str, Any]:
        output = {"logit": logit, "y_prob": self.label_processor.activation(logit)}
        if self.label_key in batch:
            labels = batch[self.label_key].to(device=logit.device, dtype=logit.dtype)
            output["loss"] = self.label_processor.loss(logit, labels)
            output["y_true"] = labels
        return output


class CaMCheXSingleView(_CaMCheXBase):
    """Classify a study from its first retained image.

    The accompanying task orders frontal images before lateral images. This
    baseline does not pool predictions across multiple images.

    Args:
        dataset: Dataset with a ``time_image`` input and one multilabel output.
        image_key: Name of the input holding the images.
        backbone: Backbone name accepted by :class:`ViewEncoder`.
        pretrained: Whether to start from ImageNet weights.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> dataset = create_sample_dataset(
        ...     [{"patient_id": "p0", "images": [0], "labels": ["finding"]}],
        ...     input_schema={"images": "tensor"},
        ...     output_schema={"labels": ("multilabel", {"labels": ["finding"]})},
        ... )
        >>> model = CaMCheXSingleView(dataset, backbone="tiny_cnn")
        >>> images = [(torch.zeros(1, 1, 32, 32), torch.zeros(1), "image")]
        >>> model(images=images)["y_prob"].shape
        torch.Size([1, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        image_key: str = "images",
        backbone: str = "convnext_tiny",
        pretrained: bool = False,
    ) -> None:
        super().__init__(dataset, image_key)
        self.encoder = ViewEncoder(backbone=backbone, pretrained=pretrained)
        self.head = nn.Linear(
            self.encoder.out_channels, self.label_processor.output_size()
        )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Return study logits and probabilities, plus loss when labels are given."""
        images, _ = pad_study_images(kwargs[self.image_key])
        features = self.encoder(images[:, 0].to(self.device))
        return self._output(self.head(features.mean(dim=(-2, -1))), kwargs)


class CaMCheXMultiView(_CaMCheXBase):
    """Classify a study by fusing frontal and lateral image features.

    The model adds learned spatial and view embeddings to each image grid.
    A Transformer fuses all image tokens, and a linear head predicts findings
    from the pooled classification token. Padding and dropped views do not
    contribute to attention. View dropout runs only during training.

    Args:
        dataset: Dataset with a ``time_image`` input, aligned view codes and
            one multilabel output.
        image_key: Name of the input holding the images.
        view_key: Name of the padded view tensor, with 1 for frontal, 2 for
            lateral and 0 for padding.
        backbone: Backbone name accepted by :class:`ViewEncoder`.
        pretrained: Whether to start from ImageNet weights.
        shared_encoder: Whether frontal and lateral views share weights.
        embed_dim: Width of the fusion tokens.
        num_heads: Number of attention heads.
        num_layers: Number of Transformer layers.
        dropout: Dropout probability inside the Transformer.
        view_dropout: Probability of dropping each image during training. The
            model restores one uniformly selected image if all were dropped.

    Examples:
        Once ``dataset`` and ``batch`` are built by the task:

        >>> model = CaMCheXMultiView(dataset, view_dropout=0.3)  # doctest: +SKIP
        >>> y_prob = model(**batch)["y_prob"]  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        image_key: str = "images",
        view_key: str = "views",
        backbone: str = "convnext_tiny",
        pretrained: bool = False,
        shared_encoder: bool = False,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
        view_dropout: float = 0.0,
    ) -> None:
        super().__init__(dataset, image_key)
        if view_key not in self.feature_keys:
            raise ValueError(f"View field {view_key!r} is not a dataset input.")
        if not 0.0 <= view_dropout < 1.0:
            raise ValueError("view_dropout must be in [0, 1).")
        if min(embed_dim, num_heads, num_layers) < 1 or embed_dim % num_heads:
            raise ValueError(
                "Fusion sizes must be positive and heads must divide embed_dim."
            )
        self.view_key = view_key
        self.view_dropout = view_dropout
        self.frontal_encoder = ViewEncoder(backbone=backbone, pretrained=pretrained)
        self.lateral_encoder = (
            self.frontal_encoder
            if shared_encoder
            else ViewEncoder(backbone=backbone, pretrained=pretrained)
        )
        self.project = nn.Conv2d(self.frontal_encoder.out_channels, embed_dim, 1)
        self.position = nn.Parameter(torch.empty(1, embed_dim, 16, 16))
        self.view_embedding = nn.Embedding(3, embed_dim, padding_idx=0)
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=4 * embed_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.fusion = nn.TransformerEncoder(
            layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, self.label_processor.output_size())
        nn.init.trunc_normal_(self.position, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)

    def drop_views(self, mask: torch.Tensor) -> torch.Tensor:
        """Randomly hide real image slots while keeping one per nonempty study."""
        if self.view_dropout == 0:
            return mask
        scores = torch.rand(mask.shape, device=mask.device)
        kept = mask & (scores >= self.view_dropout)
        fallback = scores.masked_fill(~mask, -1).argmax(dim=1, keepdim=True)
        keep_one = torch.zeros_like(mask).scatter_(1, fallback, True) & mask
        return kept | (~kept.any(dim=1, keepdim=True) & keep_one)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Fuse the available images and return the study predictions."""
        images, mask = pad_study_images(kwargs[self.image_key])
        images, mask = images.to(self.device), mask.to(self.device)
        views = kwargs[self.view_key].to(self.device)
        if views.shape != mask.shape:
            raise ValueError("Each real image needs one aligned view code.")
        known = (views == FRONTAL) | (views == LATERAL)
        if not torch.equal(known, mask) or (views[~mask] != 0).any():
            raise ValueError("Real images need view codes 1 or 2. Padding must be 0.")
        views = views.long()
        if self.training:
            mask = self.drop_views(mask)

        batch_size, slots = mask.shape
        flat_views, flat_mask = views.flatten(), mask.flatten()
        flat_images = images.flatten(0, 1)
        encoded, indices = [], []
        for code, encoder in (
            (FRONTAL, self.frontal_encoder),
            (LATERAL, self.lateral_encoder),
        ):
            index = torch.where((flat_views == code) & flat_mask)[0]
            if index.numel():
                grid = self.project(encoder(flat_images.index_select(0, index)))
                position = F.interpolate(
                    self.position,
                    size=grid.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
                tokens = (grid + position.to(grid.dtype)).flatten(2).transpose(1, 2)
                encoded.append(
                    tokens + self.view_embedding.weight[code].to(tokens.dtype)
                )
                indices.append(index)

        tokens = torch.cat(encoded)
        per_image, width = tokens.shape[1:]
        sequence = tokens.new_zeros(batch_size * slots, per_image, width)
        sequence = sequence.index_copy(0, torch.cat(indices), tokens)
        sequence = sequence.reshape(batch_size, slots * per_image, width)
        cls = self.cls_token.expand(batch_size, -1, -1).to(tokens.dtype)
        sequence = torch.cat((cls, sequence), dim=1)
        padding = ~mask.repeat_interleave(per_image, dim=1)
        padding = F.pad(padding, (1, 0), value=False)
        fused = self.fusion(sequence, src_key_padding_mask=padding)[:, 0]
        return self._output(self.head(self.norm(fused)), kwargs)
