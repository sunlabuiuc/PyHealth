"""UNETR for segmentation: a transformer encoder with a convolutional decoder."""

from __future__ import annotations

from torch import nn

# _materialize is shared with UNet on purpose: the subclass must read a sample's shape exactly as UNet does,
# including images that are loaded lazily.
from .unet import UNet, _materialize


class _PaddedToSize(nn.Module):
    """Zero-pads an input up to the network's fixed size and crops the output back."""

    def __init__(self, network: nn.Module, size: tuple) -> None:
        super().__init__()
        self.network = network
        self.size = tuple(size)

    def forward(self, x):
        shape = x.shape[2:]
        if any(n > m for n, m in zip(shape, self.size)):
            raise ValueError(f"input {tuple(shape)} is larger than img_size {self.size}; pass a larger img_size")
        pad = []
        for n, m in zip(reversed(shape), reversed(self.size)):
            pad.extend((0, m - n))
        out = self.network(nn.functional.pad(x, pad))
        return out[(slice(None), slice(None)) + tuple(slice(0, n) for n in shape)]


class UNETR(UNet):
    """UNETR (Hatamizadeh et al., WACV 2022, https://arxiv.org/abs/2103.10504).

    A Vision Transformer encodes non-overlapping 16-voxel patches and a
    convolutional decoder with skip connections from the encoder layers
    predicts the mask. The network is MONAI's ``monai.networks.nets.UNETR``
    (requires ``monai``); the loss, label handling and outputs are those of
    :class:`~pyhealth.models.UNet`. Sizes default to the paper's (ViT-B: 768
    hidden units, 12 heads, 12 layers; feature size 16; instance norm).

    Args:
        dataset: Segmentation ``SampleDataset``.
        img_size: The network's fixed input size, each side a multiple of 16.
            Smaller inputs are zero-padded to it and the output cropped back, so
            volumes of different sizes work; larger inputs are an error. When
            not given it is the first sample's size rounded up, so pass it for
            data whose volumes differ in size.
        feature_size: Width of the first decoder stage.
        hidden_size: Transformer embedding size.
        mlp_dim: Transformer feed-forward size.
        num_heads: Attention heads; must divide ``hidden_size``.
        dropout: Dropout inside the transformer.
        norm: Decoder normalisation, ``"instance"`` or ``"batch"``.

    Examples:
        >>> from pyhealth.models import UNETR
        >>> UNETR.__mro__[1].__name__
        'UNet'
    """

    PATCH = 16

    def __init__(
        self,
        dataset,
        *args,
        img_size=None,
        feature_size: int = 16,
        hidden_size: int = 768,
        mlp_dim: int = 3072,
        num_heads: int = 12,
        norm: str | None = "instance",
        **kwargs,
    ) -> None:
        if norm not in (None, "instance", "batch"):
            raise ValueError("norm must be 'instance', 'batch' or None.")
        if int(hidden_size) % int(num_heads):
            raise ValueError("num_heads must divide hidden_size.")
        for reserved in ("depth", "base_channels", "bilinear"):
            if reserved in kwargs:
                raise TypeError(f"UNETR has no {reserved!r} argument")
        if img_size is None:
            feature_key = next(iter(dataset.input_schema))
            sample = dataset[0][feature_key]
            if isinstance(sample, tuple):
                sample = sample[0]
            shape = _materialize(sample, dataset.input_processors.get(feature_key)).shape[1:]
            img_size = tuple(-(-int(v) // self.PATCH) * self.PATCH for v in shape)
        img_size = tuple(int(v) for v in img_size)
        if any(v < self.PATCH or v % self.PATCH for v in img_size):
            raise ValueError(f"every side of img_size must be a multiple of {self.PATCH}, got {img_size}")
        self._unetr = {"img_size": img_size, "feature_size": int(feature_size), "hidden_size": int(hidden_size),
                       "mlp_dim": int(mlp_dim), "num_heads": int(num_heads)}
        # depth 5 makes UNet.forward pad to multiples of 16, the patch size
        super().__init__(dataset, *args, depth=5, norm=norm or "instance", **kwargs)

    @property
    def img_size(self) -> tuple:
        return self._unetr["img_size"]

    def _build_network(self, spatial_dim, in_channels, num_classes, base_channels, depth, bilinear, dropout, norm) -> nn.Module:
        try:
            from monai.networks.nets import UNETR as MonaiUNETR
        except ImportError as error:
            raise ImportError("UNETR needs MONAI: pip install monai") from error
        if len(self.img_size) != spatial_dim:
            raise ValueError(f"img_size {self.img_size} does not match spatial_dim {spatial_dim}")
        network = MonaiUNETR(in_channels=in_channels, out_channels=num_classes, spatial_dims=spatial_dim,
                             norm_name=norm, dropout_rate=dropout, **self._unetr)
        return _PaddedToSize(network, self.img_size)
