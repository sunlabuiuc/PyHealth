"""DynUNet for segmentation: the nnU-Net architecture template, without the rest of the nnU-Net pipeline."""

from __future__ import annotations

from torch import nn

# _materialize is shared with UNet on purpose: the subclass must read a sample's shape exactly as UNet does,
# including images that are loaded lazily.
from .unet import UNet, _materialize


class _PaddedToMultiple(nn.Module):
    """Zero-pads each spatial side up to a multiple of the total stride and crops the output back."""

    def __init__(self, network: nn.Module, multiple: tuple) -> None:
        super().__init__()
        self.network = network
        self.multiple = tuple(multiple)

    def forward(self, x):
        shape = x.shape[2:]
        pad = []
        for n, m in zip(reversed(shape), reversed(self.multiple)):
            pad.extend((0, -n % m))
        out = self.network(nn.functional.pad(x, pad))
        return out[(slice(None), slice(None)) + tuple(slice(0, n) for n in shape)]


def downsampling_strides(size, min_bottleneck: int = 4) -> list:
    """nnU-Net's rule: halve each side until another halving would leave fewer than ``min_bottleneck`` voxels.

    Returns one stride per resolution stage (the first is all ones).

    Examples:
        >>> downsampling_strides((96, 128, 128))
        [[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]
    """
    counts = []
    for side in size:
        count = 0
        while side // 2 ** (count + 1) >= min_bottleneck:
            count += 1
        counts.append(count)
    return [[1] * len(size)] + [[2 if stage <= count else 1 for count in counts] for stage in range(1, max(counts) + 1)]


class DynUNet(UNet):
    """The nnU-Net architecture template (Isensee et al., Nature Methods 2021, https://arxiv.org/abs/1904.08128).

    A plain U-Net with two convolution, instance-norm, leaky-ReLU (0.01) blocks per
    resolution in encoder and decoder, strided-convolution downsampling, transposed-
    convolution upsampling, 32 features doubled per level and capped at 320 (3D),
    and each side halved until it would fall below 4 voxels. The network is MONAI's
    ``monai.networks.nets.DynUNet`` (requires ``monai``); loss, label handling and
    outputs are those of :class:`~pyhealth.models.UNet`.

    This is the network only, **not nnU-Net**: preprocessing, patch and batch size,
    augmentation, deep supervision, the training schedule and ensembling are whatever
    the caller uses, and without voxel spacings all axes are treated as isotropic.

    Args:
        dataset: Segmentation ``SampleDataset``.
        img_size: Size the topology is derived from; taken from the first sample when
            not given (pass it when volumes differ in size). Inputs of any size work:
            they are zero-padded to a multiple of the total stride and cropped back.
        base_channels: Features of the first stage.
        max_channels: Cap on features (320 for 3D, 512 for 2D when not given).

    Examples:
        >>> from pyhealth.models import DynUNet
        >>> DynUNet.__mro__[1].__name__
        'UNet'
    """

    def __init__(self, dataset, *args, img_size=None, base_channels: int = 32, max_channels: int | None = None, **kwargs) -> None:
        for reserved in ("depth", "bilinear", "norm"):
            if reserved in kwargs:
                raise TypeError(f"DynUNet has no {reserved!r} argument")
        if img_size is None:
            feature_key = next(iter(dataset.input_schema))
            sample = dataset[0][feature_key]
            if isinstance(sample, tuple):
                sample = sample[0]
            img_size = _materialize(sample, dataset.input_processors.get(feature_key)).shape[1:]
        img_size = tuple(int(v) for v in img_size)
        if any(v < 1 for v in img_size):
            raise ValueError(f"img_size sides must be positive, got {img_size}")
        strides = downsampling_strides(img_size)
        if len(strides) < 2:
            raise ValueError(f"img_size {img_size} is too small to downsample")
        self._topology = {"img_size": img_size, "strides": strides, "max_channels": max_channels}
        # depth 1: UNet.forward does not pad; the network pads per axis itself
        super().__init__(dataset, *args, depth=1, base_channels=base_channels, **kwargs)

    @property
    def img_size(self) -> tuple:
        return self._topology["img_size"]

    @property
    def strides(self) -> list:
        return self._topology["strides"]

    def _build_network(self, spatial_dim, in_channels, num_classes, base_channels, depth, bilinear, dropout, norm) -> nn.Module:
        try:
            from monai.networks.nets import DynUNet as MonaiDynUNet
        except ImportError as error:
            raise ImportError("DynUNet needs MONAI: pip install monai") from error
        if len(self.img_size) != spatial_dim:
            raise ValueError(f"img_size {self.img_size} does not match spatial_dim {spatial_dim}")
        strides = self.strides
        cap = self._topology["max_channels"] or (320 if spatial_dim == 3 else 512)
        filters = [min(base_channels * 2 ** stage, cap) for stage in range(len(strides))]
        kernels = [[3] * spatial_dim for _ in strides]
        network = MonaiDynUNet(spatial_dims=spatial_dim, in_channels=in_channels, out_channels=num_classes,
                               kernel_size=kernels, strides=strides, upsample_kernel_size=strides[1:], filters=filters,
                               norm_name=("instance", {"affine": True}), act_name=("leakyrelu", {"negative_slope": 0.01}),
                               dropout=dropout if dropout else None, deep_supervision=False, res_block=False)
        multiple = [1] * spatial_dim
        for stride in strides:
            multiple = [m * s for m, s in zip(multiple, stride)]
        return _PaddedToMultiple(network, multiple)
