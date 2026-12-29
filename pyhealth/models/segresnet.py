"""SegResNet: a second segmentation architecture that shares the U-Net pipeline.

``SegResNet`` wraps :class:`monai.networks.nets.SegResNet` (Myronenko 2018, a
residual encoder-decoder with group normalisation) in the :class:`UNet` model
class, so the label processors, the Dice + cross-entropy loss, the padding to a
valid input size, the forward pass, sliding-window inference and the
segmentation calibration methods all behave exactly as for the U-Net. Only the
network changes.
"""

from __future__ import annotations

from torch import nn

from .unet import UNet


def _require_monai_segresnet():
    try:
        from monai.networks.nets import SegResNet as MonaiSegResNet
    except ImportError as exc:  # pragma: no cover - exercised without monai
        raise ImportError(
            "SegResNet requires MONAI. Install it with "
            "`pip install 'monai>=1.6.1,<2'` or `pip install pyhealth[imaging]`."
        ) from exc
    return MonaiSegResNet


class SegResNet(UNet):
    """Residual encoder-decoder for 2D or 3D segmentation.

    Takes the arguments of :class:`UNet`, with these differences:
    ``base_channels`` is the number of filters after the first convolution
    (MONAI's ``init_filters``, default 8), ``depth`` is the number of
    resolution levels (default 4), and ``norm`` is ``"group"`` (the paper's
    choice and the default), ``"batch"`` or ``"instance"``. The number of
    residual blocks per level follows Myronenko (2018): one at the top, four at
    the bottom and two in between going down (``(1, 2, 2, 4)`` for four
    levels), and one per level going up. ``bilinear`` has no effect.

    Input sizes are padded to a multiple of ``2 ** (depth - 1)`` and the output
    is cropped back, as in :class:`UNet`.

    Examples:
        >>> from pyhealth.models import SegResNet
        >>> SegResNet.__name__
        'SegResNet'
    """

    def __init__(
        self,
        dataset,
        *args,
        base_channels: int = 8,
        depth: int = 4,
        norm: str | None = "group",
        **kwargs,
    ) -> None:
        if norm not in (None, "group", "batch", "instance"):
            raise ValueError("norm must be 'group', 'batch', 'instance' or None.")
        super().__init__(
            dataset,
            *args,
            base_channels=base_channels,
            depth=depth,
            norm=norm or "group",
            **kwargs,
        )

    @staticmethod
    def _build_network(
        spatial_dim: int,
        in_channels: int,
        num_classes: int,
        base_channels: int,
        depth: int,
        bilinear: bool,
        dropout: float,
        norm: str | None,
    ) -> nn.Module:
        """Build the MONAI SegResNet."""
        monai_segresnet = _require_monai_segresnet()
        kind = (norm or "group").lower()
        if kind == "group":
            # 8 groups as in MONAI's default, fewer when the width is smaller.
            groups = max(g for g in range(1, 9) if base_channels % g == 0)
            norm_spec = ("GROUP", {"num_groups": groups})
        else:
            norm_spec = kind.upper()
        if depth == 1:
            blocks_down = (1,)
        else:
            blocks_down = (1,) + (2,) * (depth - 2) + (4,)
        return monai_segresnet(
            spatial_dims=spatial_dim,
            init_filters=base_channels,
            in_channels=in_channels,
            out_channels=num_classes,
            dropout_prob=dropout or None,
            norm=norm_spec,
            blocks_down=blocks_down,
            blocks_up=(1,) * (depth - 1),
        )
