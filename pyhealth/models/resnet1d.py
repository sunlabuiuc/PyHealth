"""1D ResNet backbone for sequence and signal encoding. For use in
implementation of models.clip_pretraining.py and models.clip_finetune.py
NOT A STANDALONE PYHEALTH MODEL.
Main model contribution for our project is in clip_pretraining.py and clip_finetune.py

High-level overview:
    :class:`ResNet1D` is a ResNet-18-style encoder over 1D inputs (e.g. ECG
    leads or tabular features shaped as ``(batch, channels, length)``). It
    stacks residual :class:`BasicBlock` stages, global-average-pools, and
    projects to ``n_classes`` (label count, or a hidden size when used as an
    encoder). Adapted from Hong et al. (hsd1503/resnet1d).

Usage example:
    >>> import torch
    >>> from pyhealth.models.resnet1d import ResNet1D
    >>> # 12-channel signal, length 1000 -> 5-D output
    >>> model = ResNet1D(in_channels=12, n_classes=5)
    >>> y = model(torch.randn(2, 12, 1000))
    >>> y.shape
    torch.Size([2, 5])
"""

import torch
from torch import nn

try:
    from pyhealth.datasets import SampleDataset
    from pyhealth.models import BaseModel

    _HAS_PYHEALTH = True
except ImportError:  # backbone still usable without PyHealth installed
    SampleDataset = object  # type: ignore
    BaseModel = nn.Module  # type: ignore
    _HAS_PYHEALTH = False


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


class BasicBlock(nn.Module):
    """ResNet basic residual block for 1D signals.

    Applies two 3x1 convolutions with batch norm and ReLU, then adds a
    residual (identity or 1x1 projection when downsampling / changing
    channel count).

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        downsample: If True, use stride 2 on the first conv and the
            shortcut so the temporal length is halved.

    Examples:
        >>> import torch
        >>> from pyhealth.models.resnet1d import BasicBlock
        >>> block = BasicBlock(in_channels=64, out_channels=64, downsample=False)
        >>> y = block(torch.randn(2, 64, 100))
        >>> y.shape
        torch.Size([2, 64, 100])
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        downsample: bool,
    ) -> None:
        """Initialize the residual block.

        Args:
            in_channels: Number of input channels.
            out_channels: Number of output channels.
            downsample: Whether this block downsamples temporally.
        """
        #to do figure out dropout
        super().__init__()
        if downsample:
            self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=2, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv1d(in_channels, out_channels, 3, stride=1, padding=1, bias=False)

        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(out_channels, out_channels, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)

        if downsample:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=2, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        else:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the residual block.

        Args:
            x: Input tensor of shape ``(batch, in_channels, length)``.

        Returns:
            Output tensor of shape ``(batch, out_channels, length')``,
            where ``length'`` is ``length // 2`` when downsampling.
        """
        identity = x
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        out = self.bn2(x)
        if self.downsample or self.in_channels != self.out_channels:
            out = out + self.shortcut(identity)
        else:
            out = out + identity
        out = self.relu(out)
        return out


class ResNet1D(nn.Module):
    """1D ResNet backbone.

    Stem conv + max-pool, four stages of two :class:`BasicBlock` layers
    each (channel widths 64 → 128 → 256 → 512), adaptive average pool, and
    a final linear layer.

    Args:
        in_channels: Number of input channels (e.g. ECG leads).
        n_classes: Output dimension (num classes, or hidden size if used
            as an encoder).

    Examples:
        >>> import torch
        >>> from pyhealth.models.resnet1d import ResNet1D
        >>> model = ResNet1D(in_channels=12, n_classes=5)
        >>> y = model(torch.randn(2, 12, 1000))
        >>> y.shape
        torch.Size([2, 5])
    """

    def __init__(
        self,
        in_channels: int,
        n_classes: int,
    ) -> None:
        """Initialize the 1D ResNet backbone.

        Args:
            in_channels: Number of input channels.
            n_classes: Size of the final linear projection.
        """
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.conv2_1 = BasicBlock(64, 64, False)
        self.conv2_2 = BasicBlock(64, 64, False)

        self.conv3_1 = BasicBlock(64, 128, True)
        self.conv3_2 = BasicBlock(128, 128, False)

        self.conv4_1 = BasicBlock(128, 256, True)
        self.conv4_2 = BasicBlock(256, 256, False)

        self.conv5_1 = BasicBlock(256, 512, True)
        self.conv5_2 = BasicBlock(512, 512, False)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of 1D sequences.

        Args:
            x: Input tensor of shape ``(batch, in_channels, seq_len)``.

        Returns:
            Tensor of shape ``(batch, n_classes)``.
        """
        x = self.conv1(x)
        x = self.maxpool(x)
        x = self.conv2_1(x)
        x = self.conv2_2(x)
        x = self.conv3_1(x)
        x = self.conv3_2(x)
        x = self.conv4_1(x)
        x = self.conv4_2(x)
        x = self.conv5_1(x)
        x = self.conv5_2(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ---------------------------------------------------------------------------
# PyHealth model stencil
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Smoke test the backbone only (no PyHealth dataset required)
    net = ResNet1D(
        n_classes=5,
        in_channels=12,
    )
    y = net.forward(torch.randn(2, 12, 1000))
    print("ResNet1DModel out:", y.shape)  # (2, 5)
