from typing import Dict, List, Optional, Tuple, Type, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel


class SEBlock1D(nn.Module):
    """1D Squeeze-and-Excitation block for channel-wise recalibration.

    Args:
        channels: Number of input and output channels.
        reduction: Channel reduction ratio for the bottleneck. Default is 16.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid_channels = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1)
        return x * scale


class BasicBlock1D(nn.Module):
    """1D residual basic block used in ResNet-18 and ResNet-34.

    Args:
        in_channels: Number of input channels.
        out_channels: Number of output channels.
        stride: Convolution stride for downsampling. Default is 1.
        downsample: Optional projection layer for skip connection.
        use_se: Whether to apply Squeeze-and-Excitation. Default is False.
    """

    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SEBlock1D(out_channels) if use_se else nn.Identity()
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class Bottleneck1D(nn.Module):
    """1D residual bottleneck block used in ResNet-50 and SE-ResNet-50.

    Args:
        in_channels: Number of input channels.
        out_channels: Base width before 4x expansion.
        stride: Convolution stride for downsampling. Default is 1.
        downsample: Optional projection layer for skip connection.
        use_se: Whether to apply Squeeze-and-Excitation. Default is False.
    """

    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        use_se: bool = False,
    ) -> None:
        super().__init__()
        expanded = out_channels * self.expansion
        self.conv1 = nn.Conv1d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(
            out_channels, expanded, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm1d(expanded)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock1D(expanded) if use_se else nn.Identity()
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


_ARCH_CONFIGS: Dict[
    str, Tuple[Type[Union[BasicBlock1D, Bottleneck1D]], List[int], bool]
] = {
    "resnet18": (BasicBlock1D, [2, 2, 2, 2], False),
    "resnet34": (BasicBlock1D, [3, 4, 6, 3], False),
    "resnet50": (Bottleneck1D, [3, 4, 6, 3], False),
    "se_resnet50": (Bottleneck1D, [3, 4, 6, 3], True),
}


class ECGResNet(BaseModel):
    """1D ResNet / SE-ResNet model for 12-lead ECG classification.

    Paper: Naoki Nonaka and Jun Seita. In-depth Benchmarking of Deep Neural
    Network Architectures for ECG Diagnosis. MLHC 2021.

    This model adapts 2D ResNet and Squeeze-and-Excitation ResNet backbones to
    1D ECG time series and pairs them with the paper's shared prediction head
    (Linear -> ReLU -> BatchNorm1d -> Dropout -> Linear).

    Args:
        dataset: PyHealth SampleDataset instance.
        architecture: Backbone variant. One of ``"resnet18"``, ``"resnet34"``,
            ``"resnet50"``, or ``"se_resnet50"``. Default is ``"resnet18"``.
        in_channels: Number of ECG leads. Default is 12.
        backbone_output_dim: Output dimension of the backbone before the
            prediction head. Default is 256.
        dropout: Dropout probability in the prediction head. Default is 0.5.

    Examples:
        >>> from pyhealth.models import ECGResNet
        >>> model = ECGResNet(dataset=sample_dataset, architecture="resnet18")
    """

    def __init__(
        self,
        dataset: SampleDataset,
        architecture: str = "resnet18",
        in_channels: int = 12,
        backbone_output_dim: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__(dataset=dataset)
        if architecture not in _ARCH_CONFIGS:
            raise ValueError(
                f"Unsupported architecture '{architecture}'. "
                f"Choose from {list(_ARCH_CONFIGS.keys())}."
            )

        self.architecture = architecture
        self.in_channels = in_channels
        self.backbone_output_dim = backbone_output_dim
        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]

        block, layers, use_se = _ARCH_CONFIGS[architecture]
        self._curr_channels = 64

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                64,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False,
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_layer(block, 64, layers[0], 1, use_se)
        self.layer2 = self._make_layer(block, 128, layers[1], 2, use_se)
        self.layer3 = self._make_layer(block, 256, layers[2], 2, use_se)
        self.layer4 = self._make_layer(block, 512, layers[3], 2, use_se)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.backbone_proj = nn.Linear(
            512 * block.expansion, backbone_output_dim
        )

        output_processor = self.dataset.output_processors[self.label_key]
        output_size = (
            output_processor.size()
            if hasattr(output_processor, "size")
            else len(output_processor.label_vocab)
        )
        self.head = nn.Sequential(
            nn.Linear(backbone_output_dim, backbone_output_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(backbone_output_dim),
            nn.Dropout(p=dropout),
            nn.Linear(backbone_output_dim, output_size),
        )

    def _make_layer(
        self,
        block: Type[Union[BasicBlock1D, Bottleneck1D]],
        out_channels: int,
        num_blocks: int,
        stride: int,
        use_se: bool,
    ) -> nn.Sequential:
        downsample = None
        expanded = out_channels * block.expansion
        if stride != 1 or self._curr_channels != expanded:
            downsample = nn.Sequential(
                nn.Conv1d(
                    self._curr_channels,
                    expanded,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(expanded),
            )

        layers: List[nn.Module] = [
            block(
                self._curr_channels,
                out_channels,
                stride=stride,
                downsample=downsample,
                use_se=use_se,
            )
        ]
        self._curr_channels = expanded
        for _ in range(1, num_blocks):
            layers.append(
                block(self._curr_channels, out_channels, use_se=use_se)
            )
        return nn.Sequential(*layers)

    def _prepare_signal(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(0)
        if x.ndim != 3:
            raise ValueError(
                f"Expected 3D ECG tensor (B, C, L), got shape {tuple(x.shape)}."
            )
        if x.shape[1] != self.in_channels and x.shape[2] == self.in_channels:
            x = x.transpose(1, 2)
        return x.float().to(self.device)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract 256-dimensional backbone features from 1D ECG signals."""
        x = self._prepare_signal(x)
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x).flatten(1)
        return self.backbone_proj(x)

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Forward propagation.

        Args:
            **kwargs: Batch dictionary containing the ECG signal tensor under
                ``self.feature_key`` and ground-truth labels under
                ``self.label_key``.

        Returns:
            Dictionary with keys ``"loss"``, ``"y_prob"``, ``"y_true"``, and
            ``"logit"``.
        """
        x = kwargs[self.feature_key]
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)

        features = self.encode(x)
        logits = self.head(features)

        y_true = kwargs[self.label_key]
        if not isinstance(y_true, torch.Tensor):
            y_true = torch.as_tensor(y_true)
        y_true = y_true.to(self.device)

        if self.mode in ("multilabel", "binary"):
            loss = F.binary_cross_entropy_with_logits(logits, y_true.float())
            y_prob = torch.sigmoid(logits)
        elif self.mode == "multiclass":
            loss = F.cross_entropy(logits, y_true.long())
            y_prob = torch.softmax(logits, dim=-1)
        elif self.mode == "regression":
            loss = F.mse_loss(logits, y_true.float())
            y_prob = logits
        else:
            raise ValueError(f"Unsupported mode: {self.mode}")

        return {
            "loss": loss,
            "y_prob": y_prob,
            "y_true": y_true,
            "logit": logits,
        }