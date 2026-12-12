# Author: Sathvik Ganti
# NetID: sgant6
# Paper: In-depth Benchmarking of Deep Neural Network Architectures for ECG Diagnosis
#        (https://proceedings.mlr.press/v149/nonaka21a.html)
# Description: Implements 1D ResNet (18/34/50) and SE-ResNet-50 models with
#              PyHealth's BaseModel interface for 12-lead ECG classification.

from typing import Dict, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel


class _SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid_channels = max(channels // reduction, 1)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid_channels, bias=True),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, _ = x.size()
        scale = self.pool(x).view(b, c)
        scale = self.fc(scale).view(b, c, 1)
        return x * scale


class _BasicBlock1D(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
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
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class _Bottleneck1D(nn.Module):
    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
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
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        return self.relu(out)


class _SEBottleneck1D(nn.Module):
    expansion: int = 4

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        expanded = out_channels * self.expansion
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv3 = nn.Conv1d(
            out_channels, expanded, kernel_size=1, bias=False
        )
        self.bn3 = nn.BatchNorm1d(expanded)
        self.relu = nn.ReLU(inplace=True)
        self.se = _SEBlock1D(expanded)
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


_ARCH_CONFIGS: Dict[str, Tuple[Type[nn.Module], List[int], bool]] = {
    "resnet18": (_BasicBlock1D, [2, 2, 2, 2], False),
    "resnet34": (_BasicBlock1D, [3, 4, 6, 3], False),
    "resnet50": (_Bottleneck1D, [3, 4, 6, 3], False),
    "se_resnet50": (_SEBottleneck1D, [3, 4, 6, 3], True),
}


class ECGResNet(BaseModel):
    """1D ResNet / SE-ResNet model for 12-lead ECG classification.

    Paper: Naoki Nonaka and Jun Seita. In-depth Benchmarking of Deep Neural
    Network Architectures for ECG Diagnosis. MLHC 2021.

    Adapts 2D ResNet and Squeeze-and-Excitation ResNet backbones to 1D ECG
    signals and pairs them with the paper's shared prediction head
    (Linear -> ReLU -> BatchNorm1d -> Dropout -> Linear).

    Args:
        dataset: PyHealth SampleDataset with one ECG feature and one label.
        architecture: Backbone variant. One of ``"resnet18"``, ``"resnet34"``,
            ``"resnet50"``, or ``"se_resnet50"``. Default is ``"resnet18"``.
        in_channels: Number of ECG leads. Default is 12.
        backbone_output_dim: Output dimension of the backbone before the
            prediction head. Default is 256.
        head_hidden_dim: Hidden dimension of the shared prediction head.
            Default is 128.
        dropout: Dropout probability in the prediction head. Default is 0.25.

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
        head_hidden_dim: int = 128,
        dropout: float = 0.25,
    ) -> None:
        super().__init__(dataset=dataset)
        if architecture not in _ARCH_CONFIGS:
            raise ValueError(
                f"Unsupported architecture '{architecture}'. "
                f"Choose from {list(_ARCH_CONFIGS.keys())}."
            )
        if len(self.feature_keys) != 1 or len(self.label_keys) != 1:
            raise ValueError(
                "ECGResNet requires exactly one feature key and one label key, "
                f"got features={self.feature_keys}, labels={self.label_keys}."
            )

        self.architecture = architecture
        self.in_channels = in_channels
        self.backbone_output_dim = backbone_output_dim
        self.head_hidden_dim = head_hidden_dim
        self.dropout = dropout
        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]
        self._output_processor = self.dataset.output_processors[self.label_key]

        block, layers, use_se_stem = _ARCH_CONFIGS[architecture]
        self._curr_channels = 64

        stem_pool = (
            nn.MaxPool1d(kernel_size=3, stride=2, ceil_mode=True)
            if use_se_stem
            else nn.MaxPool1d(kernel_size=3, stride=2, padding=1)
        )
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
            stem_pool,
        )
        self.layer1 = self._make_layer(block, 64, layers[0], 1)
        self.layer2 = self._make_layer(block, 128, layers[1], 2)
        self.layer3 = self._make_layer(block, 256, layers[2], 2)
        self.layer4 = self._make_layer(block, 512, layers[3], 2)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.backbone_proj = nn.Linear(
            512 * block.expansion, backbone_output_dim
        )

        output_size = self._resolve_output_size()
        self.head = nn.Sequential(
            nn.Linear(backbone_output_dim, head_hidden_dim),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(head_hidden_dim),
            nn.Dropout(p=dropout),
            nn.Linear(head_hidden_dim, output_size),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv1d):
                nn.init.kaiming_normal_(
                    module.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(module, nn.BatchNorm1d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _resolve_output_size(self) -> int:
        proc = self._output_processor
        if hasattr(proc, "output_size") and callable(proc.output_size):
            return int(proc.output_size())
        if hasattr(proc, "size") and callable(proc.size):
            return int(proc.size())
        if hasattr(proc, "label_vocab"):
            return len(proc.label_vocab)
        raise ValueError(
            f"Cannot determine output size from processor {type(proc).__name__}."
        )

    def _make_layer(
        self,
        block: Type[nn.Module],
        out_channels: int,
        num_blocks: int,
        stride: int,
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
            )
        ]
        self._curr_channels = expanded
        for _ in range(1, num_blocks):
            layers.append(block(self._curr_channels, out_channels))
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
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} ECG channels, "
                f"got tensor of shape {tuple(x.shape)}."
            )
        return x.float().to(self.device)

    def _compute_probs(self, logits: torch.Tensor) -> torch.Tensor:
        proc = self._output_processor
        if hasattr(proc, "activation") and callable(proc.activation):
            return proc.activation(logits)
        if self.mode in ("multilabel", "binary"):
            return torch.sigmoid(logits)
        if self.mode == "multiclass":
            return torch.softmax(logits, dim=-1)
        if self.mode == "regression":
            return logits
        raise ValueError(f"Unsupported mode: {self.mode}")

    def _compute_loss(
        self, logits: torch.Tensor, y_true: torch.Tensor
    ) -> torch.Tensor:
        proc = self._output_processor
        if hasattr(proc, "loss") and callable(proc.loss):
            return proc.loss(logits, y_true)
        if self.mode in ("multilabel", "binary"):
            return F.binary_cross_entropy_with_logits(logits, y_true.float())
        if self.mode == "multiclass":
            return F.cross_entropy(logits, y_true.long())
        if self.mode == "regression":
            return F.mse_loss(logits, y_true.float())
        raise ValueError(f"Unsupported mode: {self.mode}")

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Extract backbone feature embeddings from 1D ECG signals.

        Args:
            x: ECG tensor of shape ``(B, C, L)``, ``(B, L, C)``, or ``(C, L)``.

        Returns:
            Feature tensor of shape ``(B, backbone_output_dim)``.
        """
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
                ``self.feature_key`` and optionally ground-truth labels under
                ``self.label_key``.

        Returns:
            Dictionary containing ``"logit"`` and ``"y_prob"``, plus ``"loss"``
            and ``"y_true"`` when labels are provided.
        """
        x = kwargs[self.feature_key]
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x)

        features = self.encode(x)
        logits = self.head(features)
        y_prob = self._compute_probs(logits)

        output: Dict[str, torch.Tensor] = {
            "logit": logits,
            "y_prob": y_prob,
        }

        if self.label_key in kwargs and kwargs[self.label_key] is not None:
            y_true = kwargs[self.label_key]
            if not isinstance(y_true, torch.Tensor):
                y_true = torch.as_tensor(y_true)
            y_true = y_true.to(self.device)
            output["loss"] = self._compute_loss(logits, y_true)
            output["y_true"] = y_true

        return output