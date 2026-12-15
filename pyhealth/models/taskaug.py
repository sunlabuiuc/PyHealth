import torch
import torch.nn.functional as F
from torch import nn

from pyhealth.models.base_model import BaseModel


class BasicBlock1D(nn.Module):
    """1D ResNet Basic Block for multi-lead ECG sequence modeling.

    >>> import torch
    >>> from pyhealth.models.taskaug import BasicBlock1D
    >>> block = BasicBlock1D(in_channels=12, out_channels=12, stride=1)
    >>> x = torch.randn(2, 12, 100)
    >>> block(x).shape
    torch.Size([2, 12, 100])
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        # First 1D convolution handles temporal downsampling when stride > 1
        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(out_channels)
        # Second 1D convolution refines local waveform features at target stride=1
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm1d(out_channels)

        # Projection shortcut when channel dimensions or temporal stride changes
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Residual connection preserves temporal waveform structure across blocks
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


def _infer_output_size(dataset, label_key: str, mode: str) -> int:
    """Infer classifier output dimension safely for both multilabel and multiclass tasks."""
    # Prefer label processor vocabulary size when available on the dataset
    processors = getattr(dataset, "output_processors", None) or getattr(
        dataset, "processors", None
    )
    if isinstance(processors, dict) and label_key in processors:
        proc = processors[label_key]
        for attr in ("label_vocab", "vocab", "classes", "id2label"):
            mapping = getattr(proc, attr, None)
            if mapping is not None:
                try:
                    return int(len(mapping))
                except TypeError:
                    pass
        num_classes = getattr(proc, "num_classes", None)
        if isinstance(num_classes, int) and num_classes > 0:
            return num_classes

    # Fallback: inspect first sample label tensor/sequence
    sample_label = dataset[0][label_key]
    if isinstance(sample_label, torch.Tensor):
        if sample_label.ndim == 0:
            # Scalar class index in multiclass mode: infer max index + 1 if possible
            if mode == "multiclass":
                try:
                    max_idx = max(
                        int(
                            item[label_key].item()
                            if isinstance(item[label_key], torch.Tensor)
                            else item[label_key]
                        )
                        for item in dataset
                    )
                    return max(2, max_idx + 1)
                except (TypeError, ValueError, KeyError, IndexError):
                    return 2
            return 1
        return int(sample_label.shape[-1])

    if isinstance(sample_label, (list, tuple)):
        return max(1, len(sample_label))

    return 1


class TaskAug(BaseModel):
    """TaskAug model for ECG classification with learnable data augmentation.

    Paper: Raghu et al. (2022). Data Augmentation for Electrocardiograms.

    Integrates a 1D ResNet-18 backbone with a learnable, stage-wise augmentation
    policy over 1D ECG signals using operation probabilities (`operation_probs`)
    and class-conditioned augmentation strength parameters (`mu_0`, `mu_1`).

    >>> import torch
    >>> from pyhealth.models import TaskAug
    >>> class _Samples(list):
    ...     input_schema = {"signal": "tensor"}
    ...     output_schema = {"labels": "multilabel"}
    >>> samples = _Samples([
    ...     {"signal": torch.randn(12, 200), "labels": torch.tensor([1.0, 0.0, 0.0])},
    ...     {"signal": torch.randn(12, 200), "labels": torch.tensor([0.0, 1.0, 0.0])},
    ... ])
    >>> model = TaskAug(
    ...     dataset=samples,
    ...     feature_keys=["signal"],
    ...     label_key="labels",
    ...     mode="multilabel",
    ...     num_stages=2,
    ... )
    >>> out = model(
    ...     signal=torch.randn(2, 12, 200),
    ...     labels=torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    ... )
    >>> out["y_prob"].shape
    torch.Size([2, 3])
    """

    def __init__(
        self,
        dataset,
        feature_keys: list[str],
        label_key: str,
        mode: str = "multilabel",
        num_stages: int = 2,
        **kwargs,
    ):
        # Avoid passing conflicting kwargs into BaseModel if BaseModel restricts them
        super().__init__(dataset=dataset)

        # Store local attributes separately so read-only BaseModel properties never collide
        self.model_feature_keys = feature_keys
        self.model_label_key = label_key
        self.model_mode = mode
        self.num_stages = max(1, int(num_stages))
        self.num_operations = 5

        # Learnable per-stage operation logits/probabilities and class-specific strengths
        self.operation_probs = nn.ParameterList(
            [
                nn.Parameter(
                    torch.ones(self.num_operations, dtype=torch.float32)
                    / self.num_operations
                )
                for _ in range(self.num_stages)
            ]
        )
        self.mu_0 = nn.ParameterList(
            [
                nn.Parameter(
                    torch.full((self.num_operations,), 0.1, dtype=torch.float32)
                )
                for _ in range(self.num_stages)
            ]
        )
        self.mu_1 = nn.ParameterList(
            [
                nn.Parameter(
                    torch.full((self.num_operations,), 0.1, dtype=torch.float32)
                )
                for _ in range(self.num_stages)
            ]
        )

        # 1D ResNet-18 style encoder for 12-lead ECG waveforms (batch, 12, length)
        self.in_channels = 64
        self.conv1 = nn.Conv1d(
            12, 64, kernel_size=15, stride=2, padding=7, bias=False
        )
        self.bn1 = nn.BatchNorm1d(64)

        self.layer1 = self._make_layer(64, 2, stride=1)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)

        self.adaptive_pool = nn.AdaptiveAvgPool1d(1)

        # Dynamically size the classification head from label vocabulary or label shape
        output_size = _infer_output_size(dataset, label_key, mode)
        self.fc = nn.Linear(512, output_size)

    def _make_layer(
        self, out_channels: int, num_blocks: int, stride: int
    ) -> nn.Sequential:
        # Build a ResNet stage where only the first block uses the stage stride
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(BasicBlock1D(self.in_channels, out_channels, s))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def _compute_sample_strengths(
        self,
        stage_idx: int,
        y: torch.Tensor | None,
        batch_size: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Compute differentiable per-sample augmentation strengths from mu_0 and mu_1."""
        mu0 = torch.sigmoid(self.mu_0[stage_idx]).to(device) * 0.25
        mu1 = torch.sigmoid(self.mu_1[stage_idx]).to(device) * 0.25

        if y is None:
            base_strength = 0.5 * (mu0 + mu1)
            return base_strength.unsqueeze(0).expand(batch_size, self.num_operations)

        # Derive positive-label weighting per sample across multilabel or multiclass targets
        if y.ndim >= 2:
            pos_weight = y.float().clamp(0.0, 1.0).mean(dim=-1, keepdim=True)
        else:
            pos_weight = (y > 0).float().unsqueeze(-1)

        return (1.0 - pos_weight) * mu0.unsqueeze(0) + pos_weight * mu1.unsqueeze(0)

    def apply_augmentations(
        self, x: torch.Tensor, y: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Applies differentiable multi-stage 1D ECG augmentations during training."""
        if not self.training:
            return x

        aug_x = x.float()
        batch_size, _, seq_len = aug_x.shape

        # Apply each configured TaskAug stage sequentially so num_stages affects training
        for stage_idx in range(self.num_stages):
            probs = torch.softmax(self.operation_probs[stage_idx], dim=-1)
            strengths = self._compute_sample_strengths(
                stage_idx=stage_idx,
                y=y,
                batch_size=batch_size,
                device=aug_x.device,
            )

            # Operation 0: smooth amplitude scaling
            op0 = aug_x * (1.0 + strengths[:, 0].view(batch_size, 1, 1) * 0.2)

            # Operation 1: additive Gaussian waveform noise
            noise = torch.randn_like(aug_x) * (
                strengths[:, 1].view(batch_size, 1, 1) * 0.1
            )
            op1 = aug_x + noise

            # Operation 2: low-frequency baseline wander offset
            t = torch.linspace(
                0.0, 2.0 * torch.pi, steps=seq_len, device=aug_x.device
            ).view(1, 1, seq_len)
            wander = torch.sin(t) * (strengths[:, 2].view(batch_size, 1, 1) * 0.1)
            op2 = aug_x + wander

            # Operation 3: smooth temporal mask using a centered sigmoid window
            center = 0.5 * (seq_len - 1)
            width = max(1.0, seq_len * 0.1)
            idx = torch.arange(seq_len, device=aug_x.device, dtype=aug_x.dtype).view(
                1, 1, seq_len
            )
            mask = 1.0 - 0.5 * torch.exp(-(((idx - center) / width) ** 2))
            op3 = aug_x * (
                1.0
                - strengths[:, 3].view(batch_size, 1, 1)
                + strengths[:, 3].view(batch_size, 1, 1) * mask
            )

            # Operation 4: channel-wise local smoothing via 1D average pooling
            kernel = min(5, max(1, seq_len))
            pad = kernel // 2
            smoothed = F.avg_pool1d(
                F.pad(aug_x, (pad, pad), mode="replicate"),
                kernel_size=kernel,
                stride=1,
            )[:, :, :seq_len]
            alpha = strengths[:, 4].view(batch_size, 1, 1).clamp(0.0, 1.0)
            op4 = (1.0 - alpha) * aug_x + alpha * smoothed

            ops = torch.stack([op0, op1, op2, op3, op4], dim=1)
            stage_out = (ops * probs.view(1, self.num_operations, 1, 1)).sum(dim=1)
            aug_x = 0.5 * aug_x + 0.5 * stage_out

        return aug_x

    def compute_loss(
        self, logits: torch.Tensor, y: torch.Tensor
    ) -> torch.Tensor:
        """Computes classification loss for multilabel or multiclass targets."""
        if self.model_mode == "multilabel":
            return F.binary_cross_entropy_with_logits(logits, y.float())
        return F.cross_entropy(logits, y.long())

    def forward(self, **kwargs) -> dict[str, torch.Tensor | None]:
        """Forward pass for TaskAug ECG classification."""
        x = kwargs[self.model_feature_keys[0]]

        # Stack list-of-tensor batches into a single batch tensor
        if isinstance(x, list):
            x = torch.stack(x)
        x = x.float()

        y = kwargs.get(self.model_label_key, None)
        if isinstance(y, list):
            y = torch.stack(y)

        # Apply learnable stage-wise augmentations only during training
        if self.training:
            x = self.apply_augmentations(x, y)

        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        # Global average pooling over the time axis before classification head
        out = self.adaptive_pool(out).squeeze(-1)
        logits = self.fc(out)

        loss = None
        if y is not None:
            loss = self.compute_loss(logits, y)

        y_prob = (
            torch.sigmoid(logits)
            if self.model_mode == "multilabel"
            else torch.softmax(logits, dim=-1)
        )

        return {
            "loss": loss,
            "y_prob": y_prob,
            "y_true": y,
        }