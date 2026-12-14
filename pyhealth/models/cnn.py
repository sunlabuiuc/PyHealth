# Author: Yongda Fan
# NetID: yongdaf2
# Description: CNN model implementation for PyHealth 2.0

from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models import BaseModel

from pyhealth.models.embedding import EmbeddingModel
from pyhealth.models.utils import unpack_feature
from pyhealth.processors import (
    DenseSeriesProcessor,
    DenseStaticProcessor,
    ImageProcessor,
    MultiHotProcessor,
    SequenceProcessor,
    StageNetProcessor,
    StageNetTensorProcessor,
    TensorProcessor,
    TimeseriesProcessor,
)


class CNNBlock(nn.Module):
    """Convolutional neural network block.

    This block wraps the PyTorch convolutional neural network layer with batch
    normalization and residual connection. It is used in the CNN layer.

    Args:
        in_channels: number of input channels.
        out_channels: number of output channels.
        spatial_dim: number of spatial dimensions of the input (1, 2 or 3).

    Example:
        >>> import torch
        >>> from pyhealth.models.cnn import CNNBlock
        >>> block = CNNBlock(4, 8, spatial_dim=1)
        >>> block(torch.randn(1, 4, 1)).shape
        torch.Size([1, 8, 1])
    """

    def __init__(self, in_channels: int, out_channels: int, spatial_dim: int):
        super(CNNBlock, self).__init__()
        if spatial_dim not in (1, 2, 3):
            raise ValueError(f"Unsupported spatial dimension: {spatial_dim}")

        conv_cls = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[spatial_dim]
        bn_cls = {1: nn.BatchNorm1d, 2: nn.BatchNorm2d, 3: nn.BatchNorm3d}[spatial_dim]

        self.conv1 = nn.Sequential(
            # stride=1 by default
            conv_cls(in_channels, out_channels, kernel_size=3, padding=1),
            bn_cls(out_channels),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            # stride=1 by default
            conv_cls(out_channels, out_channels, kernel_size=3, padding=1),
            bn_cls(out_channels),
        )
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                # stride=1, padding=0 by default
                conv_cls(in_channels, out_channels, kernel_size=1),
                bn_cls(out_channels),
            )
        self.relu = nn.ReLU()

    @staticmethod
    def _apply_layers(layers: nn.Sequential, x: torch.Tensor) -> torch.Tensor:
        for layer in layers:
            if (
                isinstance(layer, nn.BatchNorm1d)
                and layer.training
                and x.size(0) * x.size(2) == 1
            ):
                # Use running statistics without changing the layer's mode.
                x = nn.functional.batch_norm(
                    x, layer.running_mean, layer.running_var,
                    layer.weight, layer.bias, training=False, eps=layer.eps,
                )
            else:
                x = layer(x)
        return x

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Forward propagation.

        Args:
            x: input tensor of shape [batch size, in_channels, *].
            mask: optional ``[batch size, 1, *]`` tensor, 1 for real positions
                and 0 for padding. Padded positions are zeroed before each
                convolution, so they act like the convolution's own zero
                padding and a sample's output does not depend on the padding
                its batch adds.

        Returns:
            output tensor of shape [batch size, out_channels, *].
        """
        residual = x
        out = self._apply_layers(self.conv1, x)
        if mask is not None:
            out = out * mask
        out = self._apply_layers(self.conv2, out)
        if self.downsample is not None:
            residual = self._apply_layers(self.downsample, x)
        out += residual
        out = self.relu(out)
        if mask is not None:
            out = out * mask
        return out


class CNNLayer(nn.Module):
    """Convolutional neural network layer.

    This layer stacks multiple CNN blocks and applies adaptive average pooling
    at the end. It expects the input tensor to be in channels-first format.

    Args:
        input_size: number of input channels.
        hidden_size: hidden feature size.
        num_layers: number of convolutional layers. Default is 1.
        spatial_dim: spatial dimensionality (1, 2, or 3).

    Examples:
        >>> import torch
        >>> from pyhealth.models.cnn import CNNLayer
        >>> layer = CNNLayer(input_size=4, hidden_size=8).eval()
        >>> x = torch.randn(2, 4, 6)
        >>> outputs, pooled = layer(x)
        >>> tuple(outputs.shape), tuple(pooled.shape)
        ((2, 8, 6), (2, 8))

        With a mask, padded positions are left out, so a series padded to a
        longer length pools to the same vector:

        >>> padded = torch.cat([x, torch.zeros(2, 4, 3)], dim=2)
        >>> mask = torch.cat([torch.ones(2, 6), torch.zeros(2, 3)], dim=1)
        >>> torch.allclose(layer(padded, mask)[1], pooled, atol=1e-5)
        True
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        num_layers: int = 1,
        spatial_dim: int = 1,
    ):
        super(CNNLayer, self).__init__()
        if spatial_dim not in (1, 2, 3):
            raise ValueError(f"Unsupported spatial dimension: {spatial_dim}")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.spatial_dim = spatial_dim

        self.cnn = nn.ModuleList()
        in_channels = input_size
        for _ in range(num_layers):
            self.cnn.append(CNNBlock(in_channels, hidden_size, spatial_dim))
            in_channels = hidden_size

        pool_cls = {
            1: nn.AdaptiveAvgPool1d,
            2: nn.AdaptiveAvgPool2d,
            3: nn.AdaptiveAvgPool3d,
        }[spatial_dim]
        self.pooling = pool_cls(1)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Forward propagation.

        Args:
            x: a tensor of shape [batch size, input channels, *spatial_dims].
            mask: optional ``[batch size, *spatial_dims]`` tensor, 1 for real
                positions and 0 for padding. Padding is then left out of every
                convolution and of the average pooling.

        Returns:
            outputs: a tensor of shape [batch size, hidden size, *spatial_dims].
            pooled_outputs: a tensor of shape [batch size, hidden size], containing
                the pooled output features.
        """
        if mask is not None:
            mask = mask.to(device=x.device, dtype=x.dtype).unsqueeze(1)
            x = x * mask
        for block in self.cnn:
            x = block(x, mask)

        if mask is None:
            pooled_outputs = self.pooling(x).reshape(x.size(0), -1)
        else:
            # Mean over the real positions only.
            dims = tuple(range(2, x.dim()))
            count = mask.sum(dim=dims).clamp(min=1.0)
            pooled_outputs = (x * mask).sum(dim=dims) / count

        outputs = x
        return outputs, pooled_outputs


class CNN(BaseModel):
    """Convolutional neural network model for PyHealth 2.0 datasets.

    Each feature is embedded independently, processed by a dedicated
    :class:`CNNLayer`, and the pooled representations are concatenated for the
    final prediction head. The model works with sequence-style processors such as
    ``SequenceProcessor``, ``TimeseriesProcessor``, ``TensorProcessor``, and
    nested categorical inputs produced by ``StageNetProcessor``.

    Args:
        dataset (SampleDataset): Dataset with fitted input and output processors.
        embedding_dim (int): Size of the intermediate embedding space.
        hidden_dim (int): Number of channels produced by each CNN block.
        num_layers (int): Number of convolutional blocks per feature.
        **kwargs: Additional keyword arguments forwarded to :class:`CNNLayer`.

    Example:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> samples = [
        ...     {
        ...         "patient_id": "p0",
        ...         "visit_id": "v0",
        ...         "conditions": ["A05B", "A05C", "A06A"],
        ...         "labs": [[1.0, 2.5], [3.0, 4.0]],
        ...         "label": 1,
        ...     },
        ...     {
        ...         "patient_id": "p0",
        ...         "visit_id": "v1",
        ...         "conditions": ["A05B"],
        ...         "labs": [[0.5, 1.0]],
        ...         "label": 0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"conditions": "sequence", "labs": "tensor"},
        ...     output_schema={"label": "binary"},
        ...     dataset_name="toy",
        ... )
        >>> model = CNN(dataset)
    """

    accepted_views = ("dense",)

    def __init__(
        self,
        dataset: SampleDataset,
        embedding_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 1,
        **kwargs,
    ):
        super(CNN, self).__init__(dataset=dataset)
        self.embedding_dim = embedding_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        if "input_size" in kwargs:
            raise ValueError("input_size is determined by embedding_dim")
        if "hidden_size" in kwargs:
            raise ValueError("hidden_size is determined by hidden_dim")

        assert len(self.label_keys) == 1, "Only one label key is supported"
        self.label_key = self.label_keys[0]

        self.embedding_model = EmbeddingModel(dataset, embedding_dim)

        self.feature_conv_dims = {}
        self.cnn = nn.ModuleDict()
        for feature_key in self.feature_keys:
            processor = self.dataset.input_processors.get(feature_key)
            spatial_dim = self._determine_spatial_dim(processor)
            self.feature_conv_dims[feature_key] = spatial_dim
            input_channels = self._determine_input_channels(feature_key, spatial_dim)
            self.cnn[feature_key] = CNNLayer(
                input_size=input_channels,
                hidden_size=hidden_dim,
                num_layers=num_layers,
                spatial_dim=spatial_dim,
                **kwargs,
            )

        output_size = self.label_processor.output_size()
        self.fc = nn.Linear(len(self.feature_keys) * self.hidden_dim, output_size)

    @staticmethod
    def _extract_feature_tensor(feature):
        if isinstance(feature, tuple) and len(feature) == 2:
            return feature[1]
        return feature

    @staticmethod
    def _ensure_tensor(value: Any) -> torch.Tensor:
        if isinstance(value, torch.Tensor):
            return value
        return torch.as_tensor(value)

    def _determine_spatial_dim(self, processor) -> int:
        if isinstance(
            processor,
            (
                SequenceProcessor,
                StageNetProcessor,
                StageNetTensorProcessor,
                TensorProcessor,
                TimeseriesProcessor,
                MultiHotProcessor,
                DenseSeriesProcessor,
                DenseStaticProcessor,
            ),
        ):
            return 1
        if isinstance(processor, ImageProcessor):
            return 2
        raise ValueError(
            f"Unsupported processor type for feature convolution: {type(processor).__name__}"
        )

    def _determine_input_channels(self, feature_key: str, spatial_dim: int) -> int:
        if spatial_dim == 1:
            return self.embedding_dim

        # For ImageProcessor, derive channel count from the configured mode so
        # we don't rely on whichever sample happens to come first (which may be
        # grayscale even when most images are RGB).
        processor = self.dataset.input_processors.get(feature_key)
        if isinstance(processor, ImageProcessor):
            _mode_channels = {
                "L": 1, "P": 1, "I": 1, "F": 1,
                "RGB": 3, "YCbCr": 3, "LAB": 3, "HSV": 3,
                "RGBA": 4, "CMYK": 4,
            }
            if processor.mode is not None:
                return _mode_channels.get(processor.mode, 3)
            # mode=None: scan dataset and take the maximum channel count seen
            # so that a single grayscale sample doesn't under-count.
            max_channels = 0
            min_dim = spatial_dim + 1
            for sample in self.dataset:
                if feature_key not in sample:
                    continue
                feature = self._extract_feature_tensor(sample[feature_key])
                if feature is None:
                    continue
                tensor = self._ensure_tensor(feature)
                if tensor.dim() < min_dim:
                    continue
                max_channels = max(max_channels, tensor.shape[0])
                if max_channels >= 3:
                    break  # RGB is the common maximum; no need to scan further
            if max_channels > 0:
                return max_channels
            raise ValueError(
                f"Unable to infer input channels for feature '{feature_key}'."
            )

        min_dim = spatial_dim + 1
        for sample in self.dataset:
            if feature_key not in sample:
                continue
            feature = self._extract_feature_tensor(sample[feature_key])
            if feature is None:
                continue
            tensor = self._ensure_tensor(feature)
            if tensor.dim() < min_dim:
                continue
            return tensor.shape[0]

        raise ValueError(
            f"Unable to infer input channels for feature '{feature_key}' with spatial dimension {spatial_dim}."
        )

    def forward(self, **kwargs) -> Dict[str, torch.Tensor]:
        """Forward propagation."""
        patient_emb = []

        embed_inputs, step_masks = {}, {}
        for feature_key in self.feature_keys:
            embed_inputs[feature_key], step_masks[feature_key] = unpack_feature(
                self.dataset.input_processors[feature_key], kwargs[feature_key]
            )
        embedded = self.embedding_model(embed_inputs)

        for feature_key in self.feature_keys:
            x = embedded[feature_key]
            if not isinstance(x, torch.Tensor):
                x = torch.tensor(x, device=self.device)
            else:
                x = x.to(self.device)

            spatial_dim = self.feature_conv_dims[feature_key]
            # Treat spatial_dim==1 features (which embed to [batch, embedding_dim]
            # with no sequence axis) as a length-1 sequence so the 1D CNN can run on them.
            if spatial_dim == 1 and x.dim() == 2:
                x = x.unsqueeze(1)
            expected_dims = {1: 3, 2: 4, 3: 5}[spatial_dim]
            if x.dim() != expected_dims:
                raise ValueError(
                    f"Expected {expected_dims}-D tensor for feature {feature_key}, got shape {x.shape}"
                )
            if spatial_dim == 1:
                x = x.permute(0, 2, 1)

            x = x.float()
            # The processor's step mask (dense series), so padded steps, which
            # embed to the layer's bias, are left out.
            mask = step_masks[feature_key]
            if mask is not None and tuple(mask.shape) != (x.size(0), x.size(-1)):
                mask = None
            if spatial_dim != 1:
                mask = None
            _, pooled = self.cnn[feature_key](x, mask)
            patient_emb.append(pooled)

        patient_emb = torch.cat(patient_emb, dim=1)
        logits = self.fc(patient_emb)

        y_prob = self.label_processor.activation(logits)
        results = {"y_prob": y_prob, "logit": logits}
        # The label is optional, so the model can predict without it.
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            results["loss"] = self.label_processor.loss(logits, y_true)
            results["y_true"] = y_true
        if kwargs.get("embed", False):
            results["embed"] = patient_emb
        return results


if __name__ == "__main__":
    from pyhealth.datasets import create_sample_dataset
    from pyhealth.datasets import get_dataloader

    samples = [
        {
            "patient_id": "patient-0",
            "visit_id": "visit-0",
            "conditions": ["A05B", "A05C", "A06A"],
            "labs": [[1.0, 2.5], [3.0, 4.0]],
            "label": 1,
        },
        {
            "patient_id": "patient-0",
            "visit_id": "visit-1",
            "conditions": ["A05B"],
            "labs": [[0.5, 1.0]],
            "label": 0,
        },
    ]

    input_schema = {"conditions": "sequence", "labs": "tensor"}
    output_schema = {"label": "binary"}
    dataset = create_sample_dataset(
        samples=samples,
        input_schema=input_schema,  # type: ignore[arg-type]
        output_schema=output_schema,  # type: ignore[arg-type]
        dataset_name="test",
    )

    train_loader = get_dataloader(dataset, batch_size=2, shuffle=True)

    model = CNN(dataset=dataset)

    data_batch = next(iter(train_loader))

    ret = model(**data_batch)
    print(ret)

    ret["loss"].backward()
