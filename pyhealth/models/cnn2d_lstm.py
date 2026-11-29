
"""CNN2D-LSTM model for EEG seizure detection."""

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel


class CNN2DEncoder(nn.Module):
    """CNN encoder for multichannel EEG signals.

    Examples:
        >>> encoder = CNN2DEncoder(dropout=0.1)
        >>> x = torch.randn(2, 18, 800)
        >>> output = encoder(x)
        >>> output.shape[0]
        2
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()

        self.conv1 = nn.Sequential(
            nn.Conv2d(
                1,
                64,
                kernel_size=(1, 51),
                stride=(1, 4),
                padding=(0, 25),
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.MaxPool2d(
                kernel_size=(1, 4),
                stride=(1, 4),
            ),
        )

        self.conv2 = nn.Sequential(
            nn.Conv2d(
                64,
                128,
                kernel_size=(1, 21),
                stride=(1, 2),
                padding=(0, 10),
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.conv3 = nn.Sequential(
            nn.Conv2d(
                128,
                256,
                kernel_size=(1, 9),
                stride=(1, 2),
                padding=(0, 4),
            ),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode EEG windows.

        Args:
            x: EEG tensor of shape
                ``[batch, channels, samples]``.

        Returns:
            Encoded EEG features.
        """
        x = x.unsqueeze(1)

        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        return x


class CNN2DLSTM(BaseModel):
    """CNN2D-LSTM model for EEG classification.

    This model applies a three-block 2D convolutional encoder
    followed by an LSTM for temporal feature modeling.

    Args:
        dataset: PyHealth SampleDataset.
        hidden_dim: LSTM hidden dimension.
        num_layers: Number of LSTM layers.
        dropout: Dropout probability.

    Examples:
        >>> model = CNN2DLSTM(
        ...     dataset=dataset,
        ...     hidden_dim=512,
        ...     num_layers=2,
        ...     dropout=0.1,
        ... )
    """

    def __init__(
        self,
        dataset: SampleDataset,
        hidden_dim: int = 512,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__(dataset=dataset)

        assert len(self.feature_keys) == 1, (
            "CNN2DLSTM currently supports exactly one input feature."
        )

        assert len(self.label_keys) == 1, (
            "CNN2DLSTM currently supports exactly one label."
        )

        self.feature_key = self.feature_keys[0]
        self.label_key = self.label_keys[0]

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout

        self.encoder = CNN2DEncoder(
            dropout=dropout
        )

        self.pool = nn.AdaptiveAvgPool2d(
            (1, None)
        )

        self.lstm = nn.LSTM(
            input_size=256,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=(
                dropout
                if num_layers > 1
                else 0.0
            ),
        )

        self.dropout = nn.Dropout(
            dropout
        )

        output_size = (
            self.label_processor.output_size()
        )

        self.classifier = nn.Linear(
            hidden_dim,
            output_size,
        )

    def forward(
        self,
        **kwargs,
    ) -> dict[str, torch.Tensor]:
        """Forward propagation."""

        x = kwargs[self.feature_key]

        if not isinstance(
            x,
            torch.Tensor,
        ):
            x = torch.as_tensor(x)

        x = x.float().to(self.device)

        # CNN feature extraction
        x = self.encoder(x)

        # Average across EEG channels while
        # retaining temporal dimension
        x = self.pool(x)

        # [batch, 256, 1, time]
        # -> [batch, time, 256]
        x = x.squeeze(2).transpose(1, 2)

        # Temporal modeling
        x, _ = self.lstm(x)

        # Final LSTM time step
        embedding = x[:, -1, :]

        embedding = self.dropout(
            embedding
        )

        logits = self.classifier(
            embedding
        )

        y_prob = (
            self.label_processor.activation(
                logits
            )
        )

        results = {
            "y_prob": y_prob,
            "logit": logits,
        }

        if self.label_key in kwargs:
            y_true = kwargs[
                self.label_key
            ].to(self.device)

            loss = (
                self.label_processor.loss(
                    logits,
                    y_true,
                )
            )

            results["loss"] = loss
            results["y_true"] = y_true

        if kwargs.get(
            "embed",
            False,
        ):
            results["embed"] = embedding

        return results
