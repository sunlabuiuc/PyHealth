"""Wear-aware GRU for MotionAge's 60-month mortality model.

Reference: MotionAge: A Deep Learning Framework for Biological Age Prediction
from Wearable Activity (https://github.com/jackie-jiaqi-yin/MotionAge).
"""

from math import isfinite
from typing import Any

import torch
from torch import nn

from pyhealth.datasets import SampleDataset

from .base_model import BaseModel


class MotionAgeRiskModel(BaseModel):
    """Predict a mortality logit from one fixed-length activity window.

    The GRU sees the full time grid, including non-wear positions. The wear
    mask applies only to temporal pooling, not to sequence length or padding.

    Args:
        dataset: Processed activity windows with the required wearable inputs
            and a single binary ``mortality_60m`` label.
        intensity_mean: Mean intensity of valid epochs in training windows.
        intensity_std: Standard deviation of those epochs (use 1 if constant).
        positive_weight: Ratio of negative to positive training windows.
        hidden_size: Width of each GRU layer.
        dropout: Dropout probability between GRU layers and before the output.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MotionAgeRiskModel
        >>> from pyhealth.tasks import NHANES60MonthMortality
        >>> task = NHANES60MonthMortality(seq_len=3)
        >>> samples = [
        ...     {
        ...         "patient_id": "example",
        ...         "intensity": [1., 0., 5.],
        ...         "hour": [0, 0, 0],
        ...         "day": [0, 0, 0],
        ...         "wear_mask": [True, False, True],
        ...         "mortality_60m": 1
        ...     }
        ... ]
        >>> samples.append(dict(samples[0], patient_id="control", mortality_60m=0))
        >>> dataset = create_sample_dataset(
        ...     samples, task.input_schema, task.output_schema
        ... )
        >>> model = MotionAgeRiskModel(dataset, 2., 1., 1., hidden_size=4)
        >>> loader = get_dataloader(dataset, batch_size=1)
        >>> out = model(**next(iter(loader)))
        >>> out["y_prob"].shape
        torch.Size([1, 1])
    """

    intensity_mean: torch.Tensor
    intensity_std: torch.Tensor
    positive_weight: torch.Tensor

    def __init__(
        self,
        dataset: SampleDataset,
        *,
        intensity_mean: float,
        intensity_std: float,
        positive_weight: float,
        hidden_size: int = 64,
        dropout: float = 0.117,
    ) -> None:
        super().__init__(dataset)

        if not isfinite(intensity_mean):
            raise ValueError("Intensity mean must be finite")
        if not isfinite(intensity_std) or intensity_std <= 0:
            raise ValueError("Intensity std must be finite and positive")
        if not isfinite(positive_weight) or positive_weight <= 0:
            raise ValueError("Positive weight must be finite and positive")
        missing_keys = {"intensity", "hour", "day", "wear_mask"}.difference(
            self.feature_keys
        )
        if missing_keys:
            raise ValueError(
                f"MotionAgeRiskModel is missing required input keys: "
                f"{', '.join(sorted(missing_keys))}"
            )
        if self.label_keys != ["mortality_60m"] or self.mode != "binary":
            raise ValueError("MotionAgeRiskModel requires a binary mortality_60m label")

        self.register_buffer("intensity_mean", torch.tensor(float(intensity_mean)))
        self.register_buffer("intensity_std", torch.tensor(float(intensity_std)))
        self.register_buffer("positive_weight", torch.tensor(float(positive_weight)))
        self.hour_embedding = nn.Embedding(24, 8)
        self.day_embedding = nn.Embedding(7, 2)
        self.encoder = nn.GRU(
            input_size=11,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))

    def forward(self, **batch: Any) -> dict[str, torch.Tensor]:
        """Predict mortality for a dataloader batch of fixed-length windows.

        Args:
            **batch: ``intensity``, ``hour``, ``day`` and boolean ``wear_mask``
                tensors of shape (batch, time), and optionally ``mortality_60m``.
                Other fields are ignored.

        Returns:
            ``logit`` and ``y_prob`` of shape (batch, 1), plus scalar ``loss``
            and ``y_true`` when the target is supplied.
        """

        intensity: torch.Tensor = (
            batch["intensity"].to(self.device) - self.intensity_mean
        ) / (self.intensity_std)
        features = torch.cat(
            [
                intensity.unsqueeze(-1),
                self.hour_embedding(batch["hour"].to(self.device)),
                self.day_embedding(batch["day"].to(self.device)),
            ],
            dim=-1,
        )
        states, _ = self.encoder(features)
        mask = batch["wear_mask"].to(self.device).unsqueeze(-1)
        pooled = states.masked_fill(~mask, 0).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        logit = self.head(pooled)
        result: dict[str, torch.Tensor] = {
            "logit": logit,
            "y_prob": self.label_processor.activation(logit),
        }

        if "mortality_60m" in batch:
            target: torch.Tensor = (
                batch["mortality_60m"].to(self.device).reshape_as(logit)
            )
            result["loss"] = self.label_processor.loss(
                logit, target, pos_weight=self.positive_weight
            )
            result["y_true"] = target
        return result
