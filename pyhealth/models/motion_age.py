"""Wear-aware GRU for MotionAge's 60-month mortality model.

Paper: MotionAge: A Deep Learning Framework for Biological Age Prediction
from Wearable Activity (https://openreview.net/pdf?id=xGw1o9acWa).
Reference code: https://github.com/jackie-jiaqi-yin/MotionAge
"""

from typing import Any

import torch
from torch import nn

from pyhealth.datasets import SampleDataset
from pyhealth.processors import TensorProcessor

from .base_model import BaseModel


class MotionAgeRiskModel(BaseModel):
    """Predict a mortality logit from one fixed-length activity window.

    The GRU sees the full time grid, including non-wear positions. The wear
    mask applies only to temporal pooling, not to sequence length or padding.
    The dataset schema selects the wearable-only (F), wearable + age (FA),
    or wearable + routine covariates (FRC) model. When participant-level
    baseline covariates are present, a multilayer perceptron encodes them
    separately. The model then combines the encoding with the pooled wearable
    representation.

    Args:
        dataset: Processed activity windows with the required wearable inputs
            and a single binary ``mortality_60m`` label. Use the input schema
            from ``NHANES60MonthMortality`` to prepare any baseline covariates.
        hidden_size: Width of each GRU layer.
        dropout: Dropout probability between GRU layers and in the prediction head
            and optional covariate encoder.

    Raises:
        ValueError: If the dataset lacks the required inputs or binary label,
            or has an invalid baseline covariate schema.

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
        >>> model = MotionAgeRiskModel(dataset, hidden_size=4)
        >>> loader = get_dataloader(dataset, batch_size=1)
        >>> out = model(**next(iter(loader)))
        >>> out["y_prob"].shape
        torch.Size([1, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        *,
        hidden_size: int = 64,
        dropout: float = 0.117,
    ) -> None:
        super().__init__(dataset)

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

        self.hour_embedding = nn.Embedding(24, 8)
        self.day_embedding = nn.Embedding(7, 2)
        self.encoder = nn.GRU(
            input_size=11,
            hidden_size=hidden_size,
            num_layers=2,
            batch_first=True,
            dropout=dropout,
        )
        self.covariate_encoder: nn.Sequential | None = None
        self.category_embeddings = nn.ModuleList()

        numeric = dataset.input_processors.get("baseline_numeric")
        categorical = dataset.input_processors.get("baseline_categorical")
        if categorical is not None:
            if not isinstance(categorical, TensorProcessor):
                raise ValueError("baseline_categorical requires a TensorProcessor")
            if numeric is None or categorical.size() != 2:
                raise ValueError(
                    "baseline_categorical requires baseline_numeric and two codes: "
                    "sex and income"
                )
            # NHANES codes: sex 1–2 and income 1–13, 0 for missing values
            self.category_embeddings.extend([nn.Embedding(3, 4), nn.Embedding(14, 4)])

        if numeric is None:
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_size, 1))
        else:
            if not isinstance(numeric, TensorProcessor):
                raise ValueError("baseline_numeric requires a TensorProcessor")
            numeric_width = numeric.size()
            if numeric_width is None or numeric_width < 1:
                raise ValueError(
                    "baseline_numeric requires a fitted numeric feature width"
                )
            covariate_width = numeric_width + 4 * len(self.category_embeddings)
            self.covariate_encoder = nn.Sequential(
                nn.Linear(covariate_width, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 32),
            )
            self.head = nn.Sequential(
                nn.Linear(hidden_size + 32, 64),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(64, 1),
            )

    def forward(self, **batch: Any) -> dict[str, torch.Tensor]:
        """Predict mortality for a dataloader batch of fixed-length windows.

        Args:
            **batch: ``intensity``, ``hour``, ``day`` and boolean ``wear_mask``
                tensors of shape (batch, time), and optionally ``mortality_60m``.
                For age or routine mode, include processed ``baseline_numeric``.
                Routine mode also requires ``baseline_categorical`` (sex, income).
                Metadata fields such as ``patient_id`` are ignored.

        Returns:
            ``logit`` and ``y_prob`` of shape (batch, 1), plus scalar ``loss``
            and ``y_true`` when the target is supplied.
        """

        intensity: torch.Tensor = batch["intensity"].to(self.device)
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

        if self.covariate_encoder is not None:
            baseline_numeric: torch.Tensor = batch["baseline_numeric"].to(pooled)
            covariates = [baseline_numeric]
            if self.category_embeddings:
                categories: torch.Tensor = batch["baseline_categorical"].to(self.device)
                for index, embedding in enumerate(self.category_embeddings):
                    covariates.append(embedding(categories[:, index]))
            encoded_covariates = self.covariate_encoder(torch.cat(covariates, dim=-1))
            pooled = torch.cat([pooled, encoded_covariates], dim=-1)

        logit = self.head(pooled)
        result: dict[str, torch.Tensor] = {
            "logit": logit,
            "y_prob": self.label_processor.activation(logit),
        }

        if "mortality_60m" in batch:
            target: torch.Tensor = (
                batch["mortality_60m"].to(self.device).reshape_as(logit)
            )
            result["loss"] = self.label_processor.loss(logit, target)
            result["y_true"] = target
        return result
