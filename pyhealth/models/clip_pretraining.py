"""CLIP-style multimodal encoder for PMData stress pretraining.

Aligns text prompts with Fitbit time series plus tabular wellness/static
features using a contrastive loss. Batch keys match
:class:`~pyhealth.tasks.StressPredictionPMData`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.resnet1d import ResNet1D
from pyhealth.models.text_embedding import TextEmbedding
from pyhealth.models.transformer import TransformerLayer


class ClipMultimodalEncoderPretraining(BaseModel):
    """Contrastive encoder over hourly series, tabular fields, and text.

    Encodes Fitbit time series with a
    :class:`~pyhealth.models.TransformerLayer`, tabular wellness/static
    fields with :class:`~pyhealth.models.resnet1d.ResNet1D`, and text
    prompts with a frozen :class:`~pyhealth.models.TextEmbedding` (BERT
    by default). Projects both modalities into a shared space and
    trains with a symmetric CLIP InfoNCE loss.

    Expects batches from :class:`~pyhealth.tasks.StressPredictionPMData`:

    - ``heart_rate``, ``steps``, ``calories``, ``distance``: ``(B, T)``
    - ``wellness``: ``(B, 6)``, ``static``: ``(B, 3)``
    - ``texts``: list of prompt strings (from the task)
    - ``stress``: optional binary label (unused by the contrastive loss)

    Args:
        dataset: Sample dataset used to query feature and label keys.
        time_series_feature_size: Number of hourly channels stacked
            into the time-series tensor. Default is 4.
        in_channels: Input channels for the tabular ResNet1D encoder.
            Default is 1.
        tabular_hidden_size: Hidden size of the tabular encoder output.
            Default is 128.
        proj_dim: Shared projection dimension for text and sequence
            heads. Default is 128.
        temperature: Softmax temperature for InfoNCE. Default is 0.07.
        text_encoder_name: Hugging Face model name for the text
            encoder, or ``None`` to skip loading BERT (zeros used as
            text embeddings). Default is ``"bert-base-uncased"``.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import ClipMultimodalEncoderPretraining
        >>> samples = [{
        ...     "patient_id": "p0",
        ...     "heart_rate": [70.0, 72.0],
        ...     "steps": [100.0, 80.0],
        ...     "calories": [50.0, 45.0],
        ...     "distance": [0.1, 0.08],
        ...     "wellness": [3, 3, 5, 7, 3, 2],
        ...     "static": [48.0, 195.0, 0.0],
        ...     "texts": "age: 48.0\\nfatigue: 3.0",
        ...     "stress": 1,
        ... }]
        >>> input_schema = {
        ...     "heart_rate": "tensor", "steps": "tensor",
        ...     "calories": "tensor", "distance": "tensor",
        ...     "wellness": "tensor", "static": "tensor",
        ...     "texts": "text",
        ... }
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema=input_schema,
        ...     output_schema={"stress": "binary"},
        ... )
        >>> model = ClipMultimodalEncoderPretraining(
        ...     dataset=dataset, text_encoder_name=None,
        ... )
        >>> # model(**batch) -> loss, text_projection,
        >>> # combined_projection [, y_true]
    """

    def __init__(
        self,
        dataset: SampleDataset,
        time_series_feature_size: int = 4,
        in_channels: int = 1,
        tabular_hidden_size: int = 128,
        proj_dim: int = 128,
        temperature: float = 0.07,
        text_encoder_name: str | None = "bert-base-uncased",
    ) -> None:
        """Initialize the contrastive multimodal encoder.

        Args:
            dataset: Dataset providing input/output schema.
            time_series_feature_size: Hourly channel count.
            in_channels: Tabular ResNet1D input channels.
            tabular_hidden_size: Tabular encoder hidden size.
            proj_dim: Shared projection dimension.
            temperature: InfoNCE temperature.
            text_encoder_name: Text encoder name, or ``None``.
        """
        super().__init__(dataset=dataset)
        self.time_series_feature_size = time_series_feature_size
        self.in_channels = in_channels
        self.tabular_hidden_size = tabular_hidden_size
        self.proj_dim = proj_dim
        self.temperature = float(temperature)
        self.text_encoder_name = text_encoder_name

        self.time_series_encoder = TransformerLayer(
            time_series_feature_size
        )
        self.tabular_encoder = ResNet1D(
            in_channels, tabular_hidden_size
        )
        if text_encoder_name is None:
            self.text_encoder = None
        else:
            self.text_encoder = TextEmbedding(
                model_name=text_encoder_name,
                embedding_dim=768,
                return_mask=True,
                freeze=True,
            )
            for param in self.text_encoder.fc.parameters():
                param.requires_grad = False
        self.txt_proj_head = nn.Linear(768, proj_dim)
        self.seq_proj_head = nn.Linear(
            time_series_feature_size + tabular_hidden_size, proj_dim
        )

    def generate_text_embeddings(
        self, desc_batch: list[str]
    ) -> torch.Tensor:
        """Pool token embeddings into one vector per prompt.

        Args:
            desc_batch: Batch of text prompt strings.

        Returns:
            Mask-weighted mean embeddings of shape ``(B, 768)``.
        """
        embeddings, mask = self.text_encoder(desc_batch)
        weights = mask.unsqueeze(-1).to(embeddings.dtype)
        summed = (embeddings * weights).sum(dim=1)
        return summed / weights.sum(dim=1).clamp(min=1.0)

    def contrastive_loss(
        self,
        text_projection: torch.Tensor,
        combined_projection: torch.Tensor,
    ) -> torch.Tensor:
        """Compute symmetric CLIP InfoNCE loss.

        Args:
            text_projection: Text projections, shape ``(B, proj_dim)``.
            combined_projection: Sequence projections, shape
                ``(B, proj_dim)``.

        Returns:
            Scalar mean of text-to-sequence and sequence-to-text
            cross-entropy losses.
        """
        text_projection = nn.functional.normalize(
            text_projection, dim=-1
        )
        combined_projection = nn.functional.normalize(
            combined_projection, dim=-1
        )
        logits = (
            text_projection @ combined_projection.T / self.temperature
        )
        labels = torch.arange(logits.size(0), device=logits.device)
        loss_t2s = nn.functional.cross_entropy(logits, labels)
        loss_s2t = nn.functional.cross_entropy(logits.T, labels)
        return 0.5 * (loss_t2s + loss_s2t)

    def encode(self, **kwargs: Any) -> torch.Tensor:
        """Encode wearable and tabular fields into a projection.

        Args:
            **kwargs: Batch fields including ``heart_rate``, ``steps``,
                ``calories``, ``distance``, ``wellness``, and
                ``static``.

        Returns:
            Sequence projection of shape ``(B, proj_dim)``.
        """
        heart_rate = kwargs["heart_rate"].to(self.device)
        steps = kwargs["steps"].to(self.device)
        calories = kwargs["calories"].to(self.device)
        distance = kwargs["distance"].to(self.device)
        wellness = kwargs["wellness"].to(self.device)
        static = kwargs["static"].to(self.device)

        time_series = torch.stack(
            [heart_rate, steps, calories, distance], dim=-1
        )
        time_series = torch.nan_to_num(time_series, nan=0.0)
        _, time_series_encoding = self.time_series_encoder(time_series)

        tabular = torch.cat([wellness, static], dim=-1)
        tabular = torch.nan_to_num(tabular, nan=-1.0).unsqueeze(1)
        tabular_encoding = self.tabular_encoder(tabular)

        combined_embedding = torch.cat(
            (time_series_encoding, tabular_encoding), dim=-1
        )
        return self.seq_proj_head(combined_embedding)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run contrastive pretraining on a PMData batch.

        Args:
            **kwargs: Batch fields from
                :class:`~pyhealth.tasks.StressPredictionPMData`. Must
                include ``texts`` and the wearable/tabular feature keys.

        Returns:
            Dictionary with:

            - ``loss``: scalar contrastive InfoNCE loss.
            - ``text_projection``: shape ``(B, proj_dim)``.
            - ``combined_projection``: shape ``(B, proj_dim)``.
            - ``y_true``: stress labels when present in the batch.
        """
        texts = kwargs["texts"]
        if self.text_encoder is not None:
            text_embeddings = self.generate_text_embeddings(texts)
        else:
            text_embeddings = torch.zeros(
                len(texts), 768, device=self.device
            )
        text_projection = self.txt_proj_head(text_embeddings)
        combined_projection = self.encode(**kwargs)

        loss = self.contrastive_loss(
            text_projection, combined_projection
        )
        results: dict[str, torch.Tensor] = {
            "loss": loss,
            "text_projection": text_projection,
            "combined_projection": combined_projection,
        }
        if "stress" in kwargs and kwargs["stress"] is not None:
            results["y_true"] = kwargs["stress"].to(self.device)
        return results
