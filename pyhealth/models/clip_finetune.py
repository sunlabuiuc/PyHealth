"""Binary stress classifier on top of a CLIP multimodal encoder.

Fine-tunes a trained :class:`~pyhealth.models.ClipMultimodalEncoderPretraining`
encoder with a linear head for PMData daily stress prediction. Batch keys
match :class:`~pyhealth.tasks.StressPredictionPMData`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from pyhealth.datasets import SampleDataset
from pyhealth.models.base_model import BaseModel
from pyhealth.models.clip_pretraining import ClipMultimodalEncoderPretraining


class ClipFinetuneStressPrediction(BaseModel):
    """Fine-tune a CLIP encoder for binary stress classification.

    Reuses :meth:`~pyhealth.models.ClipMultimodalEncoderPretraining.encode`
    for the combined wearable/tabular projection, then applies a linear
    classification head. The multimodal encoder may be frozen so only the
    head is trained, or left trainable for end-to-end fine-tuning.

    Expects batches from :class:`~pyhealth.tasks.StressPredictionPMData`:

    - ``heart_rate``, ``steps``, ``calories``, ``distance``: ``(B, T)``
    - ``wellness``: ``(B, 6)``, ``static``: ``(B, 3)``
    - ``stress``: binary label tensor of shape ``(B,)`` or ``(B, 1)``

    Args:
        clip_model: Pretrained
            :class:`~pyhealth.models.ClipMultimodalEncoderPretraining`
            encoder whose ``encode`` output feeds the head.
        dataset: Sample dataset used to query feature and label keys.
        proj_dim: Dimension of the encoder projection (must match
            ``clip_model``). Default is 128.
        freeze_multimodal_encoder: If True, freeze all encoder parameters
            and train only the stress head. Default is True.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import (
        ...     ClipFinetuneStressPrediction,
        ...     ClipMultimodalEncoderPretraining,
        ... )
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
        >>> encoder = ClipMultimodalEncoderPretraining(
        ...     dataset=dataset, text_encoder_name=None,
        ... )
        >>> model = ClipFinetuneStressPrediction(
        ...     clip_model=encoder,
        ...     dataset=dataset,
        ...     freeze_multimodal_encoder=True,
        ... )
        >>> # model(**batch) -> loss, y_prob, y_true, logit
    """

    def __init__(
        self,
        clip_model: ClipMultimodalEncoderPretraining,
        dataset: SampleDataset,
        proj_dim: int = 128,
        freeze_multimodal_encoder: bool = True,
    ) -> None:
        """Initialize the fine-tuning model.

        Args:
            clip_model: Pretrained multimodal encoder.
            dataset: Dataset providing input/output schema.
            proj_dim: Projection dimension matching ``clip_model``.
            freeze_multimodal_encoder: Whether to freeze encoder weights.
        """
        super().__init__(dataset=dataset)
        self.proj_dim = proj_dim
        self.freeze_multimodal_encoder = freeze_multimodal_encoder
        self.multimodal_encoder = clip_model
        self.stress_prediction_head = nn.Linear(proj_dim, 1)

        if freeze_multimodal_encoder:
            for param in self.multimodal_encoder.parameters():
                param.requires_grad = False

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Run stress prediction on a PMData batch.

        Args:
            **kwargs: Batch fields from
                :class:`~pyhealth.tasks.StressPredictionPMData`. Must
                include ``stress`` and the wearable/tabular feature keys
                consumed by ``multimodal_encoder.encode``.

        Returns:
            Dictionary with:

            - ``loss``: binary cross-entropy with logits scalar.
            - ``y_prob``: predicted probabilities, shape ``(B, 1)``.
            - ``y_true``: stress labels on the model device.
            - ``logit``: raw logits, shape ``(B, 1)``.
        """
        stress = kwargs["stress"].to(self.device)

        embeddings = self.multimodal_encoder.encode(**kwargs)
        stress_pred = self.stress_prediction_head(embeddings)

        y_prob = torch.sigmoid(stress_pred)
        loss = nn.functional.binary_cross_entropy_with_logits(
            stress_pred, stress
        )
        return {
            "loss": loss,
            "y_prob": y_prob,
            "y_true": stress,
            "logit": stress_pred,
        }
