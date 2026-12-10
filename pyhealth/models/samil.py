"""Supervised Attention Multiple Instance Learning for echocardiogram studies.

CS 598 Team 12 reproduction of Huang, Wessler and Hughes (MLHC 2023).
Paper: https://proceedings.mlr.press/v219/huang23a.html
"""

import math
from collections.abc import Mapping
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from pyhealth.datasets.sample_dataset import SampleDataset

from .base_model import BaseModel


class SAMIL(BaseModel):
    """Combine anatomical relevance and diagnostic attention over a study.

    The default encoder and heads use the architecture of Huang et al. (2023).
    Multiplying two attention distributions and renormalizing is equivalent
    to applying a single softmax to the sum of their logits. The optional KL
    term supervises the view branch only. Prediction needs image frames alone.

    Args:
        dataset: PyHealth sample dataset using the TMED-2 task schema.
        attention_weight: Weight of KL(view targets || view attention).
        temperature: Softmax temperature for view relevance targets.
        pooling: "dual" for SAMIL, "attention" for a single diagnostic
            branch, or "mean" for uniform pooling.
        channels: Output widths of the four convolution blocks.
        embedding_dim: Per-image embedding size.
        attention_dim: Hidden size of each attention branch.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> schema = create_sample_dataset(
        ...     [{"patient_id": "1", "severity": 0}], input_schema={},
        ...     output_schema={"severity": ("multiclass", {"labels": 3})},
        ... )  # doctest: +ELLIPSIS
        >>> model = SAMIL(schema, channels=(2, 2, 3, 4), embedding_dim=8)
        >>> images = torch.zeros(1, 1, 3, 112, 112)
        >>> valid = torch.ones(1, 1, dtype=torch.bool)
        >>> model(image_bag=(images, valid, torch.zeros(1, 1)))["y_prob"].shape
        torch.Size([1, 3])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        attention_weight: float = 15.0,
        temperature: float = 0.1,
        pooling: str = "dual",
        channels: tuple[int, int, int, int] = (20, 50, 100, 200),
        embedding_dim: int = 500,
        attention_dim: int = 128,
    ) -> None:
        super().__init__(dataset)
        if pooling not in {"dual", "attention", "mean"}:
            raise ValueError(f"Unknown SAMIL pooling mode: {pooling}.")
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("SAMIL temperature must be finite and positive.")
        if not math.isfinite(attention_weight) or attention_weight < 0:
            raise ValueError("SAMIL attention_weight must be finite and non-negative.")
        if pooling != "dual" and attention_weight:
            raise ValueError("Only dual pooling supports supervised attention.")
        self.pooling = pooling
        self.attention_weight = attention_weight
        self.temperature = temperature
        self.severity_key = self.label_keys[0]

        blocks = []
        for source, target, kernel in zip((3, *channels), channels, (5, 5, 5, 3)):
            blocks.extend(
                [nn.Conv2d(source, target, kernel), nn.ReLU(), nn.MaxPool2d(2)]
            )
        self.feature_extractor_part1 = nn.Sequential(*blocks)
        self.feature_extractor_part2 = nn.Sequential(
            nn.Linear(channels[-1] * 16, embedding_dim), nn.ReLU()
        )
        self.feature_extractor_part3 = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.ReLU(),
            nn.Linear(embedding_dim // 2, embedding_dim),
            nn.ReLU(),
        )
        self.attention_V = self._attention(embedding_dim, attention_dim)
        self.attention_U = self._attention(embedding_dim, attention_dim)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, self.label_processor.output_size())
        )

    @staticmethod
    def _attention(embedding_dim: int, hidden: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Linear(embedding_dim, hidden), nn.Tanh(), nn.Linear(hidden, 1)
        )

    def load_reference_weights(
        self, state: Mapping[str, torch.Tensor], *, pretraining: bool = False
    ) -> None:
        """Load author-format SAMIL or study-level MoCo weights.

        Args:
            state: Model parameters from the authors' checkpoint.
            pretraining: Read the MoCo query encoder, keeping the new classifier.
        """
        expected = {
            key: value
            for key, value in self.state_dict().items()
            if key != "_dummy_param"
            and not (pretraining and key.startswith("classifier."))
        }
        supplied = {}
        for name, value in state.items():
            name = name.removeprefix("module.")
            if pretraining:
                if not name.startswith("encoder_q."):
                    continue
                name = name.removeprefix("encoder_q.")
            if name in expected:
                supplied[name] = value
        missing = expected.keys() - supplied.keys()
        mismatched = [
            key for key, value in supplied.items() if value.shape != expected[key].shape
        ]
        if missing or mismatched:
            raise ValueError(
                f"Incompatible SAMIL weights. Missing: {sorted(missing)}. "
                f"Shape mismatch: {sorted(mismatched)}."
            )
        self.load_state_dict(supplied, strict=False)

    def forward(
        self,
        image_bag: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        **kwargs: Any,
    ) -> dict[str, torch.Tensor]:
        """Encode frames, pool each study and classify it.

        Args:
            image_bag: Frames shaped (B, N, 3, 112, 112), a boolean (B, N)
                frame mask, and (B, N) view relevance scores. View scores are
                used only for supervised attention during labeled training.
            **kwargs: The task's label tensor and optional sample metadata.

        Returns:
            Study logits, probabilities and frame attention. Labeled batches
            also return labels and loss. Supervised training adds attention loss.

        Raises:
            ValueError: Bag shapes or training scores are invalid, or a study
                has no valid frames.
        """
        images, valid, relevance = image_bag
        images = images.to(self.device)
        valid = valid.to(self.device)
        if images.ndim != 5 or images.shape[2:] != (3, 112, 112):
            raise ValueError("SAMIL expects images with shape (B, N, 3, 112, 112).")
        if valid.shape != images.shape[:2] or valid.dtype != torch.bool:
            raise ValueError("SAMIL expects a boolean frame mask of shape (B, N).")
        if not valid.any(dim=1).all():
            raise ValueError("SAMIL expects at least one valid image per study.")

        encoded = self.feature_extractor_part1(images[valid]).flatten(1)
        frame_embeddings = self.feature_extractor_part2(encoded)
        diagnostic_embeddings = self.feature_extractor_part3(frame_embeddings)
        features = diagnostic_embeddings.new_zeros(
            (*valid.shape, diagnostic_embeddings.size(-1))
        )
        features[valid] = diagnostic_embeddings
        view_logits = features.new_zeros(valid.shape)
        if self.pooling == "dual":
            view_logits[valid] = self.attention_V(frame_embeddings).squeeze(-1)
        logits = view_logits.clone()
        if self.pooling != "mean":
            logits[valid] += self.attention_U(diagnostic_embeddings).squeeze(-1)
        attention = logits.masked_fill(~valid, -torch.inf).softmax(dim=1)
        study = torch.bmm(attention.unsqueeze(1), features).squeeze(1)
        prediction = self.classifier(study)
        result = {
            "logit": prediction,
            "y_prob": self.label_processor.activation(prediction),
            "attention": attention,
        }
        if self.severity_key not in kwargs:
            return result

        target = kwargs[self.severity_key].to(self.device, dtype=torch.long)
        loss = self.label_processor.loss(prediction, target)
        if self.training and self.attention_weight:
            scores = relevance.to(self.device, dtype=torch.float32)
            if (
                scores.shape != valid.shape
                or not ((scores[valid] >= 0) & (scores[valid] <= 1)).all()
            ):
                raise ValueError(
                    "SAMIL training needs a view score for each valid frame."
                )
            view_log_prob = view_logits.float().masked_fill(~valid, -torch.inf)
            view_log_prob = view_log_prob.log_softmax(dim=1).masked_fill(~valid, 0)
            score_logits = (scores / self.temperature).masked_fill(~valid, -torch.inf)
            view_target = score_logits.softmax(dim=1).detach()
            supervision = F.kl_div(view_log_prob, view_target, reduction="batchmean")
            loss = loss + self.attention_weight * supervision
            result["attention_loss"] = supervision
        result.update(loss=loss, y_true=target)
        return result
