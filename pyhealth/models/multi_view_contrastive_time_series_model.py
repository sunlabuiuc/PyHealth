"""Multi-view contrastive learning on time, derivative and frequency views.

Authors: Heyan Gao (heyan3@illinois.edu), Sharthak Ghosh (sghos52@illinois.edu)
Paper: Multi-View Contrastive Learning for Robust Domain Adaptation in Medical
    Time Series Analysis (Oh and Bui, 2025), https://arxiv.org/abs/2506.22393
"""

from __future__ import annotations

import math

import torch
from torch import nn

from ..datasets import SampleDataset
from .mvcl_model import _MultiViewContrastiveBase


class _PositionalEncoding(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float, max_len: int) -> None:
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, hidden_dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, hidden_dim, 2) * (-math.log(10000.0) / hidden_dim)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1)])


class MultiViewContrastiveTimeSeriesModel(_MultiViewContrastiveBase):
    """The multi-view contrastive model of Oh and Bui (2025).

    The views are the signal (``xt``), its derivative (``xd``) and its
    amplitude spectrum (``xf``), as produced by
    :class:`~pyhealth.tasks.MVCLTrainingSleepEEG`. Each has its own
    Transformer encoder. A shared attention layer refines the three encodings,
    and each view's encoding before and after it is averaged over time and
    mapped to one embedding.

    The shared attention layer follows the authors' code, which attends over
    the time steps of each view. The paper's text (Section 3.4) describes
    attention across the views instead; :class:`MultiViewContrastiveModel`
    does that. In both, the prediction head attends across the views.

    Use this model for the time, derivative and frequency views of one signal,
    or to follow the authors' code. For several signals recorded together, use
    :class:`MultiViewContrastiveModel`.

    Training has two stages, chosen with :meth:`set_stage` before
    ``Trainer.train``: ``"pretrain"`` (contrastive, on the source domain,
    labels unused) and ``"finetune"`` (label loss plus
    ``lambda_cl`` times the contrastive loss, on the target domain; the
    paper's fine-tuning). To change domain, build a second model on the target
    dataset and call :meth:`load_pretrained_encoder`.

    Args:
        dataset: Dataset with ``xt``, ``xd`` and ``xf`` tensor inputs of shape
            ``(L, C)``, and one label for the finetune stage.
        training_stage: The initial stage. Default is ``"pretrain"``.
        num_classes: Number of outputs of the prediction head. Default is
            None, which takes it from the dataset's label.
        hidden_dim: Embedding size, divisible by 4. Default is 128.
        lambda_cl: Weight of the contrastive loss in the finetune stage.
            Default is 0.1.
        tau: Temperature of the contrastive loss. Default is 0.07.
        max_len: Longest supported sequence. Default is 1024.

    Examples:
        >>> import torch
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MultiViewContrastiveTimeSeriesModel
        >>> views = ("xt", "xd", "xf")
        >>> samples = [
        ...     {"patient_id": f"p{i}", "label": i % 2,
        ...      **{v: torch.randn(20, 1) for v in views}}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {v: "tensor" for v in views}, {"label": "multiclass"}
        ... )
        >>> model = MultiViewContrastiveTimeSeriesModel(dataset, hidden_dim=16)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> sorted(model(**batch))
        ['loss', 'z_d', 'z_f', 'z_t']
        >>> model.set_stage("finetune")
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 2])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        training_stage: str = "pretrain",
        num_classes: int | None = None,
        hidden_dim: int = 128,
        lambda_cl: float = 0.1,
        tau: float = 0.07,
        max_len: int = 1024,
    ) -> None:
        super().__init__(dataset, num_classes, lambda_cl, tau)
        self.hidden_dim = hidden_dim
        self.view_names = ["xt", "xd", "xf"]

        def projection(view: str) -> nn.Linear:
            return nn.Linear(dataset.input_processors[view].size(), hidden_dim)

        self.temporal_projection = projection("xt")
        self.derivative_projection = projection("xd")
        self.frequency_projection = projection("xf")
        self.pos_encoder = _PositionalEncoding(hidden_dim, 0.1, max_len)

        def encoder() -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim, nhead=4, batch_first=True, dropout=0.2
            )
            return nn.TransformerEncoder(layer, num_layers=3)

        self.encoder_t = encoder()
        self.encoder_d = encoder()
        self.encoder_f = encoder()

        self.fusion_mha = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
        self.fusion_layer_norm = nn.LayerNorm(hidden_dim)

        def projector() -> nn.Sequential:
            return nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, hidden_dim),
            )

        self.temporal_feature_projector = projector()
        self.derivative_feature_projector = projector()
        self.frequency_feature_projector = projector()

        self.classifier_mha = nn.MultiheadAttention(hidden_dim, 1, batch_first=True)
        self.classifier = (
            None
            if self.num_classes is None
            else nn.Linear(hidden_dim * 3, self.num_classes)
        )
        self.set_stage(training_stage)

    def _embedding_keys(self) -> dict[str, str]:
        return {"xt": "z_t", "xd": "z_d", "xf": "z_f"}

    def augment_time(self, x: torch.Tensor, std: float = 0.1) -> torch.Tensor:
        """Adds Gaussian noise (jitter) to a time or derivative view."""
        return x + torch.randn_like(x) * std

    def augment_freq(
        self, x: torch.Tensor, perturb_ratio: float = 0.05
    ) -> torch.Tensor:
        """Sums a copy with frequencies removed and one with some added (TF-C)."""
        return self.remove_frequency(x, perturb_ratio) + self.add_frequency(
            x, perturb_ratio
        )

    def remove_frequency(
        self, x: torch.Tensor, perturb_ratio: float = 0.0
    ) -> torch.Tensor:
        """Zeroes a random ``perturb_ratio`` of the frequencies."""
        return x * (torch.rand_like(x) > perturb_ratio)

    def add_frequency(
        self, x: torch.Tensor, perturb_ratio: float = 0.0
    ) -> torch.Tensor:
        """Raises a random ``perturb_ratio`` of the frequencies."""
        mask = torch.rand_like(x) > (1 - perturb_ratio)
        return x + mask * torch.rand_like(x) * (x.max() * 0.1)

    def _augment(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {
            "xt": self.augment_time(views["xt"]),
            "xd": self.augment_time(views["xd"]),
            "xf": self.augment_freq(views["xf"]),
        }

    def _embed(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        layers = {
            "xt": (self.temporal_projection, self.encoder_t),
            "xd": (self.derivative_projection, self.encoder_d),
            "xf": (self.frequency_projection, self.encoder_f),
        }
        h = torch.stack(
            [
                encoder(self.pos_encoder(projection(views[view])))
                for view, (projection, encoder) in layers.items()
            ],
            dim=1,
        )  # (N, 3, L, D)

        # as in the authors' InteractionLayer: attend over time in each view
        sequences = h.flatten(0, 1)  # (N * 3, L, D)
        attended, _ = self.fusion_mha(sequences, sequences, sequences)
        fused = self.fusion_layer_norm(attended + sequences).view_as(h)

        pooled = torch.cat([h.mean(dim=2), fused.mean(dim=2)], dim=-1)
        return {
            "xt": self.temporal_feature_projector(pooled[:, 0]),
            "xd": self.derivative_feature_projector(pooled[:, 1]),
            "xf": self.frequency_feature_projector(pooled[:, 2]),
        }
