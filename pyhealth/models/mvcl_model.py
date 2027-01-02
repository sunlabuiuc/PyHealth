"""Multi-view contrastive learning (MVCL) with any number of views.

Authors: Heyan Gao (heyan3@illinois.edu), Sharthak Ghosh (sghos52@illinois.edu)
Paper: Multi-View Contrastive Learning for Robust Domain Adaptation in Medical
    Time Series Analysis (Oh and Bui, 2025), https://arxiv.org/abs/2506.22393
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..datasets import SampleDataset
from ..processors import LabelProcessor
from .base_model import BaseModel

#: Training stages accepted by :meth:`MultiViewContrastiveModel.set_stage`.
MVCL_STAGES = ("pretrain", "finetune")


class _MultiViewContrastiveBase(BaseModel):
    """Stages, losses and prediction head shared by the MVCL models.

    Subclasses set :attr:`view_names`, build their encoders and ``classifier``,
    and implement :meth:`_embed` and :meth:`_augment`.
    """

    #: Parameters that belong to the downstream task, not to the encoder.
    _HEAD_PREFIXES = ("classifier.", "classifier_mha.", "_dummy_param")

    view_names: list[str]
    classifier: nn.Module | None

    def __init__(
        self,
        dataset: SampleDataset,
        num_classes: int | None,
        lambda_cl: float,
        tau: float,
    ) -> None:
        super().__init__(dataset=dataset)
        if num_classes is None and len(super().label_processors) == 1:
            num_classes = self.label_processor.output_size()
        self.num_classes = num_classes
        self.lambda_cl = lambda_cl
        self.tau = tau

    @property
    def label_processors(self) -> dict[str, LabelProcessor]:
        """Label processors scored by ``Trainer``; none while pretraining.

        Pretraining does not predict the dataset's label, so ``mode`` is
        ``None`` in that stage and ``Trainer.evaluate`` reports the loss only.
        ``Trainer.inference`` needs predictions, so use it after fine-tuning.
        """
        if self.__dict__.get("training_stage") == "pretrain":
            return {}
        return super().label_processors

    def set_stage(self, stage: str) -> None:
        """Selects the objective.

        Call it before ``Trainer.train``. Use one ``Trainer`` per stage, each
        with its own ``exp_name``, so that their checkpoints stay apart.

        Args:
            stage: ``"pretrain"`` for the contrastive objective, or
                ``"finetune"`` to train the prediction head and the encoder on
                labels.

        Raises:
            ValueError: If the stage is unknown, or is ``"finetune"`` and the
                dataset has no label.
        """
        if stage not in MVCL_STAGES:
            raise ValueError(f"stage must be one of {MVCL_STAGES}, got {stage!r}.")
        if stage == "finetune" and self.classifier is None:
            raise ValueError("The finetune stage requires a dataset with one label.")
        self.training_stage = stage
        self.zero_grad(set_to_none=True)

    def load_pretrained_encoder(self, pretrained: _MultiViewContrastiveBase) -> None:
        """Copies everything but the prediction head from a pretrained model.

        Use it to move from the source to the target domain: build this model
        on the target dataset, so that it has the target's labels.

        Args:
            pretrained: A model with the same views and encoder architecture.

        Raises:
            ValueError: If encoder parameter names or shapes differ.
        """

        def encoder_state(model: nn.Module) -> dict[str, torch.Tensor]:
            return {
                key: value
                for key, value in model.state_dict().items()
                if not key.startswith(self._HEAD_PREFIXES)
            }

        current, incoming = encoder_state(self), encoder_state(pretrained)
        different = sorted(
            key
            for key in current.keys() | incoming.keys()
            if key not in current
            or key not in incoming
            or current[key].shape != incoming[key].shape
        )
        if different:
            raise ValueError(f"Encoder parameters differ: {different}")
        self.load_state_dict(incoming, strict=False)

    def ntxent_loss(
        self, zis: torch.Tensor, zjs: torch.Tensor, tau: float
    ) -> torch.Tensor:
        """NT-Xent loss over the ``2N`` original and augmented embeddings.

        Args:
            zis: Embeddings of the original samples, ``(N, D)``.
            zjs: Embeddings of the augmented samples, ``(N, D)``.
            tau: Temperature.

        Returns:
            The mean loss over the ``2N`` anchors.
        """
        n = zis.size(0)
        z = F.normalize(torch.cat([zis, zjs], dim=0), dim=1)
        itself = torch.eye(2 * n, dtype=torch.bool, device=z.device)
        logits = (z @ z.T / tau).masked_fill(itself, float("-inf"))
        positive = torch.arange(2 * n, device=z.device).roll(n)
        return F.cross_entropy(logits, positive)

    @abstractmethod
    def _embed(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """One ``(N, hidden_dim)`` embedding per view."""

    @abstractmethod
    def _augment(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """An augmented copy of each view."""

    def _embedding_keys(self) -> dict[str, str]:
        """The output key of each view's embedding."""
        return {view: f"z_{view}" for view in self.view_names}

    def _contrastive_loss(
        self, views: dict[str, torch.Tensor], z: dict[str, torch.Tensor]
    ) -> torch.Tensor:
        z_aug = self._embed(self._augment(views))
        return torch.stack(
            [self.ntxent_loss(z[v], z_aug[v], self.tau) for v in self.view_names]
        ).sum()

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Computes the objective of the current stage.

        Args:
            **kwargs: A batch with one ``(N, L, C)`` entry per view and, in the
                finetune stage, optionally the label.

        Returns:
            In the pretrain stage, ``loss`` and one ``z_*`` embedding per
            view. In the finetune stage, ``logit`` and ``y_prob``, plus ``loss``
            and ``y_true`` if the batch has the label.
        """
        views = {view: self._to_tensor(kwargs[view]) for view in self.view_names}
        z = self._embed(views)

        if self.training_stage == "pretrain":
            keys = self._embedding_keys()
            return {
                "loss": self._contrastive_loss(views, z),
                **{keys[view]: z[view] for view in self.view_names},
            }

        stacked = torch.stack([z[view] for view in self.view_names], dim=1)
        attended, _ = self.classifier_mha(stacked, stacked, stacked)
        logits = self.classifier((attended + stacked).flatten(1))
        result = {"logit": logits, "y_prob": self.label_processor.activation(logits)}

        label_key = next(iter(self.label_processors))
        if label_key in kwargs:
            y_true = kwargs[label_key].to(self.device)
            loss = self.label_processor.loss(logits, y_true)
            if self.lambda_cl:
                loss = loss + self.lambda_cl * self._contrastive_loss(views, z)
            result.update(loss=loss, y_true=y_true)
        return result

    def _to_tensor(self, x: Any) -> torch.Tensor:
        if isinstance(x, (list, tuple)):
            x = torch.stack([torch.as_tensor(np.asarray(item)) for item in x])
        return x.float().to(self.device)


class MultiViewContrastiveModel(_MultiViewContrastiveBase):
    """Multi-view contrastive learning with user-supplied views and encoders.

    Each view is projected, encoded, fused with the other views by multi-head
    attention across the views at every time step (Section 3.4 of the paper),
    pooled over time, and mapped to one embedding. The number of views is
    free; all encoders must return the same sequence length.

    Use this model for signals recorded together, such as ECG and PPG, where a
    position is the same moment in every view. That does not hold for a signal
    and its spectrum: for the time, derivative and frequency views of one signal,
    use :class:`MultiViewContrastiveTimeSeriesModel`.

    Training has two stages, chosen with :meth:`set_stage` before
    ``Trainer.train``:

    - ``"pretrain"``: NT-Xent loss between each view's embedding and that of
      its augmented copy. Labels are not used.
    - ``"finetune"``: the prediction head maps the embeddings to the label. The
      loss is the label's loss plus ``lambda_cl`` times the contrastive loss,
      and the encoder is trained too (the paper's fine-tuning).

    Args:
        dataset: The dataset. It must have one input field per view, and one
            label for the finetune stage.
        encoders: View name to encoder, ``(N, L, hidden_dim)`` to
            ``(N, L, hidden_dim)``.
        projectors: View name to input projection, ``(N, L, C)`` to
            ``(N, L, hidden_dim)``.
        augmentations: View name to augmentation function.
        pos_encoders: View name to positional encoding. Views left out get
            none. Default is None.
        hidden_dim: Embedding size, divisible by 4. Default is 128.
        training_stage: The initial stage. Default is ``"pretrain"``.
        num_classes: Number of outputs of the prediction head. Default is
            None, which takes it from the dataset's label.
        lambda_cl: Weight of the contrastive loss in the finetune stage.
            Default is 0.1.
        tau: Temperature of the contrastive loss. Default is 0.07.

    Examples:
        >>> import torch
        >>> from torch import nn
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.models import MultiViewContrastiveModel
        >>> samples = [
        ...     {"patient_id": f"p{i}", "ecg": torch.randn(10, 1),
        ...      "ppg": torch.randn(10, 1), "label": i % 2}
        ...     for i in range(4)
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples, {"ecg": "tensor", "ppg": "tensor"}, {"label": "multiclass"}
        ... )
        >>> views = ("ecg", "ppg")
        >>> model = MultiViewContrastiveModel(
        ...     dataset,
        ...     encoders=nn.ModuleDict({v: nn.Linear(16, 16) for v in views}),
        ...     projectors=nn.ModuleDict({v: nn.Linear(1, 16) for v in views}),
        ...     augmentations={v: lambda x: x + 0.1 * torch.randn_like(x)
        ...                    for v in views},
        ...     hidden_dim=16,
        ... )
        >>> batch = next(iter(get_dataloader(dataset, batch_size=4)))
        >>> sorted(model(**batch))
        ['loss', 'z_ecg', 'z_ppg']
        >>> model.set_stage("finetune")
        >>> model(**batch)["y_prob"].shape
        torch.Size([4, 2])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        encoders: nn.ModuleDict,
        projectors: nn.ModuleDict,
        augmentations: dict[str, Callable[[torch.Tensor], torch.Tensor]],
        pos_encoders: nn.ModuleDict | None = None,
        hidden_dim: int = 128,
        training_stage: str = "pretrain",
        num_classes: int | None = None,
        lambda_cl: float = 0.1,
        tau: float = 0.07,
    ) -> None:
        super().__init__(dataset, num_classes, lambda_cl, tau)
        if not set(encoders) == set(projectors) == set(augmentations):
            raise ValueError(
                "encoders, projectors and augmentations must have the same views."
            )
        self.hidden_dim = hidden_dim
        self.view_names = list(encoders)
        self.encoders = encoders
        self.projectors = projectors
        self.augmentations = augmentations
        self.pos_encoders = nn.ModuleDict() if pos_encoders is None else pos_encoders

        self.fusion_mha = nn.MultiheadAttention(hidden_dim, 4, batch_first=True)
        self.fusion_layer_norm = nn.LayerNorm(hidden_dim)
        # LayerNorm, as in the authors' code: BatchNorm fails on a batch of one.
        self.feature_projectors = nn.ModuleDict(
            {
                view: nn.Sequential(
                    nn.Linear(hidden_dim * 2, hidden_dim),
                    nn.LayerNorm(hidden_dim),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for view in self.view_names
            }
        )
        self.classifier_mha = nn.MultiheadAttention(hidden_dim, 1, batch_first=True)
        self.classifier = (
            None
            if self.num_classes is None
            else nn.Sequential(
                nn.Linear(hidden_dim * len(self.view_names), 1024),
                nn.ReLU(),
                nn.Linear(1024, 512),
                nn.ReLU(),
                nn.Dropout(0.5),
                nn.Linear(512, self.num_classes),
            )
        )
        self.set_stage(training_stage)

    def _augment(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return {view: self.augmentations[view](x) for view, x in views.items()}

    def _embed(self, views: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        encoded = []
        for view in self.view_names:
            x = self.projectors[view](views[view])
            if view in self.pos_encoders:
                x = self.pos_encoders[view](x)
            encoded.append(self.encoders[view](x))

        # attend across the views, separately at each time step
        h = torch.stack(encoded, dim=2)  # (N, L, views, D)
        steps = h.flatten(0, 1)  # (N * L, views, D)
        attended, _ = self.fusion_mha(steps, steps, steps)
        fused = self.fusion_layer_norm(attended + steps).view_as(h)

        pooled = torch.cat([h.mean(dim=1), fused.mean(dim=1)], dim=-1)
        return {
            view: self.feature_projectors[view](pooled[:, i])
            for i, view in enumerate(self.view_names)
        }
