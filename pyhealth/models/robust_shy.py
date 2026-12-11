"""Robust SHy extension for incomplete diagnosis histories.

This module extends SHy with diagnosis-history dropout during training. The
extension is motivated by incomplete EHR robustness: randomly hiding observed
historical diagnoses during training encourages the model to make predictions
when parts of a patient's recorded history are missing.
"""

from typing import Any

import torch

from pyhealth.datasets import SampleDataset
from pyhealth.models.shy import SHy


class RobustSHy(SHy):
    """SHy with stochastic diagnosis-history dropout during training.

    ``RobustSHy`` is an extension of :class:`~pyhealth.models.SHy` for
    incomplete-EHR robustness. During training, each non-padding diagnosis in
    the input history is independently hidden with probability
    ``history_dropout``. Evaluation uses the supplied history unchanged, so
    robustness can be measured explicitly with controlled test-time masking.

    This history-dropout mechanism is an extension and is not part of the
    original SHy paper.

    Args:
        dataset: Processed PyHealth dataset accepted by :class:`SHy`.
        history_dropout: Probability of hiding each observed historical
            diagnosis during training. Must be between 0 and 1.
        **kwargs: Additional keyword arguments forwarded to :class:`SHy`.

    Examples:
        >>> model = RobustSHy(
        ...     dataset,
        ...     history_dropout=0.25,
        ...     code_ancestors={},
        ... )  # doctest: +SKIP
    """

    def __init__(
        self,
        dataset: SampleDataset,
        history_dropout: float = 0.25,
        **kwargs: Any,
    ) -> None:
        if not 0.0 <= history_dropout <= 1.0:
            raise ValueError(
                "history_dropout must be between 0 and 1, "
                f"got {history_dropout}."
            )

        super().__init__(dataset, **kwargs)
        self.history_dropout = float(history_dropout)

    def _drop_history(self, conditions: torch.Tensor) -> torch.Tensor:
        """Randomly hides non-padding diagnoses.

        Args:
            conditions: Diagnosis tensor with 0 used for padding.

        Returns:
            A copy with observed diagnoses independently replaced by 0 with
            probability ``history_dropout``.
        """
        if self.history_dropout == 0.0:
            return conditions

        valid = conditions > 0
        drop = (
            torch.rand(
                conditions.shape,
                device=conditions.device,
            )
            < self.history_dropout
        )

        return conditions.masked_fill(valid & drop, 0)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Runs SHy, applying history dropout only while training."""
        if self.training and self.history_dropout > 0.0:
            conditions = kwargs[self.feature_key]

            if not isinstance(conditions, torch.Tensor):
                raise TypeError(
                    f"{self.feature_key!r} should be a torch.Tensor."
                )

            kwargs = dict(kwargs)
            kwargs[self.feature_key] = self._drop_history(conditions)

        return super().forward(**kwargs)
