# Author: Aditya Kumar
# Description: Machinery for running published bedside scores as rule-based
#     ModelBenchmark models (BTY-110, research question RQ6). The scores
#     built on it live in their own modules, such as critical_care_scores.
"""Published clinical scores that run as models in ``ModelBenchmark``.

A clinical score adds fixed points for findings a clinician already records.
:class:`ClinicalScore` evaluates one on raw inputs, so it shares the splits,
seeds and metrics of the learned models it is compared with. It has nothing to
train, so training settings such as ``epochs`` do not apply to it.

This module holds only the machinery. A subclass declares its own items and
cutoffs and cites its source; :class:`~pyhealth.benchmarks.QSOFAScore` is the
worked example.

:class:`~pyhealth.benchmarks.AlvaradoScoreModel` and
:class:`~pyhealth.benchmarks.PediatricAppendicitisScoreModel` do not use this
class. They belong to the appendicitis benchmark and its data: they read a
clinician-recorded total or a ``score_items`` mapping, are fixed at 10 points,
give a patient with no score the training median, and can be Platt-calibrated.
:class:`ClinicalScore` reads each finding from its own input field and takes
any maximum.

A score ranks patients and is not a probability. ``y_prob`` is the total
divided by the maximum, which suits ranking metrics (``roc_auc``, ``pr_auc``)
and the published cutoffs, but not calibration metrics or net benefit.
"""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

import torch

from ..datasets import SampleDataset
from ..models import BaseModel
from ..processors import TensorProcessor


@dataclass(frozen=True)
class ScoreItem:
    """One finding of a clinical score and the points it adds.

    Args:
        name: The finding, and the default name of its input field.
        points: Points added when the finding is present.
        above: For a measurement, the finding is present when the value is
            strictly above this.
        at_least: As ``above``, but a value equal to the cutoff counts too.
        below: The finding is present when the value is strictly below this.
        at_most: As ``below``, but a value equal to the cutoff counts too.
            Give at most one of the four. With none, the item is a yes/no
            finding recorded as 0 or 1.
        sum_of: Input fields to add together, for a finding recorded in parts
            rather than in one field. The Glasgow Coma Scale is the usual case,
            stored as its eye, verbal and motor components. The item then reads
            these fields instead of one named after it, and a missing part
            leaves the total missing.
        unit: The unit of the cutoff.

    Raises:
        ValueError: If more than one comparison is given, or ``sum_of`` names
            fewer than two fields.

    Examples:
        >>> import torch
        >>> from pyhealth.benchmarks import ScoreItem
        >>> fever = ScoreItem("temperature", 1, above=37.3, unit="Celsius")
        >>> fever.score(torch.tensor([37.3, 38.0, float("nan")]))
        tensor([0., 1., 0.])
        >>> low = ScoreItem("sbp", 1, at_most=100.0, unit="mmHg")
        >>> low.score(torch.tensor([100.0, 101.0, float("nan")]))
        tensor([1., 0., 0.])
    """

    name: str
    points: int
    above: float | None = None
    at_least: float | None = None
    below: float | None = None
    at_most: float | None = None
    sum_of: tuple[str, ...] | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        given = [
            label
            for label, bound in (
                ("above", self.above),
                ("at_least", self.at_least),
                ("below", self.below),
                ("at_most", self.at_most),
            )
            if bound is not None
        ]
        if len(given) > 1:
            raise ValueError(f"{self.name!r}: give one of {given}, not several.")
        if self.sum_of is not None and len(self.sum_of) < 2:
            raise ValueError(
                f"{self.name!r}: sum_of needs two or more fields; for one field "
                "name the item after it."
            )

    @property
    def inputs(self) -> tuple[str, ...]:
        """The input fields this item reads, in the order they are added."""
        return self.sum_of if self.sum_of is not None else (self.name,)

    def score(self, value: torch.Tensor) -> torch.Tensor:
        """Points for each value; a missing (NaN) value adds none."""
        if self.above is not None:
            return (value > self.above).float() * self.points
        if self.at_least is not None:
            return (value >= self.at_least).float() * self.points
        if self.below is not None:
            return (value < self.below).float() * self.points
        if self.at_most is not None:
            return (value <= self.at_most).float() * self.points
        if not ((value == 0) | (value == 1) | value.isnan()).all():
            raise ValueError(f"{self.name!r} is a yes/no finding: use 0, 1 or NaN.")
        return (value == 1).float() * self.points


class ClinicalScore(BaseModel):
    """Base class of rule-based clinical scores.

    A subclass sets :attr:`items` and :attr:`cutoffs` and cites its source.

    An item reads one input field, or several added together through
    :attr:`ScoreItem.sum_of`. Each field holds a single raw number in the
    item's unit and uses the ``"tensor"`` processor. A missing value is NaN
    and adds no points.

    Args:
        dataset: The dataset of the task; its label must be binary.
        feature_keys: Maps the fields the items read to the task's input
            fields, for those with another name. The key is the item's name or,
            for an item with ``sum_of``, the name of one of its parts.

    Examples:
        >>> from typing import ClassVar
        >>> from pyhealth.benchmarks import ClinicalScore, ScoreItem
        >>> class TwoItemScore(ClinicalScore):
        ...     items: ClassVar[tuple[ScoreItem, ...]] = (
        ...         ScoreItem("rlq_tenderness", 2),
        ...         ScoreItem("temperature", 1, at_least=37.3, unit="C"),
        ...     )
        >>> TwoItemScore.max_score()
        3
    """

    # Nothing to train, so the benchmark must not hand it to the Trainer.
    fit_outside_trainer: bool = True

    items: ClassVar[tuple[ScoreItem, ...]] = ()
    cutoffs: ClassVar[Mapping[str, int]] = {}

    def __init__(
        self,
        dataset: SampleDataset,
        feature_keys: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(dataset)
        name = type(self).__name__
        if self.mode != "binary":
            raise ValueError(f"{name} needs one binary label, got {self.mode!r}.")
        names = [f for item in self.items for f in item.inputs]
        feature_keys = dict(feature_keys or {})
        if unknown := sorted(set(feature_keys) - set(names)):
            raise ValueError(f"{name} has no items {unknown}; its items are {names}.")
        self.fields = {n: feature_keys.get(n, n) for n in names}
        for field in self.fields.values():
            processor = dataset.input_processors.get(field)
            if processor is None:
                raise ValueError(
                    f"{name} needs the input field {field!r}; the task has "
                    f"{sorted(dataset.input_processors)}. Map it with feature_keys."
                )
            if (
                not isinstance(processor, TensorProcessor)
                or processor.normalization is not None
                or processor.missing_indicators
            ):
                raise ValueError(
                    f"{name} needs raw values: give {field!r} a 'tensor' processor "
                    "without normalization or missing indicators."
                )

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]] | None = None,
        val_loader: Iterable[dict[str, Any]] | None = None,
    ) -> "ClinicalScore":
        """Nothing to fit: the points and cutoffs are published, not learned.

        Present because :attr:`fit_outside_trainer` promises it. A subclass
        that calibrates the total may override it.
        """
        del train_loader, val_loader
        return self

    @classmethod
    def max_score(cls) -> int:
        """The highest possible total."""
        return sum(item.points for item in cls.items)

    @classmethod
    def threshold(cls, cutoff: str) -> float:
        """The ``y_prob`` threshold of "total at or above a published cutoff".

        It lies halfway between two totals, so rounding cannot move a patient
        across it.
        """
        return (cls.cutoffs[cutoff] - 0.5) / cls.max_score()

    def item_points(self, **batch: Any) -> torch.Tensor:
        """Points per patient and item, ``(batch, items)`` in item order."""
        points = []
        for item in self.items:
            parts = []
            for field in item.inputs:
                value = batch[self.fields[field]].to(self.device)
                if value.numel() != len(value):
                    raise ValueError(
                        f"{self.fields[field]!r} must hold one value per patient, "
                        f"got shape {tuple(value.shape)}."
                    )
                parts.append(value.reshape(-1))
            # A missing part leaves the total missing, which adds no points.
            total = parts[0] if len(parts) == 1 else torch.stack(parts).sum(dim=0)
            points.append(item.score(total))
        return torch.stack(points, dim=1)

    def forward(self, **batch: Any) -> dict[str, torch.Tensor]:
        """Scores a batch.

        Returns:
            ``score`` (the total), ``y_prob`` (total / maximum) and ``logit``,
            each ``(batch, 1)``, and ``loss`` and ``y_true`` when the batch
            has the label.
        """
        score = self.item_points(**batch).sum(dim=1, keepdim=True)
        y_prob = score / self.max_score()
        logit = torch.logit(y_prob, eps=1e-6)
        output = {"score": score, "y_prob": y_prob, "logit": logit}
        label_key = self.label_keys[0]
        if label_key in batch:
            y_true = batch[label_key].to(self.device)
            output["y_true"] = y_true
            output["loss"] = self.label_processor.loss(logit, y_true)
        return output
