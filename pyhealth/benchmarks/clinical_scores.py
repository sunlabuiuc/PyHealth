# Author: Aditya Kumar
# Description: Published bedside scores as rule-based ModelBenchmark models
#     (BTY-110, research question RQ6).
# Paper: A practical score for the early diagnosis of acute appendicitis
#     (Alvarado, Ann Emerg Med 1986); Pediatric appendicitis score (Samuel,
#     J Pediatr Surg 2002)
# Link: https://doi.org/10.1016/S0196-0644(86)80993-3
# Link: https://doi.org/10.1053/jpsu.2002.32893
"""Published clinical scores that run as models in ``ModelBenchmark``.

A clinical score adds fixed points for findings a clinician already records.
:class:`ClinicalScore` evaluates one on raw inputs, so it shares the splits,
seeds and metrics of the learned models it is compared with. It has nothing to
train: list it in a task file with ``training: {epochs: 0}``.

A score ranks patients and is not a probability. ``y_prob`` is the total
divided by the maximum, which suits ranking metrics (``roc_auc``, ``pr_auc``)
and the published cutoffs, but not calibration metrics or net benefit.
"""

from collections.abc import Mapping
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
            With neither, the item is a yes/no finding recorded as 0 or 1.
        unit: The unit of the cutoff.

    Raises:
        ValueError: If both ``above`` and ``at_least`` are given.

    Examples:
        >>> import torch
        >>> from pyhealth.benchmarks import ScoreItem
        >>> fever = ScoreItem("temperature", 1, above=37.3, unit="Celsius")
        >>> fever.score(torch.tensor([37.3, 38.0, float("nan")]))
        tensor([0., 1., 0.])
    """

    name: str
    points: int
    above: float | None = None
    at_least: float | None = None
    unit: str | None = None

    def __post_init__(self) -> None:
        if self.above is not None and self.at_least is not None:
            raise ValueError(f"{self.name!r}: give above or at_least, not both.")

    def score(self, value: torch.Tensor) -> torch.Tensor:
        """Points for each value; a missing (NaN) value adds none."""
        if self.above is not None:
            return (value > self.above).float() * self.points
        if self.at_least is not None:
            return (value >= self.at_least).float() * self.points
        if not ((value == 0) | (value == 1) | value.isnan()).all():
            raise ValueError(f"{self.name!r} is a yes/no finding: use 0, 1 or NaN.")
        return (value == 1).float() * self.points


class ClinicalScore(BaseModel):
    """Base class of rule-based clinical scores.

    A subclass sets :attr:`items` and :attr:`cutoffs` and cites its source.

    Every item reads one input field, which holds a single raw number in the
    item's unit and uses the ``"tensor"`` processor. A missing value is NaN
    and adds no points.

    Args:
        dataset: The dataset of the task; its label must be binary.
        feature_keys: Maps item names to input fields, for the items whose
            field has another name.

    Examples:
        >>> from pyhealth.benchmarks import AlvaradoScore, ClinicalScore
        >>> issubclass(AlvaradoScore, ClinicalScore)
        True
    """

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
        names = [item.name for item in self.items]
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
            value = batch[self.fields[item.name]].to(self.device)
            if value.numel() != len(value):
                raise ValueError(
                    f"{self.fields[item.name]!r} must hold one value per patient, "
                    f"got shape {tuple(value.shape)}."
                )
            points.append(item.score(value.reshape(-1)))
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


class AlvaradoScore(ClinicalScore):
    """The Alvarado score for acute appendicitis, 0 to 10 points.

    Alvarado A. A practical score for the early diagnosis of acute
    appendicitis. Ann Emerg Med 1986;15(5):557-564. The temperature and
    neutrophil cutoffs are inclusive (37.3 C or more, 75 % or more), as in
    the clinician-recorded scores of the Regensburg pediatric appendicitis
    data (UCI 938) and
    :func:`~pyhealth.benchmarks.pediatric_appendicitis.compute_alvarado_score`.
    The bands in :attr:`cutoffs` follow Table 1 of Khanafer et al., BMC
    Pediatr 2016;16:147 (https://doi.org/10.1186/s12887-016-0687-6).

    ============================  ======  ==============
    Item (input field)            Points  Present when
    ============================  ======  ==============
    ``migration_of_pain``         1       1
    ``anorexia``                  1       1
    ``nausea_vomiting``           1       1
    ``rlq_tenderness``            2       1
    ``rebound_tenderness``        1       1
    ``temperature``               1       >= 37.3 Celsius
    ``wbc_count``                 2       > 10.0 x 10^9/L
    ``neutrophil_percentage``     1       >= 75 %
    ============================  ======  ==============

    Args:
        dataset: The dataset of the task; its label must be binary.
        feature_keys: Maps item names to input fields, for the items whose
            field has another name.

    Examples:
        >>> from pyhealth.benchmarks import AlvaradoScore
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> findings = {
        ...     "migration_of_pain": 1, "anorexia": 1, "nausea_vomiting": 0,
        ...     "rlq_tenderness": 1, "rebound_tenderness": 0, "temperature": 37.9,
        ...     "wbc_count": 14.2, "neutrophil_percentage": 70.0,
        ... }
        >>> well = {**dict.fromkeys(findings, 0), "temperature": 36.8}
        >>> dataset = create_sample_dataset(
        ...     samples=[
        ...         {"patient_id": "p0", **findings, "appendicitis": 1},
        ...         {"patient_id": "p1", **well, "appendicitis": 0},
        ...     ],
        ...     input_schema=dict.fromkeys(findings, "tensor"),
        ...     output_schema={"appendicitis": "binary"},
        ... )
        >>> model = AlvaradoScore(dataset)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2)))
        >>> model(**batch)["score"].flatten().tolist()
        [7.0, 0.0]
    """

    items: ClassVar[tuple[ScoreItem, ...]] = (
        ScoreItem("migration_of_pain", 1),
        ScoreItem("anorexia", 1),
        ScoreItem("nausea_vomiting", 1),
        ScoreItem("rlq_tenderness", 2),
        ScoreItem("rebound_tenderness", 1),
        ScoreItem("temperature", 1, at_least=37.3, unit="Celsius"),
        ScoreItem("wbc_count", 2, above=10.0, unit="10^9/L"),
        ScoreItem("neutrophil_percentage", 1, at_least=75.0, unit="%"),
    )
    cutoffs: ClassVar[Mapping[str, int]] = {
        "compatible": 5,
        "probable": 7,
        "very_probable": 9,
    }


class PediatricAppendicitisScore(ClinicalScore):
    """The Pediatric Appendicitis Score (PAS), 0 to 10 points.

    Samuel M. Pediatric appendicitis score. J Pediatr Surg 2002;37(6):877-881
    (https://doi.org/10.1053/jpsu.2002.32893), whose abstract gives the items
    and points. Item cutoffs and the ``intermediate`` and ``high`` bands follow
    Table 1 of a 2024 study in Children (https://doi.org/10.3390/children11030340).
    The ``appendicitis`` cutoff is Samuel's, as cited in
    https://doi.org/10.1155/2014/438076.

    ============================  ======  ===============
    Item (input field)            Points  Present when
    ============================  ======  ===============
    ``cough_hop_tenderness``      2       1
    ``anorexia``                  1       1
    ``temperature``               1       >= 38.0 Celsius
    ``nausea_vomiting``           1       1
    ``rlq_tenderness``            2       1
    ``wbc_count``                 1       >= 10.0 x 10^9/L
    ``neutrophil_percentage``     1       >= 75 %
    ``migration_of_pain``         1       1
    ============================  ======  ===============

    ``cough_hop_tenderness`` is tenderness in the right lower quadrant on
    coughing, percussion or hopping. Some references define neutrophilia as an
    absolute count above 7.5 x 10^9/L instead of a percentage.

    Args:
        dataset: The dataset of the task; its label must be binary.
        feature_keys: Maps item names to input fields, for the items whose
            field has another name.

    Examples:
        >>> from pyhealth.benchmarks import PediatricAppendicitisScore
        >>> PediatricAppendicitisScore.max_score()
        10
        >>> PediatricAppendicitisScore.threshold("appendicitis")
        0.55
    """

    items: ClassVar[tuple[ScoreItem, ...]] = (
        ScoreItem("cough_hop_tenderness", 2),
        ScoreItem("anorexia", 1),
        ScoreItem("temperature", 1, at_least=38.0, unit="Celsius"),
        ScoreItem("nausea_vomiting", 1),
        ScoreItem("rlq_tenderness", 2),
        ScoreItem("wbc_count", 1, at_least=10.0, unit="10^9/L"),
        ScoreItem("neutrophil_percentage", 1, at_least=75.0, unit="%"),
        ScoreItem("migration_of_pain", 1),
    )
    cutoffs: ClassVar[Mapping[str, int]] = {
        "intermediate": 4,
        "appendicitis": 6,
        "high": 8,
    }
