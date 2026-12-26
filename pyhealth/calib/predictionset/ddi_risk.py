"""Learn then Test with a drug-interaction safety constraint, for drug recommendation sets.

A drug recommender is only useful if it covers the drugs a clinician would prescribe
(few missed drugs) *and* does not suggest combinations that interact. Raising the
probability threshold shrinks the set: fewer missed drugs need a low threshold, fewer
interactions need a high one. This method certifies a threshold that controls both
risks together, with Learn then Test (Angelopoulos, Bates, Candes, Jordan, Lei,
https://arxiv.org/abs/2110.01052) and the Hoeffding-Bentkus p-values of that paper:

* the false negative rate, ``E[share of a patient's true drugs missing from the set]``,
  is at most ``alpha``;
* the drug-interaction rate, ``E[share of the set's drug pairs that interact]`` (0 for a
  set of fewer than two drugs), is at most ``ddi_target``;

both hold at once with probability at least ``1 - delta`` over the calibration data.
Both risks are tested on the same threshold grid with a Bonferroni correction over
the grid and the two risks. Of the thresholds that pass both tests, the lowest one is
used, so the set is the largest, and the recall the best, that the safety budget allows.

If no threshold passes both tests the constraint cannot be certified with this much
calibration data (or the model cannot meet both targets). The method then uses every
label (false negative rate 0), ``certified`` is False and a warning says so: the
coverage requirement comes first. Measure the interaction rate of the returned sets
with :func:`interaction_rate`, so that an infeasible target is visible.

The interaction table is an input: a symmetric 0/1 matrix over the labels, passed to
``calibrate`` as ``ddi_adjacency``. No table is bundled.
"""

import warnings

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.ltt import _hb_p_value
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["LearnThenTestDDI", "interaction_rate"]


def interaction_rate(sets, adjacency):
    """Share of each set's drug pairs that interact (0 for fewer than two drugs).

    This is one value per sample. :func:`~pyhealth.metrics.ddi_rate_score` instead
    pools the pairs of all samples, so its value differs from the mean of these.

    Args:
        sets: Boolean array (samples, labels): which labels each set holds.
        adjacency: Symmetric 0/1 array (labels, labels), zero diagonal.

    Examples:
        >>> A = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
        >>> sets = np.array([[1, 1, 0], [1, 1, 1], [1, 0, 0]], dtype=bool)
        >>> interaction_rate(sets, A).round(3).tolist()
        [1.0, 0.333, 0.0]
    """
    sets = np.asarray(sets, dtype=np.float64)
    adjacency = np.asarray(adjacency, dtype=np.float64)
    pairs = 0.5 * np.einsum("ij,jk,ik->i", sets, adjacency, sets)
    size = sets.sum(axis=1)
    total = size * (size - 1) / 2.0
    return np.where(total > 0, pairs / np.maximum(total, 1.0), 0.0)


def _fnr(y_prob, positive, threshold):
    sets = y_prob >= threshold
    return np.mean((positive & ~sets).sum(axis=1) / np.maximum(positive.sum(axis=1), 1))


def _certify(y_prob, positive, adjacency, alpha, ddi_target, delta, thresholds):
    """The lowest threshold whose false negative and interaction risks both pass.

    Returns the threshold, or None when no threshold passes both tests.
    """
    n = len(y_prob)
    level = delta / (2.0 * len(thresholds))
    best = None
    for threshold in np.sort(thresholds):
        if _hb_p_value(_fnr(y_prob, positive, threshold), n, alpha) > level:
            continue
        sets = y_prob >= threshold
        if _hb_p_value(float(interaction_rate(sets, adjacency).mean()), n, ddi_target) > level:
            continue
        best = float(threshold)
        break          # ascending order: the first pass is the lowest threshold
    return best


class LearnThenTestDDI(SetPredictor):
    """Drug recommendation sets that control missed drugs and drug interactions together.

    Args:
        model: A trained multilabel model (``y_prob``).
        alpha: Target false negative rate, in (0, 1).
        ddi_target: Target drug-interaction rate of the sets, in (0, 1). The SafeDrug and
            GAMENet papers use 0.08.
        delta: Probability that the certified threshold violates either target, in (0, 1).
        ddi_adjacency: Symmetric 0/1 interaction matrix over the labels. May instead be
            given to :meth:`calibrate` (the benchmark does so from the label vocabulary).
        n_thresholds: Size of the threshold grid on [0, 1]. Default 1001, as in
            :class:`~pyhealth.calib.predictionset.LearnThenTest`.
        debug: Process fewer calibration batches (testing only).

    Attributes:
        t: The certified threshold (set by :meth:`calibrate`).
        certified: Whether a threshold passed both tests.

    Examples:
        >>> predictor = LearnThenTestDDI(model, alpha=0.2, ddi_target=0.08)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, ddi_adjacency=adjacency)  # doctest: +SKIP
        >>> predictor.certified  # doctest: +SKIP
        True
    """

    needs_ddi_adjacency = True      # needs the DDI matrix of the label vocabulary

    def __init__(
        self,
        model: BaseModel,
        alpha: float,
        ddi_target: float = 0.08,
        delta: float = 0.1,
        ddi_adjacency=None,
        n_thresholds: int = 1001,
        debug: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if model.mode != "multilabel":
            raise NotImplementedError("LearnThenTestDDI supports multilabel models")
        for name, value in (("alpha", alpha), ("ddi_target", ddi_target), ("delta", delta)):
            if isinstance(value, bool) or not isinstance(value, (int, float, np.floating)):
                raise TypeError(f"{name} must be a float in (0, 1)")
            if not 0.0 < float(value) < 1.0:
                raise ValueError(f"{name} must be in (0, 1), got {value}")
        if not isinstance(n_thresholds, int) or n_thresholds < 2:
            raise ValueError("n_thresholds must be an integer of at least 2")
        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = self.model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.ddi_target = float(ddi_target)
        self.delta = float(delta)
        self.thresholds = np.linspace(0.0, 1.0, n_thresholds)
        self.adjacency = None if ddi_adjacency is None else self._check_adjacency(ddi_adjacency)
        self.t = None
        self.certified = None

    @staticmethod
    def _check_adjacency(adjacency):
        matrix = np.asarray(adjacency, dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("ddi_adjacency must be a square matrix over the labels")
        if not set(np.unique(matrix)) <= {0.0, 1.0}:
            raise ValueError("ddi_adjacency must contain only 0 and 1")
        matrix = np.maximum(matrix, matrix.T)      # an interaction has no direction
        np.fill_diagonal(matrix, 0.0)
        return matrix

    def calibrate(self, cal_dataset: IterableDataset, ddi_adjacency=None):
        """Certify a threshold on a calibration set.

        Args:
            cal_dataset: Calibration set.
            ddi_adjacency: Interaction matrix over the labels, if not given at construction.
        """
        if ddi_adjacency is not None:
            self.adjacency = self._check_adjacency(ddi_adjacency)
        if self.adjacency is None:
            raise ValueError("LearnThenTestDDI needs a drug-interaction matrix (ddi_adjacency)")
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        y_prob = np.asarray(data["y_prob"], dtype=np.float64)
        if len(y_prob) == 0:
            raise ValueError("calibration dataset is empty")
        if y_prob.shape[1] != len(self.adjacency):
            raise ValueError(
                f"ddi_adjacency covers {len(self.adjacency)} labels, the model has {y_prob.shape[1]}"
            )
        positive = np.asarray(data["y_true"]) > 0.5
        threshold = _certify(
            y_prob, positive, self.adjacency, self.alpha, self.ddi_target, self.delta,
            self.thresholds,
        )
        self.certified = threshold is not None
        if threshold is None:
            threshold = 0.0
            warnings.warn(
                f"LearnThenTestDDI: no threshold could be certified for false negative rate "
                f"<= {self.alpha} and interaction rate <= {self.ddi_target} at delta "
                f"{self.delta} with {len(y_prob)} calibration samples; using every label",
                UserWarning,
                stacklevel=2,
            )
        self.t = torch.tensor(threshold, device=self.device, dtype=torch.float64)

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Forward propagation, adding ``y_predset`` (a bool tensor over labels)."""
        if self.t is None:
            raise RuntimeError("LearnThenTestDDI must be calibrated before forward")
        pred = self.model(**kwargs)
        pred["y_predset"] = pred["y_prob"].double() >= self.t
        return pred
