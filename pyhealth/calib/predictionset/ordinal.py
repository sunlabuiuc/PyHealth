"""Ordinal adaptive prediction sets: contiguous conformal sets for ordered classes.

For disease severity grades (none < mild < moderate < severe), a prediction set such as
{none, severe} is clinically incongruous. Ordinal APS keeps every set a contiguous range of
grades: it starts from the most probable grade and grows outward, each step adding
the more probable of the two neighbouring grades, and conformal calibration picks how far
to grow.

Paper:

    Lu, Charles, Anastasios N. Angelopoulos, and Stuart Pomerantz. "Improving
    Trustworthiness of AI Disease Severity Rating in Medical Imaging with Ordinal
    Conformal Prediction Sets." MICCAI 2022. https://arxiv.org/abs/2207.02238
    (Algorithm 1 for the greedy set, Eq. 6 for the calibration, Theorem 1 and
    Corollary A.1 for the marginal coverage guarantee.)

The set for threshold ``lam`` is built as in the authors' released code
(https://github.com/clu5/lumbar-conformal, ``ordinal_aps_prediction``): ``T = {argmax}``,
``q`` = the probability of that grade; while ``q <= lam`` add the more probable of the grades
just below and just above ``T`` and add its probability to ``q`` (the loop also stops once
``T`` holds every grade). The printed Algorithm 1 starts ``q`` at 0 instead, which would put
at least two grades in every set and cannot give the average sizes of 1.04 to 1.48 that the
paper reports, so the code is followed here. The sets are nested in ``lam``, so a grade is in
the set exactly when its *score*, the value of ``q`` just before the grade is added (0 for the
starting grade), is at most ``lam``. Calibration (Eq. 6) takes ``lam`` as the
``ceil((n + 1)(1 - alpha))``-th smallest score of the true grades; with fewer calibration
samples than that rank allows, ``lam`` is infinite and the set is every grade. The paper
leaves two details open, tie-breaking between equally probable neighbours and between
equally probable starting grades; here the lower grade wins both.

Guarantee (Theorem 1): for exchangeable calibration and test data, the set contains the
true grade with probability at least ``1 - alpha``. It is marginal, not conditional.
"""

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["OrdinalAPS", "ordinal_scores"]


def ordinal_scores(y_prob):
    """Score of every grade: the probability already in the set just before it is added.

    Args:
        y_prob: Array (samples, grades) of predicted probabilities, grades in order.

    Returns:
        Array of the same shape; the starting (most probable) grade has score 0.

    Examples:
        >>> ordinal_scores(np.array([[0.1, 0.5, 0.3, 0.1]])).round(2).tolist()
        [[0.8, 0.0, 0.5, 0.9]]
    """
    prob = np.asarray(y_prob, dtype=np.float64)
    n, k = prob.shape
    rows = np.arange(n)
    low = high = prob.argmax(axis=1)         # ties between starting grades: the lowest
    scores = np.full((n, k), np.inf)
    scores[rows, low] = 0.0
    mass = prob[rows, low]                   # the starting grade counts toward q
    for _ in range(k - 1):
        below, above = low - 1, high + 1
        p_below = np.where(below >= 0, prob[rows, np.clip(below, 0, k - 1)], -1.0)
        p_above = np.where(above < k, prob[rows, np.clip(above, 0, k - 1)], -1.0)
        go_below = p_below >= p_above        # a tie between neighbours: the lower grade
        added = np.where(go_below, below, above)
        scores[rows, added] = mass
        mass = mass + np.where(go_below, p_below, p_above)
        low = np.where(go_below, below, low)
        high = np.where(go_below, high, above)
    return scores


class OrdinalAPS(SetPredictor):
    """Contiguous prediction sets for ordered classes (Lu, Angelopoulos, Pomerantz 2022).

    Args:
        model: A trained binary or multiclass classifier whose classes are ordered. The
            class index must follow the grade order (the default label processor sorts
            labels, which does not do this for names such as "mild" and "severe").
        alpha: Target miscoverage in (0, 1).

    Attributes:
        t: The calibrated threshold ``lam`` (set by :meth:`calibrate`).

    Examples:
        >>> predictor = OrdinalAPS(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset)  # doctest: +SKIP
    """

    def __init__(self, model: BaseModel, alpha: float = 0.1, debug: bool = False, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError("OrdinalAPS only supports binary and multiclass classification")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("alpha must be a single number in (0, 1)")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.alpha = float(alpha)
        self.debug = debug
        self.device = getattr(model, "device", torch.device("cpu"))
        self.t = None

    def calibrate(self, cal_dataset: IterableDataset):
        """Set ``lam`` to the ``ceil((n + 1)(1 - alpha))``-th smallest true-grade score."""
        data = prepare_numpy_dataset(
            self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug
        )
        y_prob = np.asarray(data["y_prob"], dtype=np.float64)
        n = len(y_prob)
        if n == 0:
            raise ValueError("calibration dataset is empty")
        labels = np.asarray(data["y_true"]).reshape(-1).astype(int)
        scores = ordinal_scores(y_prob)[np.arange(n), labels]
        rank = int(np.ceil((n + 1) * (1.0 - self.alpha) - 1e-12))
        self.t = float("inf") if rank > n else float(np.sort(scores)[rank - 1])

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        if self.t is None:
            raise RuntimeError("Model must be calibrated before inference. Call calibrate() first.")
        pred = self.model(**kwargs)
        scores = ordinal_scores(pred["y_prob"].detach().cpu().numpy())
        pred["y_predset"] = torch.as_tensor(scores <= self.t, device=pred["y_prob"].device)
        return pred
