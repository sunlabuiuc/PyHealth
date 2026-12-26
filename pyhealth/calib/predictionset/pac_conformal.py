"""Training-conditional (PAC) split conformal prediction sets for multiclass classification.

Split conformal prediction covers a new sample with probability at least ``1 - alpha`` on average over calibration sets; the coverage given one fixed
calibration set fluctuates around that. The PAC (training-conditional) version picks the calibration score so that, with probability at least
``1 - delta`` over the draw of the calibration set, the coverage given that set is at least ``1 - alpha``.

If the ``n`` calibration scores are exchangeable with a test score and have no ties, the coverage of the threshold set at the ``k``-th smallest score is
Beta-distributed, ``Beta(k, n + 1 - k)``. The smallest ``k`` with ``P(Beta(k, n + 1 - k) < 1 - alpha) <= delta`` is used; if no ``k <= n`` qualifies the set
is everything (an infinite threshold).

References:
    Vovk, Vladimir. "Conditional validity of inductive conformal predictors." ACML 2012 (the Beta law of the coverage given the calibration set).
    Park, Sangdon, Osbert Bastani, Nikolai Matni and Insup Lee. "PAC confidence sets for deep neural networks via calibrated prediction." ICLR 2020.
    Angelopoulos, Anastasios and Stephen Bates. "A gentle introduction to conformal prediction and distribution-free uncertainty quantification" (2021),
    Section 3.4, training-conditional coverage.
"""

import numpy as np
import torch
from scipy.stats import beta
from torch.utils.data import IterableDataset

from pyhealth.calib.utils import prepare_numpy_dataset

from .base_conformal import BaseConformal

__all__ = ["PACConformal", "pac_rank"]


def pac_rank(n: int, alpha: float, delta: float) -> int | None:
    """The smallest rank ``k`` whose threshold covers at least ``1 - alpha`` with probability at least ``1 - delta``, or None when none of the ``n`` does.

    Examples:
        >>> pac_rank(1000, 0.1, 0.1) > 900     # more conservative than the split conformal rank ceil(0.9 * 1001) = 901
        True
        >>> pac_rank(10, 0.1, 0.1) is None     # too few calibration scores
        True
    """
    if n < 1:
        return None
    ranks = np.arange(1, n + 1)
    coverage_tail = beta.cdf(1.0 - alpha, ranks, n + 1 - ranks)     # P(coverage of the k-th smallest < 1 - alpha)
    ok = np.nonzero(coverage_tail <= delta)[0]
    return None if len(ok) == 0 else int(ranks[ok[0]])


class PACConformal(BaseConformal):
    """Prediction sets with a probably-approximately-correct coverage guarantee (training-conditional split conformal).

    It subclasses :class:`BaseConformal` on purpose: the scores, the set construction and the argument checks are the
    same method, and only the calibration threshold differs. With probability at least ``1 - delta`` over the calibration
    set, the coverage of the returned sets is at least ``1 - alpha``.

    Args:
        model: A trained multiclass model.
        alpha: Target miscoverage in (0, 1).
        delta: Probability that the calibration set is unlucky. Default 0.1.
        score_type: Non-conformity score, as :class:`BaseConformal`.
        **kwargs: Passed to :class:`BaseConformal`.

    Examples:
        >>> from pyhealth.calib.predictionset import PACConformal
        >>> PACConformal.__mro__[1].__name__
        'BaseConformal'
    """

    def __init__(self, model, alpha: float, delta: float = 0.1, score_type: str = "threshold", **kwargs) -> None:
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)):
            raise TypeError("PACConformal needs one alpha in (0, 1); no class-conditional alphas")
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        if not 0.0 < float(delta) < 1.0:
            raise ValueError(f"delta must be in (0, 1), got {delta}")
        super().__init__(model, float(alpha), score_type=score_type, **kwargs)
        self.delta = float(delta)

    def calibrate(self, cal_dataset: IterableDataset):
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug)
        scores = np.sort(self._compute_nc_scores(data["y_prob"], data["y_true"]))
        rank = pac_rank(len(scores), self.alpha, self.delta)
        threshold = np.inf if rank is None else float(scores[rank - 1])
        self.t = torch.tensor(threshold, device=self.device)
