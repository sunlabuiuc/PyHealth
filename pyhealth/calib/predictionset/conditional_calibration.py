"""Conformal prediction with conditional guarantees over a finite-dimensional function class (Gibbs, Cherian and Candes) for multiclass classification.

Paper:
    Gibbs, Isaac, John J. Cherian and Emmanuel J. Candes. "Conformal prediction with conditional guarantees." JRSS-B 2025, https://arxiv.org/abs/2305.12616.

Target (Eq. 2.3): ``E[f(X)(1{Y in C(X)} - (1 - alpha))] = 0`` for every ``f`` in the class ``F = {Phi(.)^T beta}``; with ``Phi = 1`` this is split conformal and with group
indicators it is group-conditional coverage. For a test point and a candidate score ``S`` the augmented quantile regression (Eq. 2.4) with the pinball loss is fitted on the
``n`` calibration pairs plus ``(X_{n+1}, S)``; its dual (Eqs. 4.1-4.2, no regularization) is the linear program

    maximize  sum_{i <= n} eta_i S_i + eta_{n+1} S    subject to   sum_{i <= n+1} eta_i Phi(X_i) = 0,   -alpha <= eta_i <= 1 - alpha,

and ``S`` is kept in the set when the dual variable ``eta_{n+1}`` is below the cutoff (Eq. 4.3; ``1 - alpha``, or a uniform draw ``U`` on ``[-alpha, 1 - alpha]`` in the randomized
version of Section 4, which gives exact coverage without continuity and is used here because classification scores are discrete). ``eta_{n+1}`` is non-decreasing in ``S``
(Theorem 4), so the set is ``{y : S(x, y) <= S*}`` and the largest admissible candidate score ``S*`` is found by bisection over the ``K`` class scores.

Cost: a few linear programs of size ``n + 1`` per test point; intended for calibration sets of up to a few thousand samples.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linprog
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.calib.randomness import RowStream
from pyhealth.calib.utils import prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["ConditionalCalibration", "dual_variable", "features"]


def features(y_prob: np.ndarray, kind: str = "confidence") -> np.ndarray:
    """The covariates ``Phi(x)`` the guarantee is conditional on, from predicted probabilities.

    ``"confidence"``: intercept, top-1 probability and the entropy of the probabilities (d = 3). ``"probs"``: intercept and the first ``K - 1`` probabilities.

    Examples:
        >>> features(np.array([[0.7, 0.3]])).shape
        (1, 3)
        >>> features(np.array([[0.2, 0.3, 0.5]]), "probs").shape
        (1, 3)
    """
    y_prob = np.asarray(y_prob, dtype=np.float64)
    ones = np.ones((len(y_prob), 1))
    if kind == "confidence":
        entropy = -np.sum(y_prob * np.log(np.clip(y_prob, 1e-12, 1.0)), axis=1, keepdims=True)
        return np.hstack([ones, y_prob.max(axis=1, keepdims=True), entropy])
    if kind == "probs":
        return np.hstack([ones, y_prob[:, :-1]])
    raise ValueError(f"features must be 'confidence' or 'probs', got {kind!r}")


def dual_variable(cal_scores: np.ndarray, cal_phi: np.ndarray, test_phi: np.ndarray, score: float, alpha: float) -> float:
    """``eta_{n+1}`` of the dual program for the candidate ``score`` at a test point with covariates ``test_phi`` (Eqs. 4.1-4.2 with no penalty).

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> s = rng.uniform(size=50); phi = np.ones((50, 1))
        >>> bool(dual_variable(s, phi, np.ones(1), 10.0, 0.1) > 0.89)     # a very large score: the intercept-only dual is 1 - alpha
        True
    """
    n = len(cal_scores)
    c = -np.concatenate([cal_scores, [score]])                       # maximise -> minimise the negative
    a_eq = np.vstack([cal_phi, test_phi[None]]).T                      # d x (n + 1)
    # The program is always feasible (eta = 0) and bounded, so a failure is numerical (nearly collinear covariates): try other solver settings.
    for method, options in (("highs-ds", {}), ("highs-ds", {"presolve": False}), ("highs-ipm", {})):
        result = linprog(c, A_eq=a_eq, b_eq=np.zeros(a_eq.shape[0]), bounds=[(-alpha, 1.0 - alpha)] * (n + 1), method=method, options=options)
        if result.status == 0:
            return float(result.x[-1])
    raise RuntimeError(f"the dual program failed: {result.message}")


class ConditionalCalibration(SetPredictor):
    """Prediction sets with coverage conditional on a finite-dimensional function class (Gibbs, Cherian and Candes), see the module description.

    Args:
        model: A trained binary or multiclass model.
        alpha: Target miscoverage in (0, 1).
        features: ``"confidence"`` (default) or ``"probs"``, the covariates of the function class.
        score_type: Nonconformity score, as :class:`BaseConformal`.
        random_state: Seed of the randomization ``U`` and of randomized scores.
        debug: Process fewer samples.

    Examples:
        >>> from pyhealth.calib.predictionset import ConditionalCalibration
        >>> ConditionalCalibration.__mro__[1].__name__
        'SetPredictor'
    """

    def __init__(self, model: BaseModel, alpha: float, features: str = "confidence", score_type: str = "threshold",
                 random_state: int | None = None, debug: bool = False, raps_lambda: float = 0.1, raps_kreg: int = 1, saps_lambda: float = 0.1, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError("ConditionalCalibration supports binary and multiclass classification")
        if score_type not in SUPPORTED_SCORE_TYPES:
            raise ValueError(f"Unknown score_type: {score_type!r}. Supported: {SUPPORTED_SCORE_TYPES}.")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if features not in ("confidence", "probs"):
            raise ValueError("features must be 'confidence' or 'probs'")
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.feature_kind = features
        self.score_type = score_type
        self.raps_lambda, self.raps_kreg, self.saps_lambda = raps_lambda, raps_kreg, saps_lambda
        self.rng = RowStream(random_state)
        self._u_seed = np.random.SeedSequence(random_state).entropy
        self._u_rng = np.random.default_rng(self._u_seed)
        self.cal_scores_ = None
        self.cal_phi_ = None

    def calibrate(self, cal_dataset: IterableDataset) -> None:
        """Store the calibration scores and covariates."""
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug)
        self.rng.reset("cal")
        self.cal_scores_ = np.asarray(
            true_class_nc_scores(data["y_prob"], data["y_true"], score_type=self.score_type, rng=self.rng,
                                 raps_lambda=self.raps_lambda, raps_kreg=self.raps_kreg, saps_lambda=self.saps_lambda), dtype=np.float64)
        self.cal_phi_ = features(data["y_prob"], self.feature_kind)

    def _set_row(self, class_scores: np.ndarray, phi: np.ndarray, cutoff: float) -> np.ndarray:
        """Labels whose score is at most the largest candidate with ``eta_{n+1} < cutoff`` (monotone in the score, Theorem 4)."""
        order = np.argsort(class_scores)
        candidates = class_scores[order]
        low, high = -1, len(candidates)              # candidates[:low + 1] admissible, candidates[high:] not
        while high - low > 1:
            mid = (low + high) // 2
            if dual_variable(self.cal_scores_, self.cal_phi_, phi, float(candidates[mid]), self.alpha) < cutoff:
                low = mid
            else:
                high = mid
        keep = np.zeros(len(class_scores), dtype=bool)
        if low >= 0:
            keep[order[: low + 1]] = True
            keep |= class_scores <= candidates[low]          # ties with the admissible score
        return keep

    def train(self, mode: bool = True):
        """Entering evaluation mode restarts the inference randomness, so passes repeat."""
        super().train(mode)
        if not mode:
            self.rng.reset("inf")
            self._u_rng = np.random.default_rng(self._u_seed)
        return self

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        if self.cal_scores_ is None:
            raise RuntimeError("ConditionalCalibration must be calibrated before inference. Call calibrate() first.")
        pred = self.model(**kwargs)
        y_prob = pred["y_prob"].detach().cpu().numpy()
        scores = all_class_nc_scores(y_prob, score_type=self.score_type, rng=self.rng, raps_lambda=self.raps_lambda,
                                     raps_kreg=self.raps_kreg, saps_lambda=self.saps_lambda)
        phi = features(y_prob, self.feature_kind)
        rows = []
        for i in range(len(y_prob)):
            cutoff = float(self._u_rng.uniform(-self.alpha, 1.0 - self.alpha))      # the randomized set of Section 4
            rows.append(self._set_row(scores[i], phi[i], cutoff))
        pred["y_predset"] = torch.as_tensor(np.asarray(rows), device=pred["y_prob"].device)
        return pred
