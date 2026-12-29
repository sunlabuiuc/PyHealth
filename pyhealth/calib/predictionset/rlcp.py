"""Randomly localized conformal prediction (RLCP) for multiclass classification.

Paper:
    Hore, Rohan and Rina Foygel Barber. "Conformal prediction with local weights: randomization enables robust guarantees." JRSS-B 2025,
    https://arxiv.org/abs/2310.07850.

For a test point ``x`` the method draws a random "synthetic prototype" ``x_tilde`` from the localization kernel centred at ``x`` (Eq. 15), weights the calibration
scores by that kernel centred at ``x_tilde``, ``w_i = H(X_i, x_tilde) / sum_{j <= n + 1} H(X_j, x_tilde)`` with the test point ``x`` itself getting the weight ``w_{n+1}``,
takes the ``1 - alpha`` quantile of the weighted calibration scores with the mass ``w_{n+1}`` placed at ``+infinity``, and returns every label whose score is at most
that quantile. It is marginally valid (Theorem 1), has relaxed local coverage over balls (Theorem 2) and is robust to covariate shift. The kernel need only be a
density in its second argument (Eq. 12); here the Gaussian kernel ``H(x, x') ~ exp(-||x - x'||^2 / (2 h^2))`` on the model's embedding is used, for which the
prototype is ``x_tilde = x + h * N(0, I)``. Any bandwidth ``h`` fixed in advance gives the guarantee; smaller ``h`` localizes more and needs more calibration data (the paper takes ``h -> 0``
with ``h n^{1/d} -> infinity``). :class:`RLCP` sets ``h`` from the calibration embeddings, so for it the guarantee holds approximately.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.scores import (
    SUPPORTED_SCORE_TYPES,
    all_class_nc_scores,
    true_class_nc_scores,
)
from pyhealth.calib.randomness import RowStream
from pyhealth.calib.utils import extract_embeddings, prepare_numpy_dataset
from pyhealth.models import BaseModel

__all__ = ["RLCP", "rlcp_threshold", "rlcp_thresholds"]


def rlcp_thresholds(scores: np.ndarray, embeddings: np.ndarray, test_embeddings: np.ndarray, alpha: float, bandwidth: float, noise: np.ndarray) -> np.ndarray:
    """The RLCP thresholds of a batch of test points (Eq. 15), vectorised.

    Args:
        scores: Calibration nonconformity scores ``[n]``.
        embeddings: Calibration embeddings ``[n, d]``.
        test_embeddings: The test points' embeddings ``[B, d]``.
        alpha: Miscoverage level.
        bandwidth: Gaussian kernel bandwidth ``h``.
        noise: Standard normal draws ``[B, d]`` giving the random prototypes ``x + h * noise``.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> rlcp_thresholds(np.array([0.1, 0.2, 0.3]), np.zeros((3, 2)), np.zeros((1, 2)), 0.5, 1.0, rng.standard_normal((1, 2))) <= 0.3
        array([ True])
    """
    scores = np.asarray(scores, dtype=np.float64)
    embeddings = np.asarray(embeddings, dtype=np.float64)
    tests = np.atleast_2d(np.asarray(test_embeddings, dtype=np.float64))
    prototypes = tests + bandwidth * np.asarray(noise, dtype=np.float64)
    order = np.argsort(scores, kind="stable")
    sorted_scores = scores[order]
    sorted_embeddings = embeddings[order]
    # squared distance of every calibration point (and of the test point itself) to the prototype
    cal_sq = (np.sum(sorted_embeddings ** 2, axis=1)[None, :] + np.sum(prototypes ** 2, axis=1)[:, None] - 2.0 * prototypes @ sorted_embeddings.T)
    cal_sq = np.maximum(cal_sq, 0.0)
    test_sq = np.sum((tests - prototypes) ** 2, axis=1)                      # = h^2 |noise|^2
    log_cal = -cal_sq / (2.0 * bandwidth ** 2)
    log_test = -test_sq / (2.0 * bandwidth ** 2)
    shift = np.maximum(log_cal.max(axis=1), log_test)
    weights = np.exp(log_cal - shift[:, None])
    total = weights.sum(axis=1) + np.exp(log_test - shift)
    cumulative = np.cumsum(weights, axis=1)
    reached = cumulative >= (1.0 - alpha) * total[:, None] - 1e-12 * total[:, None]      # the first score whose weighted mass reaches 1 - alpha
    first = np.argmax(reached, axis=1)
    found = reached[np.arange(len(tests)), first]
    return np.where(found, sorted_scores[first], np.inf)


def rlcp_threshold(
    scores: np.ndarray, embeddings: np.ndarray, test_embedding: np.ndarray, alpha: float, bandwidth: float, rng: np.random.Generator
) -> float:
    """The RLCP threshold of one test point (Eq. 15).

    Args:
        scores: Calibration nonconformity scores ``[n]``.
        embeddings: Calibration embeddings ``[n, d]``.
        test_embedding: The test point's embedding ``[d]``.
        alpha: Miscoverage level.
        bandwidth: Gaussian kernel bandwidth ``h``.
        rng: Source of the random prototype.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> rlcp_threshold(np.array([0.1, 0.2, 0.3]), np.zeros((3, 2)), np.zeros(2), 0.5, 1.0, rng) <= 0.3
        True
    """
    test_embedding = np.asarray(test_embedding, dtype=np.float64)
    noise = rng.standard_normal((1,) + test_embedding.shape)
    return float(rlcp_thresholds(scores, embeddings, test_embedding[None], alpha, bandwidth, noise)[0])


class RLCP(SetPredictor):
    """Randomly localized conformal prediction sets (Hore and Barber 2025), see the module description.

    Paper: Hore and Barber, "Conformal prediction with local weights: randomization enables robust guarantees", JRSS-B 2025,
    https://arxiv.org/abs/2310.07850.

    The guarantee is exact for a bandwidth fixed in advance. Here the bandwidth is ``bandwidth_scale`` times the median distance between
    calibration embeddings, so it depends on the calibration data and the guarantee is approximate.

    Args:
        model: A trained binary or multiclass model that returns embeddings (``embed=True``).
        alpha: Target miscoverage in (0, 1).
        bandwidth_scale: The Gaussian bandwidth as a multiple of the median distance between two calibration embeddings. Default 0.5.
        score_type: Nonconformity score, as :class:`BaseConformal`.
        random_state: Seed of the random prototypes and of the randomized scores.
        debug: Calibrate on every tenth batch of 32 rows only.
        raps_lambda, raps_kreg: Penalty and first penalised rank of ``score_type="raps"``.
        saps_lambda: Rank weight of ``score_type="saps"``.

    A test row's prototype depends on how many rows were predicted since the last ``eval()``, so its set depends on the order of calls.

    Examples:
        >>> from pyhealth.calib.predictionset import RLCP
        >>> RLCP.__mro__[1].__name__
        'SetPredictor'
    """

    def __init__(self, model: BaseModel, alpha: float, bandwidth_scale: float = 0.5, score_type: str = "threshold",
                 random_state: int | None = None, debug: bool = False, raps_lambda: float = 0.1, raps_kreg: int = 1, saps_lambda: float = 0.1, **kwargs) -> None:
        super().__init__(model, **kwargs)
        if self.model.mode != "multiclass":
            raise NotImplementedError("RLCP supports binary and multiclass classification")
        if score_type not in SUPPORTED_SCORE_TYPES:
            raise ValueError(f"Unknown score_type: {score_type!r}. Supported: {SUPPORTED_SCORE_TYPES}.")
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if not float(bandwidth_scale) > 0:
            raise ValueError("bandwidth_scale must be positive")
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.device = model.device
        self.debug = debug
        self.alpha = float(alpha)
        self.bandwidth_scale = float(bandwidth_scale)
        self.score_type = score_type
        self.raps_lambda, self.raps_kreg, self.saps_lambda = raps_lambda, raps_kreg, saps_lambda
        self.rng = RowStream(random_state)
        self._prototype_seed = np.random.SeedSequence(random_state).entropy
        self._prototype_rng = np.random.default_rng(self._prototype_seed)
        self.cal_embeddings_ = None
        self.cal_scores_ = None
        self.bandwidth_ = None

    def calibrate(self, cal_dataset: IterableDataset, cal_embeddings=None, batch_size: int = 32) -> None:
        """Store the calibration scores and embeddings and set the bandwidth."""
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"], debug=self.debug)
        if cal_embeddings is None:
            cal_embeddings = extract_embeddings(self.model, cal_dataset, batch_size=batch_size, device=self.device)
        embeddings = np.atleast_2d(np.asarray(cal_embeddings, dtype=np.float64))
        if self.debug and len(embeddings) != len(data["y_prob"]):
            # the outputs above come from every tenth batch of 32 rows: keep those rows
            embeddings = embeddings[(np.arange(len(embeddings)) // 32) % 10 == 0]
        if len(embeddings) != len(data["y_prob"]):
            raise ValueError("cal_embeddings must have one row per calibration sample")
        self.rng.reset("cal")
        self.cal_scores_ = np.asarray(
            true_class_nc_scores(data["y_prob"], data["y_true"], score_type=self.score_type, rng=self.rng,
                                 raps_lambda=self.raps_lambda, raps_kreg=self.raps_kreg, saps_lambda=self.saps_lambda), dtype=np.float64)
        self.cal_embeddings_ = embeddings
        rng = np.random.default_rng(0)
        pairs = rng.integers(0, len(embeddings), size=(min(2000, len(embeddings) ** 2), 2))
        distances = np.linalg.norm(embeddings[pairs[:, 0]] - embeddings[pairs[:, 1]], axis=1)
        distances = distances[distances > 0]
        self.bandwidth_ = self.bandwidth_scale * float(np.median(distances)) if len(distances) else 1.0

    def train(self, mode: bool = True):
        """Entering evaluation mode restarts the random prototypes.

        With ``score_type="threshold"`` repeated passes then return identical sets. The randomized scores (``aps``, ``raps``, ``saps``) draw
        new noise on every pass, so their sets can differ between passes.
        """
        super().train(mode)
        if not mode:
            self.rng.reset("inf")
            self._prototype_rng = np.random.default_rng(self._prototype_seed)
        return self

    def _predict(self, **kwargs) -> dict[str, torch.Tensor]:
        if self.cal_scores_ is None:
            raise RuntimeError("RLCP must be calibrated before inference. Call calibrate() first.")
        pred = self.model(**{**kwargs, "embed": True})
        if "embed" not in pred:
            raise ValueError(f"Model {type(self.model).__name__} does not return embeddings; it must support embed=True.")
        test = np.atleast_2d(pred["embed"].detach().cpu().numpy().astype(np.float64))
        y_prob = pred["y_prob"].detach().cpu().numpy()
        scores = all_class_nc_scores(y_prob, score_type=self.score_type, rng=self.rng, raps_lambda=self.raps_lambda,
                                     raps_kreg=self.raps_kreg, saps_lambda=self.saps_lambda)
        thresholds = np.concatenate([
            rlcp_thresholds(self.cal_scores_, self.cal_embeddings_, test[i:i + 256], self.alpha, self.bandwidth_,
                            self._prototype_rng.standard_normal(test[i:i + 256].shape))
            for i in range(0, len(test), 256)])
        pred["y_predset"] = torch.as_tensor(scores <= thresholds[:, None], device=pred["y_prob"].device)
        pred.pop("embed", None)
        return pred
