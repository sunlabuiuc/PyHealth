"""CoDrug: conformal prediction under covariate shift with kernel density ratios.

Paper:
    Laghuvarapu, Siddhartha, Zhen Lin, and Jimeng Sun. "CoDrug: Conformal Drug
    Property Prediction with Density Estimation under Covariate Shift." Advances in
    Neural Information Processing Systems 36 (2023).

The paper weights the calibration scores by a kernel density ratio
``w(x) = p_test(x) / p_cal(x)`` (Eq. 21) estimated on a model's prediction logits or
features, with each bandwidth chosen by 10-fold cross-validation (appendix B.4:
25 values from ``10^-1.3`` to ``10^1``, highest held-out log probability). The
prediction set of a test point ``x`` uses the weighted quantile in which ``x`` carries
its own weight ``w(x)`` at infinity (Eq. 22 and 23), the rule of Tibshirani et al.
(2019, Corollary 1), so every test point has its own threshold.
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.utils import extract_embeddings, prepare_numpy_dataset

__all__ = ["CoDrug", "log_density", "select_bandwidth"]

PAPER_GRID = tuple(np.logspace(-1.3, 1.0, 25))
_ENTRIES = 2**26


def _as_tensor(values, device) -> torch.Tensor:
    dtype = torch.float64 if torch.device(device).type == "cpu" else torch.float32
    return torch.as_tensor(np.asarray(values), dtype=dtype, device=device)


def _squared_distances(query: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    return (
        (query * query).sum(1)[:, None]
        + (reference * reference).sum(1)[None, :]
        - 2.0 * query @ reference.T
    ).clamp_min_(0.0)


def _normaliser(dimension: int, bandwidth: float) -> float:
    return dimension * float(np.log(bandwidth)) + 0.5 * dimension * float(np.log(2 * np.pi))


def log_density(
    query: np.ndarray, reference: np.ndarray, bandwidth: float, device: str = "cpu"
) -> np.ndarray:
    """Log of a Gaussian kernel density estimate with the given bandwidth.

    Args:
        query: Points at which to evaluate, shape ``(k, d)``.
        reference: Points the estimate is built from, shape ``(n, d)``.
        bandwidth: Standard deviation of the Gaussian kernel.
        device: Torch device on which to compute.

    Returns:
        ``log (1/n) sum_i N(query; reference_i, bandwidth^2 I)``, shape ``(k,)``.

    Examples:
        >>> reference = np.zeros((4, 1))
        >>> round(float(log_density(np.zeros((1, 1)), reference, 1.0)[0]), 4)
        -0.9189
    """
    q, r = _as_tensor(query, device), _as_tensor(reference, device)
    step = max(1, _ENTRIES // max(len(r), 1))
    out = [
        torch.logsumexp(-_squared_distances(q[i : i + step], r) / (2.0 * bandwidth**2), dim=1)
        for i in range(0, len(q), step)
    ]
    values = torch.cat(out) - float(np.log(len(r))) - _normaliser(r.shape[1], bandwidth)
    return values.double().cpu().numpy()


def select_bandwidth(
    features: np.ndarray,
    grid: Sequence[float] | None = None,
    folds: int = 10,
    random_state: int | None = None,
    device: str = "cpu",
) -> float:
    """Choose the bandwidth by k-fold cross-validation (appendix B.4).

    Each candidate is scored by the average over the folds of the mean log
    probability the density, fitted on the other folds, gives the held-out fold;
    the best candidate is returned.

    Args:
        features: The sample the density is fitted to, shape ``(n, d)``.
        grid: Candidate bandwidths (default: 25 values from 10^-1.3 to 10^1).
        folds: Number of folds (10 in the paper).
        random_state: Seed of the fold assignment.
        device: Torch device on which to compute.

    Returns:
        The selected bandwidth.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> bandwidth = select_bandwidth(rng.normal(size=(200, 1)), folds=5, random_state=0)
        >>> 0.05 <= bandwidth <= 10.0
        True
    """
    grid = np.asarray(PAPER_GRID if grid is None else grid, dtype=np.float64)
    x = _as_tensor(features, device)
    n, d = x.shape
    if n < folds:
        raise ValueError(f"need at least {folds} points for {folds}-fold cross-validation")
    fold = torch.as_tensor(
        np.random.default_rng(random_state).permutation(n) % folds, device=device
    )
    sizes = torch.bincount(fold, minlength=folds)
    held_in = (n - sizes[fold]).to(x.dtype)  # points a held-out row is fitted on
    totals = torch.zeros(len(grid), folds, dtype=torch.float64, device=device)
    step = max(1, _ENTRIES // n)
    for start in range(0, n, step):
        stop = min(start + step, n)
        squared = _squared_distances(x[start:stop], x)
        squared[fold[start:stop][:, None] == fold[None, :]] = float("inf")
        for k, h in enumerate(grid):
            value = torch.logsumexp(-squared / (2.0 * h * h), dim=1) - torch.log(
                held_in[start:stop]
            )
            value = value.double() - _normaliser(d, h)
            totals[k].index_add_(0, fold[start:stop], value)
    scores = (totals / sizes.double()[None, :]).mean(1)
    return float(grid[int(torch.argmax(scores))])


def _pointwise_thresholds(
    sorted_scores: np.ndarray, cumulative: np.ndarray, test_weights: np.ndarray, alpha: float
) -> np.ndarray:
    """Threshold of every test point from its own weight (Tibshirani et al. Cor. 1).

    Scores are conformities (larger is better) sorted ascending, ``cumulative`` is
    the running sum of their weights. The test point's reserved mass sits below
    every score, so the threshold is the largest score with at most
    ``alpha * (total + w) - w`` calibration weight strictly below it, and ``-inf``
    when that allowance is negative.

    Examples:
        >>> scores = np.array([0.1, 0.2, 0.3, 0.4])
        >>> cumulative = np.cumsum(np.ones(4))
        >>> _pointwise_thresholds(scores, cumulative, np.array([1.0, 100.0]), 0.5).tolist()
        [0.2, -inf]
    """
    allowance = alpha * (cumulative[-1] + test_weights) - test_weights
    index = np.minimum(np.searchsorted(cumulative, allowance, side="right"), len(sorted_scores) - 1)
    return np.where(allowance < 0, -np.inf, sorted_scores[index])


class CoDrug(SetPredictor):
    """Prediction sets under covariate shift with CoDrug's kernel density weights.

    The calibration and test densities are Gaussian kernel density estimates of the
    chosen model output, each with its own cross-validated bandwidth. The weight of a
    point is the ratio of the test to the calibration density, and each test point
    gets the threshold of Tibshirani et al.'s weighted conformal rule with its own
    weight. The test inputs (without labels) are used before prediction.

    :class:`~pyhealth.calib.predictionset.covariate.CovariateLabel` applies the same per-point weighted threshold
    to weights from densities of embeddings with a rule-of-thumb bandwidth, or from densities the caller supplies.
    This class is the method as the CoDrug paper specifies it: bandwidths chosen by cross-validation for each
    density, and densities on logits or embeddings. It is a separate class so neither method's defaults change
    the other.

    The paper builds the densities on prediction logits (two-dimensional) or on
    penultimate-layer features (eight-dimensional). ``input="logit"`` uses the log
    class probabilities, the logits up to a per-point constant that a softmax
    ignores; ``input="embed"`` uses the model's embeddings. The paper does not name
    its kernel or say whether the calibration point is left out of its own density
    (Eq. 18 is a plain sum); this uses a Gaussian kernel and the plain sum.

    Args:
        model: A trained binary or multiclass classification model.
        alpha: Miscoverage level in ``(0, 1)``.
        input: ``"logit"`` or ``"embed"``.
        folds: Cross-validation folds (10 in the paper).
        bandwidth_grid: Candidate bandwidths (default: 25 values, 10^-1.3 to 10^1).
        random_state: Seed of the cross-validation folds.
        device: Torch device for the density computations (default: the model's).

    Examples:
        >>> from pyhealth.calib.predictionset.covariate import CoDrug
        >>> predictor = CoDrug(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, test_dataset=test_dataset)  # doctest: +SKIP
        >>> predictor.eval()(**batch)["y_predset"].shape  # doctest: +SKIP
        torch.Size([8, 3])
    """

    def __init__(
        self,
        model,
        alpha: float = 0.1,
        input: str = "logit",
        folds: int = 10,
        bandwidth_grid: Sequence[float] | None = None,
        random_state: int | None = None,
        device: str | None = None,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if isinstance(alpha, np.ndarray) and alpha.ndim == 0:
            alpha = alpha.item()
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if input not in ("logit", "embed"):
            raise ValueError(f"input must be 'logit' or 'embed', got {input!r}")
        if getattr(model, "mode", None) not in ("multiclass", "binary"):
            raise NotImplementedError("CoDrug builds sets for binary and multiclass models")
        self.alpha = float(alpha)
        self.input = input
        self.folds = int(folds)
        self.bandwidth_grid = bandwidth_grid
        self.random_state = random_state
        self.density_device = device
        self.bandwidths_ = None
        self._reference = None

    def _device(self) -> str:
        if self.density_device is not None:
            return str(self.density_device)
        try:
            return str(next(self.model.parameters()).device)
        except (AttributeError, StopIteration):
            return "cpu"

    @staticmethod
    def _logits(y_prob: np.ndarray) -> np.ndarray:
        return np.log(np.clip(np.asarray(y_prob, dtype=np.float64), 1e-12, 1.0))

    def calibrate(
        self,
        cal_dataset: IterableDataset,
        test_dataset: IterableDataset | None = None,
        cal_embeddings: np.ndarray | None = None,
        test_embeddings: np.ndarray | None = None,
        bandwidths: tuple[float, float] | None = None,
        batch_size: int = 32,
    ) -> None:
        """Fit both densities, weight the calibration scores and store them.

        Args:
            cal_dataset: Labelled calibration data.
            test_dataset: Unlabelled test data the test density is fitted to.
            cal_embeddings: Embeddings of the calibration data (``input="embed"``).
            test_embeddings: Embeddings of the test data (``input="embed"``).
            bandwidths: ``(calibration, test)`` bandwidths chosen earlier with
                :func:`select_bandwidth`; cross-validation is skipped when given.
            batch_size: Batch size of any embedding extraction.
        """
        self.model.eval()  # dropout would make the calibration scores random
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"])
        y_prob, y_true = data["y_prob"], np.asarray(data["y_true"]).astype(int)
        if self.input == "logit":
            if test_dataset is None:
                raise ValueError("CoDrug needs test_dataset to fit the test density")
            f_cal = self._logits(y_prob)
            f_test = self._logits(
                prepare_numpy_dataset(self.model, test_dataset, ["y_prob"])["y_prob"]
            )
        else:
            f_cal = cal_embeddings
            f_test = test_embeddings
            if f_cal is None:
                f_cal = extract_embeddings(self.model, cal_dataset, batch_size)
            if f_test is None:
                if test_dataset is None:
                    raise ValueError("CoDrug needs test_dataset or test_embeddings")
                f_test = extract_embeddings(self.model, test_dataset, batch_size)
        f_cal, f_test = np.asarray(f_cal, np.float64), np.asarray(f_test, np.float64)

        device = self._device()
        if bandwidths is None:
            bandwidths = (
                select_bandwidth(f_cal, self.bandwidth_grid, self.folds, self.random_state, device),
                select_bandwidth(f_test, self.bandwidth_grid, self.folds, self.random_state, device),
            )
        self.bandwidths_ = tuple(float(h) for h in bandwidths)
        self._reference = (f_cal, f_test)

        log_weights = log_density(f_cal, f_test, self.bandwidths_[1], device) - log_density(
            f_cal, f_cal, self.bandwidths_[0], device
        )
        self._shift = float(log_weights.max())  # weights are used up to a constant
        weights = np.exp(log_weights - self._shift)
        scores = y_prob[np.arange(len(y_true)), y_true].astype(np.float64)
        order = np.argsort(scores, kind="stable")
        self._sorted_scores = scores[order]
        self._cumulative = np.cumsum(weights[order])
        self.weights_ = weights

    def _predict(self, test_embeddings: np.ndarray | None = None, **kwargs) -> dict:
        if self._reference is None:
            raise RuntimeError("Must call calibrate() before forward().")
        pred = self.model(**kwargs)
        y_prob = pred["y_prob"].detach().cpu().numpy()
        if self.input == "logit":
            features = self._logits(y_prob)
        else:
            if test_embeddings is None:
                raise ValueError("input='embed' needs the test embeddings of each batch")
            features = np.asarray(test_embeddings, dtype=np.float64)
            if len(features) != len(y_prob):
                raise ValueError("test_embeddings must have one row per example")
        device = self._device()
        log_ratio = log_density(features, self._reference[1], self.bandwidths_[1], device) - log_density(
            features, self._reference[0], self.bandwidths_[0], device
        )
        test_weights = np.exp(np.clip(log_ratio - self._shift, -700.0, 700.0))
        thresholds = _pointwise_thresholds(
            self._sorted_scores, self._cumulative, test_weights, self.alpha
        )
        pred["y_predset"] = torch.as_tensor(
            y_prob.astype(np.float64) >= thresholds[:, None], device=pred["y_prob"].device
        )
        return pred
