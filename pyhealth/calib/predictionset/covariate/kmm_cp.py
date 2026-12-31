"""KMM-CP: conformal prediction under covariate shift by kernel mean matching.

Paper:
    Laghuvarapu, Siddhartha, Rohan Deb, and Jimeng Sun. "KMM-CP: Practical Conformal
    Prediction under Covariate Shift via Selective Kernel Mean Matching." arXiv
    2603.26415 (2026).

This module implements the paper's Algorithms 1 and 2, and its selective extension (``selective=True``):
KMM weights between the calibration and test embeddings (weight bound ``B = 30``,
Gaussian kernel whose bandwidth is the multiple of the median distance that
maximises the standardised MMD), normalised calibration weights, and one weighted
quantile of the nonconformity scores ``1 - p_y`` shared by all test points. With
``mondrian=True`` the weights are normalised and the quantile is taken within each
class, and a test point uses the quantile of its predicted class (Algorithm 2).
"""

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import IterableDataset

from pyhealth.calib.base_classes import SetPredictor
from pyhealth.calib.predictionset.covariate.kmm import kmm_weights, skmm_weights
from pyhealth.calib.utils import extract_embeddings, prepare_numpy_dataset

__all__ = ["KMMCP", "kmm_cp_weights", "select_bandwidth", "weighted_quantile"]

PAPER_MULTIPLIERS = (0.01, 0.1, 0.5, 1.0, 2.0)


def _gaussian(a: np.ndarray, b: np.ndarray, bandwidth: float) -> np.ndarray:
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2.0 * a @ b.T
    return np.exp(-np.maximum(squared, 0.0) / (2.0 * bandwidth**2))


def select_bandwidth(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    multipliers: Sequence[float] = PAPER_MULTIPLIERS,
    permutations: int = 100,
    max_points: int = 1000,
    random_state: int | None = None,
) -> float:
    """Pick the Gaussian bandwidth the paper's way (appendix E.5).

    The candidates are ``multipliers`` times the median pairwise distance between
    calibration and test embeddings. The chosen one maximises the standardised
    MMD: the squared MMD between the two samples, z-scored against its values
    when the calibration and test labels are permuted. The paper does not state
    how many points or permutations it uses; this uses at most ``max_points`` of
    each sample and ``permutations`` permutations.

    Args:
        cal_embeddings: Calibration embeddings, shape ``(n, d)``.
        test_embeddings: Test embeddings, shape ``(m, d)``.
        multipliers: Multiples of the median distance to compare.
        permutations: Label permutations for the z-score.
        max_points: Largest number of points taken from each sample.
        random_state: Seed of the subsampling and permutations.

    Returns:
        The selected bandwidth.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> cal, test = rng.normal(size=(60, 3)), rng.normal(1.0, 1.0, size=(60, 3))
        >>> bandwidth = select_bandwidth(cal, test, permutations=20, random_state=0)
        >>> bandwidth > 0
        True
    """
    rng = np.random.default_rng(random_state)
    x = np.asarray(cal_embeddings, dtype=np.float64)
    z = np.asarray(test_embeddings, dtype=np.float64)
    x = x[rng.permutation(len(x))[:max_points]]
    z = z[rng.permutation(len(z))[:max_points]]
    n, m = len(x), len(z)
    pooled = np.concatenate([x, z])
    squared = (
        (pooled**2).sum(1)[:, None] + (pooled**2).sum(1)[None, :] - 2.0 * pooled @ pooled.T
    )
    squared = np.maximum(squared, 0.0)
    median = float(np.sqrt(np.median(squared[:n, n:])))
    if not median > 0:
        raise ValueError("the calibration and test embeddings are all identical")
    labels = [rng.permutation(n + m) < n for _ in range(permutations)]
    observed = np.arange(n + m) < n

    def mmd(kernel, in_cal):
        a, b = in_cal, ~in_cal
        return (
            kernel[np.ix_(a, a)].mean()
            + kernel[np.ix_(b, b)].mean()
            - 2.0 * kernel[np.ix_(a, b)].mean()
        )

    best, best_score = None, -np.inf
    for multiplier in multipliers:
        bandwidth = multiplier * median
        kernel = np.exp(-squared / (2.0 * bandwidth**2))
        null = np.array([mmd(kernel, in_cal) for in_cal in labels])
        spread = null.std()
        score = (mmd(kernel, observed) - null.mean()) / spread if spread > 0 else -np.inf
        if score > best_score:
            best, best_score = bandwidth, score
    return float(best if best is not None else median)


def kmm_cp_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    weight_bound: float = 30.0,
    multipliers: Sequence[float] = PAPER_MULTIPLIERS,
    eps: float | None = None,
    permutations: int = 100,
    random_state: int | None = None,
    device: str | None = None,
) -> tuple[np.ndarray, float]:
    """KMM weights of the calibration points with the paper's bandwidth rule.

    Args:
        cal_embeddings: Calibration embeddings, shape ``(n, d)``.
        test_embeddings: Test embeddings, shape ``(m, d)``.
        weight_bound: Largest weight ``B`` (30 in the paper).
        multipliers: Candidate multiples of the median distance.
        eps: Slack of the mean weight around 1; default as in
            :func:`kmm_weights`. The paper only requires ``eps < 1``.
        permutations: Permutations of the bandwidth criterion.
        random_state: Seed of the bandwidth criterion.
        device: Torch device on which to solve (default: NumPy on the CPU).

    Returns:
        ``(weights, bandwidth)``.

    Examples:
        >>> rng = np.random.default_rng(0)
        >>> cal, test = rng.normal(size=(40, 2)), rng.normal(0.5, 1.0, size=(40, 2))
        >>> weights, bandwidth = kmm_cp_weights(cal, test, permutations=10, random_state=0)
        >>> weights.shape, bool(weights.max() <= 30.0)
        ((40,), True)
    """
    bandwidth = select_bandwidth(
        cal_embeddings, test_embeddings, multipliers, permutations, random_state=random_state
    )
    weights = kmm_weights(
        cal_embeddings,
        test_embeddings,
        bandwidth=bandwidth,
        B=weight_bound,
        eps=eps,
        device=device,
    )
    return weights, bandwidth


def skmm_cp_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    weight_bound: float = 30.0,
    multipliers: Sequence[float] = PAPER_MULTIPLIERS,
    eps: float | None = None,
    permutations: int = 100,
    random_state: int | None = None,
    device: str | None = None,
    tau: float = 0.5,
    keep_threshold: float = 0.2,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Selective KMM-CP (Laghuvarapu, Deb, and Sun 2026, Algorithm 1, steps 4-10).

    The joint problem of :func:`~pyhealth.calib.predictionset.covariate.kmm.skmm_weights`
    scores every test point; points scoring at least ``keep_threshold`` are kept
    (the paper's second-stage threshold, 0.2), and plain KMM is solved again between
    the calibration points and the kept test points with the same bandwidth.

    Args:
        cal_embeddings: Calibration embeddings, shape ``(n, d)``.
        test_embeddings: Test embeddings, shape ``(m, d)``.
        weight_bound: Largest weight ``B`` (30 in the paper).
        multipliers: Candidate multiples of the median distance.
        eps: Slack of the mean weight; default as in ``kmm_weights``.
        permutations: Permutations of the bandwidth criterion.
        random_state: Seed of the bandwidth criterion.
        device: Torch device on which to solve (default: CPU).
        tau: Smallest share of test mass the joint problem must keep (0.5 in the paper).
        keep_threshold: A test point is kept when its score reaches this value.

    Returns:
        ``(weights, bandwidth, kept)``: calibration weights, the kernel bandwidth and a
        boolean mask over the test points. With no kept point the weights are zero,
        which makes every threshold infinite.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> cal = rng.normal(0, 1, (120, 2))
        >>> test = np.concatenate([rng.normal(0, 1, (30, 2)), rng.normal(9, 0.5, (10, 2))])
        >>> weights, _, kept = skmm_cp_weights(cal, test, random_state=0)
        >>> weights.shape, bool(kept[:30].mean() > kept[30:].mean())
        ((120,), True)
    """
    bandwidth = select_bandwidth(
        cal_embeddings, test_embeddings, multipliers, permutations, random_state=random_state
    )
    _, scores = skmm_weights(
        cal_embeddings, test_embeddings, bandwidth=bandwidth, B=weight_bound,
        tau=tau, eps=eps, device=device,
    )
    kept = scores >= keep_threshold
    if not kept.any():
        return np.zeros(len(cal_embeddings)), bandwidth, kept
    weights = kmm_weights(
        cal_embeddings, np.asarray(test_embeddings)[kept], bandwidth=bandwidth,
        B=weight_bound, eps=eps, device=device,
    )
    return weights, bandwidth, kept


def weighted_quantile(scores: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Smallest score whose normalised weight at or below it reaches ``level``.

    This is ``inf{t : sum_i w_i 1{S_i <= t} / sum_i w_i >= level}`` (Algorithm 1,
    step 12). It is ``+inf`` for an empty sample.

    Args:
        scores: Nonconformity scores.
        weights: Nonnegative weights of the scores.
        level: Quantile level, usually ``1 - alpha``.

    Examples:
        >>> weighted_quantile(np.array([1.0, 2.0, 3.0, 4.0]), np.ones(4), 0.5)
        2.0
        >>> weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 8.0]), 0.5)
        3.0
    """
    scores = np.asarray(scores, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if not len(scores) or weights.sum() <= 0:
        return np.inf
    order = np.argsort(scores, kind="stable")
    cumulative = np.cumsum(weights[order]) / weights.sum()
    index = int(np.searchsorted(cumulative, level - 1e-12, side="left"))
    return float(scores[order][min(index, len(scores) - 1)])


class KMMCP(SetPredictor):
    """Conformal prediction under covariate shift by kernel mean matching.

    Implements KMM-CP (Laghuvarapu, Deb, and Sun 2026) and, with
    ``selective=True``, its selective extension (SKMM). The calibration points are weighted so that their kernel mean
    matches that of the unlabelled test points; the weighted ``1 - alpha``
    quantile of the scores ``1 - p_y`` is then one threshold for every test point.
    The test data are used for the weights before prediction, without labels.

    As in the paper's Algorithm 1, the quantile is taken over the calibration weights alone: no mass is reserved
    for the test point, unlike the weighted rule of Tibshirani et al. (2019) that
    :class:`~pyhealth.calib.predictionset.covariate.CovariateLabel` uses, so coverage of at least ``1 - alpha`` is
    not guaranteed in finite samples.

    Args:
        model: A trained binary or multiclass model that returns ``embed`` when asked.
        alpha: Miscoverage level in ``(0, 1)``.
        weight_bound: Largest weight ``B``. The paper uses 30.
        bandwidth_multipliers: Candidate multiples of the median distance for the
            Gaussian kernel; the one with the largest standardised MMD is used.
        mondrian: If True, calibrate within each class (paper appendix D).
        eps: Slack of the mean weight around 1 (default as in ``kmm_weights``).
        permutations: Permutations used to standardise the MMD.
        random_state: Seed of the bandwidth criterion.
        device: Torch device on which the KMM problem is solved.
        selective: Use the paper's selective variant (SKMM): ``selected_`` marks
            the test points that are kept, and the coverage statement applies to
            those only; report the share kept with any result.
        tau: Smallest share of test mass the selective problem keeps.
        keep_threshold: Selection score from which a test point is kept.

    Examples:
        >>> from pyhealth.calib.predictionset.covariate import KMMCP
        >>> predictor = KMMCP(model, alpha=0.1)  # doctest: +SKIP
        >>> predictor.calibrate(cal_dataset, test_dataset=test_dataset)  # doctest: +SKIP
        >>> predictor.eval()(**batch)["y_predset"].shape  # doctest: +SKIP
        torch.Size([8, 3])
    """

    def __init__(
        self,
        model,
        alpha: float = 0.1,
        weight_bound: float = 30.0,
        bandwidth_multipliers: Sequence[float] = PAPER_MULTIPLIERS,
        mondrian: bool = False,
        eps: float | None = None,
        permutations: int = 100,
        random_state: int | None = None,
        device: str | None = None,
        selective: bool = False,
        tau: float = 0.5,
        keep_threshold: float = 0.2,
        **kwargs,
    ) -> None:
        super().__init__(model, **kwargs)
        if isinstance(alpha, np.ndarray) and alpha.ndim == 0:
            alpha = alpha.item()
        if isinstance(alpha, bool) or not isinstance(alpha, (int, float, np.floating)) or not 0.0 < alpha < 1.0:
            raise ValueError(f"alpha must be a float in (0, 1), got {alpha!r}")
        if getattr(model, "mode", None) not in ("multiclass", "binary"):
            raise NotImplementedError("KMMCP builds sets for binary and multiclass models")
        if not weight_bound > 0:
            raise ValueError("weight_bound must be positive")
        # calibration scores must be the trained model's own: no dropout or batch-norm updates
        for param in model.parameters():
            param.requires_grad = False
        self.model.eval()
        self.alpha = float(alpha)
        self.weight_bound = float(weight_bound)
        self.bandwidth_multipliers = tuple(bandwidth_multipliers)
        self.mondrian = bool(mondrian)
        self.selective = bool(selective)
        self.tau = float(tau)
        self.keep_threshold = float(keep_threshold)
        self.selected_ = None  # which test points are kept, when selective
        self.eps = eps
        self.permutations = int(permutations)
        self.random_state = random_state
        self.solver_device = device
        self.bandwidth_ = None
        self.threshold_ = None  # float, or one per class under Mondrian calibration
        self.weights_ = None

    def calibrate(
        self,
        cal_dataset: IterableDataset,
        test_dataset: IterableDataset | None = None,
        cal_embeddings: np.ndarray | None = None,
        test_embeddings: np.ndarray | None = None,
        cal_weights: np.ndarray | None = None,
        batch_size: int = 32,
        selected: np.ndarray | None = None,
    ) -> None:
        """Weight the calibration points and take the weighted quantile.

        Args:
            cal_dataset: Labelled calibration data.
            test_dataset: Unlabelled test data, to extract test embeddings when
                ``test_embeddings`` is not given.
            cal_embeddings: Embeddings of the calibration data (extracted if None).
            test_embeddings: Embeddings of the test data (extracted if None).
            cal_weights: KMM weights computed earlier for these embeddings (they do not
                depend on ``alpha``): from :func:`kmm_cp_weights`, or with
                ``selective=True`` from :func:`skmm_cp_weights`.
            batch_size: Batch size of any embedding extraction.
            selected: With ``selective=True`` and ``cal_weights``, the mask of the kept
                test points that :func:`skmm_cp_weights` returned with those weights.
        """
        data = prepare_numpy_dataset(self.model, cal_dataset, ["y_prob", "y_true"])
        y_prob, y_true = data["y_prob"], np.asarray(data["y_true"]).astype(int)
        scores = 1.0 - y_prob[np.arange(len(y_true)), y_true]

        if cal_weights is None:
            if cal_embeddings is None:
                cal_embeddings = extract_embeddings(self.model, cal_dataset, batch_size, device=self.model.device)
            if test_embeddings is None:
                if test_dataset is None:
                    raise ValueError("KMMCP needs test_dataset or test_embeddings")
                test_embeddings = extract_embeddings(self.model, test_dataset, batch_size, device=self.model.device)
            solver = skmm_cp_weights if self.selective else kmm_cp_weights
            extra = (
                {"tau": self.tau, "keep_threshold": self.keep_threshold}
                if self.selective
                else {}
            )
            cal_weights, self.bandwidth_, *kept = solver(
                cal_embeddings,
                test_embeddings,
                self.weight_bound,
                self.bandwidth_multipliers,
                self.eps,
                self.permutations,
                self.random_state,
                self.solver_device,
                **extra,
            )
            selected = kept[0] if kept else None
        if self.selective and selected is None:
            raise ValueError("selective KMMCP needs `selected` together with cal_weights")
        self.selected_ = None if selected is None else np.asarray(selected, dtype=bool)
        cal_weights = np.asarray(cal_weights, dtype=np.float64)
        if len(cal_weights) != len(scores):
            raise ValueError(
                f"cal_weights has {len(cal_weights)} values for {len(scores)} calibration points"
            )
        self.weights_ = cal_weights

        level = 1.0 - self.alpha
        if self.mondrian:
            classes = y_prob.shape[1]
            self.threshold_ = np.array(
                [
                    weighted_quantile(scores[y_true == c], cal_weights[y_true == c], level)
                    for c in range(classes)
                ]
            )
        else:
            self.threshold_ = weighted_quantile(scores, cal_weights, level)

    def _predict(self, **kwargs) -> dict:
        if self.threshold_ is None:
            raise RuntimeError("Must call calibrate() before forward().")
        pred = self.model(**kwargs)
        nonconformity = 1.0 - pred["y_prob"].detach().cpu().numpy()
        if self.mondrian:
            threshold = self.threshold_[pred["y_prob"].detach().cpu().numpy().argmax(1)][:, None]
        else:
            threshold = self.threshold_
        pred["y_predset"] = torch.as_tensor(
            nonconformity <= threshold, device=pred["y_prob"].device
        )
        return pred
