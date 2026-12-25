"""
Kernel mean matching (KMM) importance weights for covariate shift.

Paper:

    Huang, Jiayuan, Arthur Gretton, Karsten Borgwardt, Bernhard Schölkopf, and
    Alex J. Smola. "Correcting Sample Selection Bias by Unlabeled Data."
    Advances in Neural Information Processing Systems 19 (2006).
"""


import numpy as np

__all__ = ["kmm_weights"]


def kmm_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    *,
    bandwidth: float | None = None,
    B: float = 1000.0,
    eps: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-7,
    device: str | None = None,
) -> np.ndarray:
    """Weights that make the calibration sample's kernel mean match the test sample's.

    Solves, with a Gaussian kernel ``k``, ``n`` calibration and ``m`` test points::

        minimize    1/2 w' K w - kappa' w
        subject to  0 <= w_i <= B,  |sum(w) - n| <= n * eps

    where ``K_ij = k(x_i, x_j)`` and ``kappa_i = (n / m) * sum_j k(x_i, z_j)``. The
    weights estimate ``p_test(x) / p_cal(x)`` at the calibration points without
    estimating either density. Pass them to
    :meth:`CovariateLabel.calibrate` as ``cal_weights``. KMM gives no weight for a
    new point, so ``CovariateLabel`` then uses the mean calibration weight for the
    test point, an approximation to weighted conformal prediction.

    The kernel matrix has ``n * n`` entries, so memory grows with the square of the
    calibration size, and each solver step reads all of it. With tens of thousands
    of calibration points a GPU (``device="cuda"``) is far faster; it needs
    ``8 * n * n`` bytes of its memory.

    Args:
        cal_embeddings: Calibration points, shape ``(n, d)``.
        test_embeddings: Test points, shape ``(m, d)``.
        bandwidth: Gaussian kernel width. Default: the median distance between
            points of the two samples (computed on at most 2000 of them).
        B: Largest weight allowed.
        eps: How far the mean weight may be from 1. Default ``(sqrt(n) - 1) / sqrt(n)``.
        max_iter: Iteration limit of the projected gradient solver.
        tol: Stop when no weight moves by more than this.
        device: A torch device to solve on, with the same steps in double precision.
            Default: NumPy on the CPU.

    Returns:
        Weights of shape ``(n,)``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.covariate import kmm_weights
        >>> rng = np.random.default_rng(0)
        >>> cal, test = rng.normal(0, 1, (200, 1)), rng.normal(1, 1, (200, 1))
        >>> weights = kmm_weights(cal, test)
        >>> bool(np.average(cal[:, 0], weights=weights) > 0.6)
        True
    """
    x = np.asarray(cal_embeddings, dtype=np.float64)
    z = np.asarray(test_embeddings, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or not len(x) or not len(z):
        raise ValueError("embeddings must be nonempty (n, d) arrays with the same d")
    if not (np.isfinite(x).all() and np.isfinite(z).all()):
        raise ValueError("embeddings must be finite")
    n = len(x)
    if bandwidth is None:
        bandwidth = _median_distance(np.concatenate([x, z]))
    if not bandwidth > 0:
        raise ValueError("bandwidth must be positive")
    if eps is None:
        eps = (np.sqrt(n) - 1) / np.sqrt(n)
    low, high = n * (1 - eps), n * (1 + eps)
    if eps < 0 or not B > 0 or n * B < low:
        raise ValueError("need eps >= 0 and B large enough for the mean weight to reach 1 - eps")

    if device is not None:
        return _solve_with_torch(x, z, bandwidth, B, low, high, max_iter, tol, device)

    kernel = _gaussian(x, x, bandwidth)
    kappa = np.zeros(n)
    for start in range(0, len(z), 4096):
        kappa += _gaussian(x, z[start : start + 4096], bandwidth).sum(axis=1)
    kappa *= n / len(z)

    # accelerated projected gradient; the largest row sum bounds the top eigenvalue
    step = 1.0 / kernel.sum(axis=1).max()
    weights = _project(np.ones(n), B, low, high)
    point, momentum = weights, 1.0
    for _ in range(max_iter):
        update = _project(point - step * (kernel @ point - kappa), B, low, high)
        change = update - weights
        if np.dot(point - update, change) > 0:  # restart the momentum
            momentum = 1.0
        following = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
        point = update + (momentum - 1) / following * change
        weights, momentum = update, following
        if np.abs(change).max() < tol:
            break
    return weights


def skmm_weights(
    cal_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    bandwidth: float | None = None,
    B: float = 30.0,
    tau: float = 0.5,
    eps: float | None = None,
    max_iter: int = 5000,
    tol: float = 1e-7,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Selective kernel mean matching: weight calibration points and select test points.

    Solves the joint convex problem of Laghuvarapu, Deb, and Sun (KMM-CP, 2026,
    Equations 7 and 8)::

        minimise   || (1/n) sum_i w_i phi(x_i) - (1/m) sum_j a_j phi(z_j) ||^2
        subject to 0 <= w_i <= B,  0 <= a_j <= 1,  mean(a) >= tau,
                   |mean(w) - mean(a)| <= eps

    by accelerated projected gradient on ``w`` and ``b = (n / m) a``, which puts both
    on the same scale. A test point with a small ``a_j`` lies where the calibration
    data cannot match it.

    Args:
        cal_embeddings: Calibration embeddings, shape ``(n, d)``.
        test_embeddings: Test embeddings, shape ``(m, d)``.
        bandwidth: Gaussian kernel width; the median pairwise distance by default.
        B: Largest calibration weight.
        tau: Smallest share of test mass that must be kept, in ``(0, 1]``.
        eps: Largest difference between the mean weight and the mean of ``a``;
            default as in :func:`kmm_weights`.
        max_iter: Largest number of iterations.
        tol: Stop when no variable changes by more than this.
        device: Torch device on which to solve (CPU by default).

    Returns:
        ``(w, a)``: calibration weights of shape ``(n,)`` and test selection
        scores of shape ``(m,)``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.covariate.kmm import skmm_weights
        >>> rng = np.random.default_rng(0)
        >>> cal = rng.normal(0, 1, (200, 1))
        >>> test = np.concatenate([rng.normal(0, 1, (60, 1)), rng.normal(8, 0.5, (40, 1))])
        >>> _, a = skmm_weights(cal, test)
        >>> bool(a[:60].mean() > 0.8 and a[60:].mean() < 0.2)
        True
    """
    import torch

    x = np.asarray(cal_embeddings, dtype=np.float64)
    z = np.asarray(test_embeddings, dtype=np.float64)
    if x.ndim != 2 or z.ndim != 2 or x.shape[1] != z.shape[1] or not len(x) or not len(z):
        raise ValueError("embeddings must be nonempty (n, d) arrays with the same d")
    if not (np.isfinite(x).all() and np.isfinite(z).all()):
        raise ValueError("embeddings must be finite")
    if not 0.0 < tau <= 1.0:
        raise ValueError("tau must be in (0, 1]")
    n, m = len(x), len(z)
    if bandwidth is None:
        bandwidth = _median_distance(np.concatenate([x, z]))
    if not bandwidth > 0:
        raise ValueError("bandwidth must be positive")
    if eps is None:
        eps = (np.sqrt(n) - 1) / np.sqrt(n)
    if eps < 0 or not B > 0 or B < tau - eps:
        raise ValueError("need eps >= 0 and B large enough for the mean weight to reach tau - eps")
    ratio, slack, needed = n / m, n * eps, tau * n
    device = "cpu" if device is None else device

    def gaussian(a, b):
        squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
        return torch.exp(-squared.clamp_min(0) / (2 * bandwidth**2))

    def shifted(v, high, total):
        """The shift s with sum(clip(v + s, 0, high)) equal to total."""
        left, right = -v.max().item(), high - v.min().item()
        for _ in range(60):
            middle = (left + right) / 2
            if (v + middle).clamp(0, high).sum().item() < total:
                left = middle
            else:
                right = middle
        return (left + right) / 2

    def project(u, v):
        w, b = u.clamp(0, B), v.clamp(0, ratio)
        gap = w.sum().item() - b.sum().item()
        if abs(gap) > slack:  # one shared shift moves weight from one side to the other
            target = slack if gap > 0 else -slack
            reach = max(B, ratio) + u.abs().max().item() + v.abs().max().item()
            left, right = -reach, reach
            for _ in range(60):
                middle = (left + right) / 2
                if (u - middle).clamp(0, B).sum().item() - (v + middle).clamp(0, ratio).sum().item() > target:
                    left = middle
                else:
                    right = middle
            middle = (left + right) / 2
            w, b = (u - middle).clamp(0, B), (v + middle).clamp(0, ratio)
        # Exact projection: if the solution without the minimum-kept constraint violates it, the constraint is
        # active at the true projection. With sum(b) fixed at ``needed``, |sum(w) - sum(b)| <= slack becomes an
        # interval for sum(w) alone, so ``w`` and ``b`` project independently (the shift above no longer applies).
        if b.sum().item() < needed - 1e-9:
            b = (v + shifted(v, ratio, needed)).clamp(0, ratio)
            low, high = max(needed - slack, 0.0), needed + slack
            total = u.clamp(0, B).sum().item()
            if low <= total <= high:
                w = u.clamp(0, B)
            else:
                w = (u + shifted(u, B, low if total < low else high)).clamp(0, B)
        return w, b

    kxx = kxz = kzz = None
    try:
        x = torch.as_tensor(x, dtype=torch.float64, device=device)
        z = torch.as_tensor(z, dtype=torch.float64, device=device)
        kxx = torch.empty((n, n), dtype=torch.float64, device=device)
        for start in range(0, n, 2048):  # in blocks: one n by n matrix at a time
            kxx[start : start + 2048] = gaussian(x[start : start + 2048], x)
        kxz = torch.cat([gaussian(x[start : start + 8192], z) for start in range(0, n, 8192)])
        kzz = gaussian(z, z)

        # the largest row sum of |[[Kxx, -Kxz], [-Kzx, Kzz]]| bounds its top eigenvalue
        step = 1.0 / max((kxx.sum(1) + kxz.sum(1)).max().item(), (kxz.sum(0) + kzz.sum(1)).max().item())
        w, b = project(
            torch.ones(n, dtype=torch.float64, device=device),
            torch.full((m,), ratio, dtype=torch.float64, device=device),
        )
        point_w, point_b, momentum = w, b, 1.0
        for _ in range(max_iter):
            grad_w = kxx @ point_w - kxz @ point_b
            grad_b = kzz @ point_b - kxz.T @ point_w
            new_w, new_b = project(point_w - step * grad_w, point_b - step * grad_b)
            change_w, change_b = new_w - w, new_b - b
            if torch.dot(point_w - new_w, change_w).item() + torch.dot(point_b - new_b, change_b).item() > 0:
                momentum = 1.0  # restart
            following = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
            point_w = new_w + (momentum - 1) / following * change_w
            point_b = new_b + (momentum - 1) / following * change_b
            w, b, momentum = new_w, new_b, following
            if max(change_w.abs().max().item(), change_b.abs().max().item()) < tol:
                break
        return w.cpu().numpy(), (b / ratio).cpu().numpy()
    finally:
        kxx = kxz = kzz = None
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()

def _solve_with_torch(x, z, bandwidth, upper, low, high, max_iter, tol, device):
    """The solve above on a torch device, freeing its memory afterwards."""
    import torch

    def gaussian(a, b):
        squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
        return torch.exp(-squared.clamp_min(0) / (2 * bandwidth**2))

    def project(v):
        clipped = v.clamp(0, upper)
        total = clipped.sum().item()
        if low <= total <= high:
            return clipped
        target = low if total < low else high
        left, right = v.min().item() - upper, v.max().item()
        for _ in range(100):
            middle = (left + right) / 2
            if (v - middle).clamp(0, upper).sum().item() > target:
                left = middle
            else:
                right = middle
        return (v - (left + right) / 2).clamp(0, upper)

    kernel = None
    try:
        x = torch.as_tensor(x, dtype=torch.float64, device=device)
        z = torch.as_tensor(z, dtype=torch.float64, device=device)
        n = len(x)
        kernel = torch.empty((n, n), dtype=torch.float64, device=device)
        for start in range(0, n, 2048):  # in blocks: one n by n matrix at a time
            kernel[start : start + 2048] = gaussian(x[start : start + 2048], x)
        kappa = torch.zeros(n, dtype=torch.float64, device=device)
        for start in range(0, len(z), 4096):
            kappa += gaussian(x, z[start : start + 4096]).sum(1)
        kappa *= n / len(z)

        step = 1.0 / kernel.sum(1).max().item()
        weights = project(torch.ones(n, dtype=torch.float64, device=device))
        point, momentum = weights, 1.0
        for _ in range(max_iter):
            update = project(point - step * (kernel @ point - kappa))
            change = update - weights
            if torch.dot(point - update, change).item() > 0:
                momentum = 1.0
            following = (1 + np.sqrt(1 + 4 * momentum**2)) / 2
            point = update + (momentum - 1) / following * change
            weights, momentum = update, following
            if change.abs().max().item() < tol:
                break
        return weights.cpu().numpy()
    finally:
        kernel = None  # a shared GPU: hand the memory back, solved or not
        if torch.device(device).type == "cuda":
            torch.cuda.empty_cache()


def _gaussian(a, b, bandwidth):
    squared = (a**2).sum(1)[:, None] + (b**2).sum(1)[None, :] - 2 * a @ b.T
    return np.exp(-np.maximum(squared, 0) / (2 * bandwidth**2))


def _median_distance(points, limit=2000):
    if len(points) > limit:
        points = points[np.random.default_rng(0).choice(len(points), limit, replace=False)]
    squared = (points**2).sum(1)[:, None] + (points**2).sum(1)[None, :] - 2 * points @ points.T
    median = np.sqrt(np.median(np.maximum(squared, 0)[np.triu_indices(len(points), 1)]))
    return float(median) if median > 0 else 1.0


def _project(v, upper, low, high):
    """Closest point to ``v`` with entries in [0, upper] and sum in [low, high]."""
    clipped = np.clip(v, 0, upper)
    total = clipped.sum()
    if low <= total <= high:
        return clipped
    target = low if total < low else high
    # the clipped sum of v - shift falls as the shift grows
    left, right = v.min() - upper, v.max()
    for _ in range(100):
        middle = (left + right) / 2
        if np.clip(v - middle, 0, upper).sum() > target:
            left = middle
        else:
            right = middle
    return np.clip(v - (left + right) / 2, 0, upper)
