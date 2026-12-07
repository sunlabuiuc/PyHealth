"""Bootstrap confidence intervals for evaluation metrics.

Clinical evaluations usually report a metric with a confidence interval and,
when comparing models, the interval of their difference on the same data.
Samples from one patient are correlated, so resample whole patients
(``groups=patient_ids``) rather than individual samples.

Percentile bounds use only finite statistics (the metric for a single model,
or the difference for a paired comparison). ``n_boot`` counts those finite
draws. ``n_skipped`` counts draws with a single class or a non-finite
statistic, and ``n_nonfinite`` counts the non-finite draws included in
``n_skipped``. The bounds are conditional on the finite draws, and a large
``n_nonfinite`` means the interval is less reliable. If no finite draw
remains, both bounds are NaN.
"""

from collections.abc import Callable, Iterator

import numpy as np

from .binary import binary_metrics_fn

Metric = str | Callable[[np.ndarray, np.ndarray], float]


def _metric_fn(metric: Metric) -> Callable[[np.ndarray, np.ndarray], float]:
    if callable(metric):
        return metric
    return lambda y_true, y_prob: binary_metrics_fn(y_true, y_prob, metrics=[metric])[
        metric
    ]


def _resample_indices(
    n: int, groups: np.ndarray | None, n_boot: int, seed: int
) -> Iterator[np.ndarray]:
    """Yields n_boot index arrays, resampling samples or whole groups."""
    rng = np.random.default_rng(seed)
    if groups is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, size=n)
        return
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    order = np.argsort(inverse, kind="stable")
    members = np.split(order, np.cumsum(counts)[:-1])
    for _ in range(n_boot):
        picked = rng.integers(0, len(members), size=len(members))
        yield np.concatenate([members[i] for i in picked])


def _summarise(estimate: float, stats: list[float], n_skipped: int, alpha: float) -> dict:
    values = np.asarray(stats)
    finite_stats = values[np.isfinite(values)]
    n_nonfinite = len(stats) - len(finite_stats)
    if len(finite_stats):
        lower, upper = np.quantile(finite_stats, [alpha / 2, 1 - alpha / 2])
    else:
        lower = upper = float("nan")
    return {
        "estimate": float(estimate),
        "lower": float(lower),
        "upper": float(upper),
        "n_boot": len(finite_stats),
        "n_skipped": n_skipped + n_nonfinite,
        "n_nonfinite": n_nonfinite,
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric: Metric,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap confidence interval for a binary metric.

    Args:
        y_true: True binary labels, shape (n,).
        y_prob: Predicted probabilities, shape (n,).
        metric: A name accepted by ``binary_metrics_fn`` (e.g. ``"roc_auc"``,
            ``"brier"``) or a callable ``metric(y_true, y_prob) -> float``.
        groups: Optional cluster ids, shape (n,), e.g. patient ids. Whole
            groups are resampled with replacement, keeping all their samples.
        n_boot: Number of resamples drawn.
        seed: Random seed; results are deterministic given it.
        alpha: 1 - confidence level (0.05 gives a 95% interval).

    Returns:
        ``estimate``: the metric on all data.
        ``lower``: lower percentile bound from finite draws, or NaN if none.
        ``upper``: upper percentile bound from finite draws, or NaN if none.
        ``n_boot``: number of finite draws used for the bounds.
        ``n_skipped``: single-class draws plus non-finite draws.
        ``n_nonfinite``: non-finite draws included in ``n_skipped``.
        See the module docstring for conditioning on finite draws.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics.bootstrap import bootstrap_ci
        >>> y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        >>> y_prob = np.array([0.1, 0.3, 0.7, 0.8, 0.4, 0.6, 0.2, 0.9])
        >>> patients = np.array([1, 1, 2, 2, 3, 3, 4, 4])
        >>> ci = bootstrap_ci(y_true, y_prob, "brier", groups=patients, n_boot=200)
        >>> sorted(ci)
        ['estimate', 'lower', 'n_boot', 'n_nonfinite', 'n_skipped', 'upper']
    """
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    fn = _metric_fn(metric)
    stats, n_skipped = [], 0
    for idx in _resample_indices(len(y_true), groups, n_boot, seed):
        if np.unique(y_true[idx]).size < 2:
            n_skipped += 1
            continue
        stats.append(fn(y_true[idx], y_prob[idx]))
    return _summarise(fn(y_true, y_prob), stats, n_skipped, alpha)


def paired_bootstrap_diff(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    metric: Metric,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> dict:
    """Bootstrap interval for metric(model A) - metric(model B) on the same data.

    Both models are scored on identical resamples, so the interval reflects
    their difference rather than two independent uncertainties. An interval
    that excludes 0 indicates a difference at level ``alpha``.

    Args:
        y_true: True binary labels, shape (n,).
        y_prob_a: Model A's predicted probabilities, shape (n,).
        y_prob_b: Model B's predicted probabilities, shape (n,).
        metric: A ``binary_metrics_fn`` name or a callable, as in
            :func:`bootstrap_ci`.
        groups: Optional cluster ids (e.g. patient ids) for a cluster bootstrap.
        n_boot: Number of resamples drawn.
        seed: Random seed; results are deterministic given it.
        alpha: 1 - confidence level.

    Returns:
        ``estimate``: metric(A) minus metric(B) on all data.
        ``lower``: lower percentile bound from finite differences, or NaN if none.
        ``upper``: upper percentile bound from finite differences, or NaN if none.
        ``n_boot``: number of finite differences used for the bounds.
        ``n_skipped``: single-class draws plus non-finite differences.
        ``n_nonfinite``: non-finite differences included in ``n_skipped``.
        See the module docstring for conditioning on finite draws.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics.bootstrap import paired_bootstrap_diff
        >>> y_true = np.array([0, 0, 1, 1, 0, 1, 0, 1])
        >>> model_a = np.array([0.1, 0.3, 0.7, 0.8, 0.4, 0.6, 0.2, 0.9])
        >>> model_b = np.array([0.4, 0.5, 0.5, 0.6, 0.5, 0.4, 0.3, 0.7])
        >>> diff = paired_bootstrap_diff(y_true, model_a, model_b, "roc_auc", n_boot=200)
        >>> diff["estimate"] > 0
        True
    """
    y_true = np.asarray(y_true)
    y_prob_a, y_prob_b = np.asarray(y_prob_a), np.asarray(y_prob_b)
    fn = _metric_fn(metric)
    stats, n_skipped = [], 0
    for idx in _resample_indices(len(y_true), groups, n_boot, seed):
        if np.unique(y_true[idx]).size < 2:
            n_skipped += 1
            continue
        stats.append(fn(y_true[idx], y_prob_a[idx]) - fn(y_true[idx], y_prob_b[idx]))
    estimate = fn(y_true, y_prob_a) - fn(y_true, y_prob_b)
    return _summarise(estimate, stats, n_skipped, alpha)
