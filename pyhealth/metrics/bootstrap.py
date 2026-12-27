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

from collections.abc import Callable, Iterator, Mapping, Sequence
from numbers import Integral, Real
from typing import Any

import numpy as np

from .binary import binary_metrics_fn

Metric = str | Callable[[np.ndarray, np.ndarray], float]
MetricValidator = Callable[[np.ndarray], bool]
MetricSpec = (
    Callable[[np.ndarray, np.ndarray], float]
    | tuple[Callable[[np.ndarray, np.ndarray], float], MetricValidator | None]
)


def _validate_bootstrap_params(
    n_boot: int, alpha: float, seed: int = 0
) -> tuple[int, float, int]:
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot <= 0:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}.")
    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"alpha must be a finite real in (0, 1), got {alpha!r}.")
    alpha_f = float(alpha)
    if not np.isfinite(alpha_f) or not 0.0 < alpha_f < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha!r}.")
    if isinstance(seed, bool) or not isinstance(seed, Integral):
        raise TypeError(f"seed must be a non-negative integer, got {seed!r}.")
    seed_i = int(seed)
    if seed_i < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}.")
    return n_boot, alpha_f, seed_i


def _validate_sample_arrays(
    y_true: Any, *y_preds: Any
) -> tuple[np.ndarray, tuple[np.ndarray, ...]]:
    yt = np.asarray(y_true)
    preds = tuple(np.asarray(yp) for yp in y_preds)
    if yt.ndim < 1 or yt.shape[0] == 0:
        raise ValueError(
            f"y_true must be non-empty with a sample axis, got shape {yt.shape}."
        )
    n = int(yt.shape[0])
    for idx, yp in enumerate(preds):
        if yp.ndim < 1 or yp.shape[0] != n:
            raise ValueError(
                f"Prediction array {idx} must share sample count {n} with y_true, "
                f"got shape {yp.shape}."
            )
    return yt, preds


def _encode_object_groups(values: list[Any]) -> tuple[np.ndarray, np.ndarray]:
    validated: list[tuple[str, Any]] = []
    for idx, val in enumerate(values):
        if val is None or isinstance(val, bool):
            raise ValueError(
                f"groups[{idx}] must be a non-null scalar identifier, got {val!r}."
            )
        if isinstance(val, str):
            if not val.strip():
                raise ValueError(f"groups[{idx}] must be a non-empty string.")
            validated.append(("str", val))
        elif isinstance(val, bytes):
            if not val.strip():
                raise ValueError(f"groups[{idx}] must be non-empty bytes.")
            validated.append(("bytes", val))
        elif isinstance(val, Integral):
            validated.append(("int", int(val)))
        elif isinstance(val, Real):
            val_f = float(val)
            if not np.isfinite(val_f):
                raise ValueError(f"groups[{idx}] must be finite, got {val!r}.")
            validated.append(("float", val_f))
        else:
            raise TypeError(
                f"groups[{idx}] must be a scalar identifier, got {type(val).__name__}."
            )
    unique_ids = sorted(
        set(validated),
        key=lambda item: (item[0], str(item[1]) if item[0] == "bytes" else item[1]),
    )
    mapping = {val: code for code, val in enumerate(unique_ids)}
    inverse = np.fromiter(
        (mapping[val] for val in validated), dtype=np.int64, count=len(validated)
    )
    counts = np.bincount(inverse, minlength=len(unique_ids))
    return inverse, counts


def _cluster_members(n: int, groups: Any) -> list[np.ndarray] | None:
    if groups is None:
        return None
    if isinstance(groups, (str, bytes)):
        raise TypeError("groups must be a 1-D sequence of cluster IDs, not str/bytes.")
    if isinstance(groups, np.ndarray):
        arr = groups
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(
                f"groups must be 1-D with length {n}, got shape {arr.shape}."
            )
        if np.issubdtype(arr.dtype, np.bool_):
            raise TypeError("groups must not contain boolean cluster IDs.")
        if np.issubdtype(arr.dtype, np.floating):
            if not np.isfinite(arr).all():
                raise ValueError("groups contains non-finite values.")
            _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
        elif np.issubdtype(arr.dtype, np.integer):
            _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
        elif arr.dtype.kind in ("U", "S"):
            raw_list = arr.tolist()
            for idx, item in enumerate(raw_list):
                if not item.strip():
                    raise ValueError(f"groups[{idx}] must be a non-empty identifier.")
            _, inverse, counts = np.unique(arr, return_inverse=True, return_counts=True)
        else:
            inverse, counts = _encode_object_groups(arr.tolist())
    else:
        if not isinstance(groups, Sequence):
            raise TypeError(
                f"groups must be a 1-D array or sequence, got {type(groups).__name__}."
            )
        if len(groups) != n:
            raise ValueError(
                f"groups must be 1-D with length {n}, got length {len(groups)}."
            )
        inverse, counts = _encode_object_groups(list(groups))
    order = np.argsort(inverse, kind="stable")
    return np.split(order, np.cumsum(counts)[:-1])


def _metric_fn(metric: Metric) -> Callable[[np.ndarray, np.ndarray], float]:
    if callable(metric):
        return metric
    return lambda y_true, y_prob: binary_metrics_fn(y_true, y_prob, metrics=[metric])[
        metric
    ]


def _resample_indices(
    n: int,
    groups: Any,
    n_boot: int,
    seed: int,
    *,
    members: list[np.ndarray] | None = None,
) -> Iterator[np.ndarray]:
    """Yields n_boot index arrays, resampling samples or whole groups."""
    rng = np.random.default_rng(seed)
    resolved_members = members if members is not None else _cluster_members(n, groups)
    if resolved_members is None:
        for _ in range(n_boot):
            yield rng.integers(0, n, size=n)
        return
    n_clusters = len(resolved_members)
    for _ in range(n_boot):
        picked = rng.integers(0, n_clusters, size=n_clusters)
        yield np.concatenate([resolved_members[i] for i in picked])


def _summarise(estimate: float, stats: list[float], n_skipped: int, alpha: float) -> dict:
    values = np.asarray(stats, dtype=float)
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
    *,
    require_both_classes: bool = True,
) -> dict:
    """Percentile bootstrap confidence interval for a binary metric.

    Args:
        y_true: True binary labels, shape (n,).
        y_prob: Predicted probabilities, shape (n,).
        metric: A name accepted by ``binary_metrics_fn`` (e.g. ``"roc_auc"``,
            ``"brier"``) or a callable ``metric(y_true, y_prob) -> float``.
        groups: Optional 1-D cluster ids, shape (n,), e.g. patient ids. Whole
            groups are resampled with replacement, keeping all their samples.
        n_boot: Number of resamples drawn.
        seed: Random seed; results are deterministic given it.
        alpha: 1 - confidence level (0.05 gives a 95% interval).
        require_both_classes: If True (default), skip resamples with a single
            class in ``y_true``. Set False for metrics defined on single-class
            resamples (such as ``"brier"``, ``"ECE"`` or ``"accuracy"``).

    Returns:
        ``estimate``: the metric on all data.
        ``lower``: lower percentile bound from finite draws, or NaN if none.
        ``upper``: upper percentile bound from finite draws, or NaN if none.
        ``n_boot``: number of finite draws used for the bounds.
        ``n_skipped``: single-class draws plus non-finite draws.
        ``n_nonfinite``: non-finite draws included in ``n_skipped``.
        The bounds are conditional on the finite draws.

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
    n_boot, alpha, seed = _validate_bootstrap_params(n_boot, alpha, seed)
    if not isinstance(require_both_classes, bool):
        raise TypeError(
            f"require_both_classes must be a bool, got {require_both_classes!r}."
        )
    y_true_arr, (y_prob_arr,) = _validate_sample_arrays(y_true, y_prob)
    members = _cluster_members(int(y_true_arr.shape[0]), groups)
    fn = _metric_fn(metric)
    stats, n_skipped = [], 0
    for idx in _resample_indices(
        int(y_true_arr.shape[0]), None, n_boot, seed, members=members
    ):
        if require_both_classes and np.unique(y_true_arr[idx]).size < 2:
            n_skipped += 1
            continue
        stats.append(fn(y_true_arr[idx], y_prob_arr[idx]))
    return _summarise(fn(y_true_arr, y_prob_arr), stats, n_skipped, alpha)


def bootstrap_metrics_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metrics: Mapping[str, MetricSpec],
    *,
    groups: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
    min_clusters: int = 2,
) -> dict[str, dict[str, Any]]:
    """Shared streaming percentile bootstrap over multiple metrics.

    Draws one sequence of cluster (or sample) resample indices and evaluates
    each metric according to its own validity predicate, so metrics defined on
    single-class resamples (such as ``brier``, ``ECE`` or ``accuracy``) retain
    all legal draws while metrics requiring multiple classes (such as
    ``roc_auc``) skip only undefined draws.

    Args:
        y_true: Ground-truth array with sample axis 0.
        y_prob: Prediction array with matching sample axis 0.
        metrics: Mapping from metric name to either a callable
            ``fn(y_true, y_prob) -> float`` or a ``(fn, valid_fn)`` pair where
            ``valid_fn(y_true) -> bool`` checks whether the metric is defined
            on a given sample subset.
        groups: Optional 1-D cluster IDs of shape ``(len(y_true),)``.
        n_boot: Number of bootstrap resamples drawn.
        seed: Deterministic random seed.
        alpha: Significance level in ``(0, 1)``.
        min_clusters: Minimum distinct resampling units required to report
            confidence bounds (default 2). With fewer clusters, bounds are
            returned as NaN with ``n_boot=0`` and ``n_skipped=n_boot``.

    Returns:
        Mapping ``{name: summary_dict}`` where each dict holds ``estimate``,
        ``lower``, ``upper``, ``n_boot``, ``n_skipped``, ``n_nonfinite`` and
        ``n_clusters``.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.metrics.bootstrap import bootstrap_metrics_ci
        >>> y = np.array([0, 1])
        >>> p = np.array([0.1, 0.1])
        >>> specs = {
        ...     "brier": lambda yt, yp: float(np.mean((yp - yt) ** 2)),
        ...     "two_class": (
        ...         lambda yt, yp: float(np.mean(yp)),
        ...         lambda yt: np.unique(yt).size >= 2,
        ...     ),
        ... }
        >>> out = bootstrap_metrics_ci(y, p, specs, groups=np.array([0, 1]), n_boot=20)
        >>> out["brier"]["n_boot"]
        20
    """
    n_boot, alpha, seed = _validate_bootstrap_params(n_boot, alpha, seed)
    if isinstance(min_clusters, bool) or not isinstance(min_clusters, int) or min_clusters < 1:
        raise ValueError(
            f"min_clusters must be a positive integer, got {min_clusters!r}."
        )
    if not metrics:
        raise ValueError("metrics must be non-empty.")

    y_true_arr, (y_prob_arr,) = _validate_sample_arrays(y_true, y_prob)
    n = int(y_true_arr.shape[0])
    members = _cluster_members(n, groups)
    n_clusters = len(members) if members is not None else n

    parsed: dict[
        str, tuple[Callable[[np.ndarray, np.ndarray], float], MetricValidator | None]
    ] = {}
    estimates: dict[str, float] = {}
    for name, spec in metrics.items():
        if isinstance(spec, tuple):
            fn, valid_fn = spec
        else:
            fn, valid_fn = spec, None
        parsed[name] = (fn, valid_fn)
        if valid_fn is not None and not valid_fn(y_true_arr):
            estimates[name] = float("nan")
        else:
            estimates[name] = float(fn(y_true_arr, y_prob_arr))

    if n_clusters < min_clusters:
        return {
            name: {
                "estimate": estimates[name],
                "lower": float("nan"),
                "upper": float("nan"),
                "n_boot": 0,
                "n_skipped": n_boot,
                "n_nonfinite": 0,
                "n_clusters": int(n_clusters),
            }
            for name in parsed
        }

    stats: dict[str, list[float]] = {name: [] for name in parsed}
    skipped: dict[str, int] = {name: 0 for name in parsed}

    for idx in _resample_indices(n, None, n_boot, seed, members=members):
        yt, yp = y_true_arr[idx], y_prob_arr[idx]
        for name, (fn, valid_fn) in parsed.items():
            if valid_fn is not None and not valid_fn(yt):
                skipped[name] += 1
                continue
            stats[name].append(float(fn(yt, yp)))

    out: dict[str, dict[str, Any]] = {}
    for name in parsed:
        summary = _summarise(estimates[name], stats[name], skipped[name], alpha)
        summary["n_clusters"] = int(n_clusters)
        out[name] = summary
    return out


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
        groups: Optional 1-D cluster ids (e.g. patient ids) for a cluster
            bootstrap.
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
        The bounds are conditional on the finite draws.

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
    n_boot, alpha, seed = _validate_bootstrap_params(n_boot, alpha, seed)
    y_true_arr, (y_prob_a_arr, y_prob_b_arr) = _validate_sample_arrays(
        y_true, y_prob_a, y_prob_b
    )
    members = _cluster_members(int(y_true_arr.shape[0]), groups)
    fn = _metric_fn(metric)
    stats, n_skipped = [], 0
    for idx in _resample_indices(
        int(y_true_arr.shape[0]), None, n_boot, seed, members=members
    ):
        if np.unique(y_true_arr[idx]).size < 2:
            n_skipped += 1
            continue
        stats.append(
            fn(y_true_arr[idx], y_prob_a_arr[idx])
            - fn(y_true_arr[idx], y_prob_b_arr[idx])
        )
    estimate = fn(y_true_arr, y_prob_a_arr) - fn(y_true_arr, y_prob_b_arr)
    return _summarise(estimate, stats, n_skipped, alpha)
