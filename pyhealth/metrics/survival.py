"""Metrics for right-censored survival predictions.

Harrell's concordance index ranks risk scores; the inverse-probability-of-
censoring weighted (IPCW) Brier score (Graf et al., 1999) and the cumulative /
dynamic AUC (Uno et al., 2007) evaluate predictions at a time horizon. The
censoring distribution is estimated with the Kaplan-Meier estimator of the
censoring times on the evaluated data.

Fairness metrics for risk scores follow Hu and Chen (2022),
https://arxiv.org/abs/2211.10508: concordance imparity (Zhang and Weiss, 2022)
and the individual, group and intersectional measures of Keya et al. (2021).
For all of them, 0 is fairest. :func:`cox_evaluation_fn` returns every accuracy
and fairness metric of that paper for a Cox model.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import ArrayLike

__all__ = [
    "breslow_survival",
    "concordance_imparity",
    "concordance_index",
    "cox_evaluation_fn",
    "cumulative_dynamic_auc",
    "group_fairness",
    "individual_fairness",
    "integrated_ipcw_brier_score",
    "intersectional_fairness",
    "ipcw_brier_score",
    "log_partial_likelihood",
    "mean_cumulative_dynamic_auc",
    "survival_metrics_fn",
]


def _as_arrays(duration, event) -> tuple[np.ndarray, np.ndarray]:
    duration = np.asarray(duration, dtype=float).reshape(-1)
    event = np.asarray(event, dtype=float).reshape(-1)
    if duration.shape != event.shape:
        raise ValueError("duration and event must have the same length")
    if duration.size == 0:
        raise ValueError("duration and event must not be empty")
    if not np.isin(event, (0.0, 1.0)).all():
        raise ValueError("event must contain only 0/1 indicators")
    return duration, event.astype(bool)


def concordance_index(duration, event, risk, chunk_size: int = 2048) -> float:
    """Harrell's concordance index of risk scores.

    A pair ``(i, j)`` is comparable when ``i`` had an observed event before
    ``j``'s time (``duration[i] < duration[j]`` and ``event[i] == 1``). It is
    concordant when ``risk[i] > risk[j]``; tied risks count one half. Higher
    risk should mean earlier events.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Risk scores, shape ``[n]`` (e.g. a Cox log hazard ratio).
        chunk_size: Rows compared at once, to bound memory.

    Returns:
        The concordance index, or NaN when no pair is comparable.

    Examples:
        >>> concordance_index([1, 2, 3], [1, 1, 0], [3.0, 2.0, 1.0])
        1.0
        >>> concordance_index([1, 2, 3], [1, 1, 0], [1.0, 2.0, 3.0])
        0.0
    """
    duration, event = _as_arrays(duration, event)
    risk = np.asarray(risk, dtype=float).reshape(-1)
    if risk.shape != duration.shape:
        raise ValueError("risk must have the same length as duration")
    concordant = 0.0
    comparable = 0
    cases = np.flatnonzero(event)
    for start in range(0, len(cases), chunk_size):
        rows = cases[start : start + chunk_size]
        later = duration[None, :] > duration[rows, None]
        diff = risk[rows, None] - risk[None, :]
        comparable += int(later.sum())
        concordant += float(((diff > 0) & later).sum())
        concordant += 0.5 * float(((diff == 0) & later).sum())
    return concordant / comparable if comparable else float("nan")


def _censoring_survival(duration: np.ndarray, event: np.ndarray):
    """Kaplan-Meier estimate of the censoring survival function ``G``.

    Returns a function ``G(t, left)``; with ``left=True`` it gives the left
    limit ``G(t-)``.
    """
    times = np.unique(duration)
    at_risk = np.array([(duration >= t).sum() for t in times], dtype=float)
    censored = np.array(
        [((duration == t) & ~event).sum() for t in times], dtype=float
    )
    surv = np.cumprod(1.0 - censored / at_risk)

    def g(t: np.ndarray, left: bool = False) -> np.ndarray:
        idx = np.searchsorted(times, t, side="left" if left else "right") - 1
        return np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)

    return g


def ipcw_brier_score(duration, event, survival_at_t, time: float) -> float:
    """IPCW Brier score of survival probabilities at one time horizon.

    Records with an event by ``time`` should have survival 0, records still
    at risk after ``time`` survival 1; records censored before ``time`` are
    reweighted away by the Kaplan-Meier censoring distribution (Graf et al.,
    1999). Lower is better.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        survival_at_t: Predicted ``S(time | x)``, shape ``[n]``.
        time: The horizon.

    Returns:
        The Brier score.

    Examples:
        >>> round(ipcw_brier_score([1, 3, 4], [1, 0, 1], [0.0, 1.0, 1.0], 2.0), 3)
        0.0
    """
    duration, event = _as_arrays(duration, event)
    survival_at_t = np.asarray(survival_at_t, dtype=float).reshape(-1)
    g = _censoring_survival(duration, event)
    case = (duration <= time) & event
    control = duration > time
    weight_case = np.where(case, 1.0 / np.maximum(g(duration, left=True), 1e-12), 0.0)
    weight_control = 1.0 / max(float(g(np.array([time]))[0]), 1e-12)
    loss = weight_case * survival_at_t**2
    loss = loss + np.where(control, weight_control * (1.0 - survival_at_t) ** 2, 0.0)
    return float(loss.mean())


def cumulative_dynamic_auc(duration, event, risk, time: float) -> float:
    """Cumulative/dynamic AUC of risk scores at one time horizon.

    Cases have an event by ``time`` and are weighted by the inverse censoring
    probability (Uno et al., 2007); controls are still at risk after
    ``time``. Tied risks count one half.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Risk scores, shape ``[n]``; higher means earlier events.
        time: The horizon.

    Returns:
        The AUC, or NaN without cases or controls.

    Examples:
        >>> cumulative_dynamic_auc([1, 2, 5, 6], [1, 1, 0, 1], [4, 3, 2, 1], 3.0)
        1.0
    """
    duration, event = _as_arrays(duration, event)
    risk = np.asarray(risk, dtype=float).reshape(-1)
    g = _censoring_survival(duration, event)
    cases = np.flatnonzero((duration <= time) & event)
    controls = np.flatnonzero(duration > time)
    if len(cases) == 0 or len(controls) == 0:
        return float("nan")
    weights = 1.0 / np.maximum(g(duration[cases], left=True), 1e-12)
    diff = risk[cases, None] - risk[None, controls]
    wins = (diff > 0).sum(axis=1) + 0.5 * (diff == 0).sum(axis=1)
    return float((weights * wins).sum() / (weights.sum() * len(controls)))


def _survival_at(survival, time_grid, t: float) -> np.ndarray:
    """Survival curves ``[n, m]`` on ``time_grid``, linearly interpolated at ``t``.

    Before the first grid time the curve runs linearly from ``S(0) = 1``.
    A ``t`` after the last grid time raises, since extrapolating a survival
    curve is not well defined.
    """
    grid = np.asarray(time_grid, dtype=float).reshape(-1)
    survival = np.asarray(survival, dtype=float)
    if survival.ndim != 2 or survival.shape[1] != grid.size:
        raise ValueError("survival must have shape [n, len(time_grid)]")
    if t > grid[-1]:
        raise ValueError(
            f"horizon {t:g} is after the last time_grid point {grid[-1]:g}"
        )
    if grid[0] > 0:
        grid = np.concatenate([[0.0], grid])
        survival = np.concatenate([np.ones((survival.shape[0], 1)), survival], 1)
    right = int(np.clip(np.searchsorted(grid, t, side="left"), 1, grid.size - 1))
    left = right - 1
    span = grid[right] - grid[left]
    weight = float(np.clip((t - grid[left]) / span, 0.0, 1.0)) if span > 0 else 1.0
    return (1.0 - weight) * survival[:, left] + weight * survival[:, right]


def _as_groups(group: ArrayLike, n: int) -> tuple[np.ndarray, int]:
    """Return one group label per sample as an array, checking the length.

    Args:
        group: One label per record.
        n: Expected number of records.

    Returns:
        Group indices ``0..k-1`` per record, and the number of groups ``k``.

    Example:
        >>> _as_groups(["b", "a", "b"], 3)
        (array([1, 0, 1]), 2)
    """
    group = np.asarray(group).reshape(-1)
    if group.size != n:
        raise ValueError("group must have one value per record")
    values, index = np.unique(group, return_inverse=True)
    return index.reshape(-1), len(values)


def concordance_imparity(
    duration: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    group: ArrayLike,
    chunk_size: int = 1024,
) -> float:
    """Largest gap between groups in concordance fraction (CI).

    Follows Algorithm B.1 of Hu and Chen (2022). Each record ``i`` is compared
    with every other record ``j``, in any group, and the comparison is credited
    to the group of ``i``. A pair is skipped when the earlier record is
    censored, or both times are equal and both censored. Otherwise it scores 1
    if the risks are ordered like the outcomes and 0 if reversed; tied risks
    score 0.5. At equal times, two events score 1 for equal risks and 0.5
    otherwise; one event and one censored record score 1 if the event has the
    higher risk and 0.5 otherwise. A group's concordance fraction is its total
    score over its number of pairs.

    This differs from :func:`concordance_index`, which counts each pair once
    and treats equal times differently.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Risk scores, shape ``[n]``; higher means earlier events.
        group: Discrete sensitive attribute, shape ``[n]``.
        chunk_size: Rows compared at once, to bound memory.

    Returns:
        The gap as a fraction between 0 and 1 (the paper reports it times
        100). Groups without comparable pairs are ignored; NaN when fewer than
        two groups have any.

    Raises:
        ValueError: For empty or mismatched inputs.

    Examples:
        >>> gap = concordance_imparity(
        ...     [1, 2, 3, 4], [1, 1, 1, 1], [4.0, 3.0, 1.0, 2.0], [0, 0, 1, 1])
        >>> round(gap, 4)
        0.3333
    """
    duration, event = _as_arrays(duration, event)
    risk = np.asarray(risk, dtype=float).reshape(-1)
    if risk.shape != duration.shape:
        raise ValueError("risk must have the same length as duration")
    group, n_groups = _as_groups(group, duration.size)
    score = np.zeros(duration.size)
    pairs = np.zeros(duration.size)
    for start in range(0, duration.size, chunk_size):
        rows = np.arange(start, min(start + chunk_size, duration.size))
        time_i, event_i = duration[rows, None], event[rows, None]
        earlier = time_i < duration
        later = time_i > duration
        equal = time_i == duration
        use = (earlier & event_i) | (later & event) | (equal & (event_i | event))
        use[np.arange(rows.size), rows] = False
        diff = risk[rows, None] - risk
        higher, lower, same = diff > 0, diff < 0, diff == 0
        both = equal & event_i & event
        favored = (equal & event_i & ~event & higher) | (
            equal & ~event_i & event & lower
        )
        value = np.select(
            [earlier, later, both],
            [
                higher + 0.5 * same,
                lower + 0.5 * same,
                np.where(same, 1.0, 0.5),
            ],
            default=np.where(favored, 1.0, 0.5),
        )
        score[rows] = (value * use).sum(axis=1)
        pairs[rows] = use.sum(axis=1)
    total = np.bincount(group, weights=score, minlength=n_groups)
    count = np.bincount(group, weights=pairs, minlength=n_groups)
    fraction = total[count > 0] / count[count > 0]
    if fraction.size < 2:
        return float("nan")
    return float(fraction.max() - fraction.min())


def group_fairness(
    risk: ArrayLike, group: ArrayLike, smoothing: float = 0.0
) -> float:
    """Largest gap between a group's mean partial hazard and the overall mean.

    The :math:`F_G` measure of Keya et al. (2021) as used by Hu and Chen
    (2022), computed on ``exp(risk)``. It ignores outcomes, and it shrinks if
    all risks are scaled toward zero, so compare it alongside accuracy.

    Args:
        risk: Log partial hazards, shape ``[n]``.
        group: Discrete sensitive attribute, shape ``[n]``.
        smoothing: 0 (default) is the paper's definition. A positive value
            replaces each group mean with ``(sum + smoothing / 2) / (size +
            smoothing)``; the authors' released code uses 1.

    Returns:
        The largest absolute gap.

    Raises:
        ValueError: For empty, non-finite or mismatched inputs, or negative
            smoothing.

    Examples:
        >>> import math
        >>> risk = [0.0, 0.0, math.log(3), math.log(3)]
        >>> round(group_fairness(risk, [0, 0, 1, 1]), 4)
        1.0
    """
    risk = np.asarray(risk, dtype=float).reshape(-1)
    if risk.size == 0 or not np.isfinite(risk).all():
        raise ValueError("risk must be non-empty and finite")
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative")
    group, n_groups = _as_groups(group, risk.size)
    hazard = np.exp(risk)
    total = np.bincount(group, weights=hazard, minlength=n_groups)
    size = np.bincount(group, minlength=n_groups)
    means = (total + smoothing / 2) / (size + smoothing)
    return float(np.abs(means - hazard.mean()).max())


def survival_metrics_fn(
    duration,
    event,
    risk,
    survival: np.ndarray | None = None,
    time_grid: Sequence[float] | None = None,
    times: Sequence[float] = (),
) -> dict[str, float]:
    """Concordance plus Brier score and AUC at chosen horizons.

    The Brier score at a horizon ``t`` reads each survival curve linearly
    interpolated at ``t``; before the first grid time the curve starts from
    ``S(0) = 1``. A horizon after the last grid time raises ``ValueError``.
    The AUC uses ``risk`` and needs no grid.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Risk scores, shape ``[n]``; higher means earlier events.
        survival: Optional predicted survival curves, shape ``[n, m]``, on
            ``time_grid``. Needed for the Brier scores.
        time_grid: The ``m`` increasing times of ``survival``.
        times: Horizons for ``brier@t`` (with ``survival``) and ``auc@t``.

    Returns:
        ``{"c_index": ..., "auc@t": ..., "brier@t": ...}``.

    Examples:
        >>> survival_metrics_fn([1, 2, 3], [1, 1, 0], [3.0, 2.0, 1.0])
        {'c_index': 1.0}
        >>> out = survival_metrics_fn(
        ...     [1, 3], [1, 0], [1.0, 0.0], survival=[[0.0, 0.0], [1.0, 0.5]],
        ...     time_grid=[1.0, 3.0], times=[2.0])
        >>> round(out["brier@2"], 4)  # S(2) = 0.75 for the second record
        0.0312
    """
    out = {"c_index": concordance_index(duration, event, risk)}
    if survival is not None and len(times) > 0 and time_grid is None:
        raise ValueError("time_grid is needed with survival")
    for t in times:
        out[f"auc@{t:g}"] = cumulative_dynamic_auc(duration, event, risk, t)
        if survival is not None:
            surv = _survival_at(survival, time_grid, t)
            out[f"brier@{t:g}"] = ipcw_brier_score(duration, event, surv, t)
    return out


def _as_risk(risk: ArrayLike, n: int) -> np.ndarray:
    """Return finite risk scores as a flat array with one value per sample.

    Args:
        risk: One score per record.
        n: Expected number of records.

    Returns:
        The scores as a flat float array.

    Example:
        >>> _as_risk([[0.5], [1.0]], 2)
        array([0.5, 1. ])
    """
    risk = np.asarray(risk, dtype=float).reshape(-1)
    if risk.size != n or not np.isfinite(risk).all():
        raise ValueError("risk must hold one finite score per record")
    return risk


def _log_risk_sets(duration: np.ndarray, risk: np.ndarray) -> np.ndarray:
    """``log sum_{j: Y_j >= Y_i} exp(risk_j)`` for every record ``i``.

    Args:
        duration: Observed times, shape ``[n]``.
        risk: Risk scores, shape ``[n]``.

    Returns:
        Log of each record's risk-set sum, shape ``[n]``.

    Example:
        >>> value = _log_risk_sets(np.array([1.0, 2.0]), np.zeros(2))
        >>> np.allclose(value, np.log([2.0, 1.0]))
        True
    """
    order = np.argsort(duration, kind="stable")
    tail = np.logaddexp.accumulate(risk[order][::-1])[::-1]
    return tail[np.searchsorted(duration[order], duration, side="left")]


def log_partial_likelihood(
    duration: ArrayLike, event: ArrayLike, risk: ArrayLike
) -> float:
    """Cox log partial likelihood per observed event; higher is better.

    Risk sets hold every record whose time is at least the event time
    (Breslow's treatment of ties). The value depends on how many records are
    evaluated together, so compare models on the same data only.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Log hazard ratios, shape ``[n]``.

    Returns:
        The mean over events, or NaN without events.

    Examples:
        >>> round(log_partial_likelihood([1, 2], [1, 1], [0.0, 0.0]), 4)
        -0.3466
    """
    duration, event = _as_arrays(duration, event)
    risk = _as_risk(risk, duration.size)
    if not event.any():
        return float("nan")
    return float((risk - _log_risk_sets(duration, risk))[event].mean())


def breslow_survival(
    train_duration: ArrayLike,
    train_event: ArrayLike,
    train_risk: ArrayLike,
    risk: ArrayLike,
    times: ArrayLike,
) -> np.ndarray:
    """Survival curves of a Cox model using the Breslow baseline hazard.

    The baseline cumulative hazard is estimated on the training records and
    the curve of a new record is ``exp(-H0(t) * exp(risk))``. Curves are step
    functions that stay flat after the last training event time.

    Args:
        train_duration: Training times, shape ``[m]``.
        train_event: Training event indicators, shape ``[m]``.
        train_risk: The model's log hazard ratios for the training records.
        risk: Log hazard ratios of the records to predict, shape ``[n]``.
        times: Times at which to evaluate the curves, shape ``[t]``.

    Returns:
        Survival probabilities of shape ``[n, t]``.

    Examples:
        >>> curves = breslow_survival([1, 2], [1, 1], [0, 0], [0.0], [0.5, 1, 2])
        >>> curves.round(4).tolist()
        [[1.0, 0.6065, 0.2231]]
    """
    train_duration, train_event = _as_arrays(train_duration, train_event)
    train_risk = _as_risk(train_risk, train_duration.size)
    risk = np.asarray(risk, dtype=float).reshape(-1)
    times = np.asarray(times, dtype=float).reshape(-1)
    # Centering both sets of scores leaves the curves unchanged and avoids
    # overflow.
    center = train_risk.mean()
    log_sets = _log_risk_sets(train_duration, train_risk - center)
    order = np.argsort(train_duration, kind="stable")
    steps = np.where(train_event, np.exp(-log_sets), 0.0)[order]
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    h0 = cumulative[np.searchsorted(train_duration[order], times, side="right")]
    return np.exp(-np.outer(np.exp(risk - center), h0))


def integrated_ipcw_brier_score(
    duration: ArrayLike,
    event: ArrayLike,
    survival: ArrayLike,
    times: ArrayLike,
    censoring_duration: ArrayLike | None = None,
    censoring_event: ArrayLike | None = None,
) -> float:
    """IPCW Brier score integrated over time, as ``scikit-survival`` defines it.

    The censoring survival ``G`` is a Kaplan-Meier step function fitted on
    ``censoring_duration`` and ``censoring_event`` (usually the training
    records), or on the evaluated records when they are omitted. At each time
    a record with an earlier event weighs ``1 / G(Y_i)``, a record still at
    risk weighs ``1 / G(t)``, and terms with ``G = 0`` are dropped. The
    scores are integrated with the trapezoidal rule and divided by the length
    of the time range.

    This differs from
    :func:`~pyhealth.metrics.survival_curve.integrated_brier_score_td`,
    which interpolates ``G`` linearly, always fits it on the evaluated
    records and averages over grid points. The two can disagree noticeably
    when ``G`` becomes small.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        survival: Predicted ``S(t | x)``, shape ``[n, t]``.
        times: At least two increasing times, shape ``[t]``.
        censoring_duration: Optional times used to estimate ``G``.
        censoring_event: Event indicators belonging to ``censoring_duration``.

    Returns:
        The integrated score; lower is better.

    Raises:
        ValueError: If shapes disagree, times do not increase, or only one of
            the censoring arguments is given.

    Examples:
        >>> integrated_ipcw_brier_score(
        ...     [1, 3], [1, 1], [[0.0, 0.0], [1.0, 1.0]], [1.0, 2.0])
        0.0
    """
    duration, event = _as_arrays(duration, event)
    times = np.asarray(times, dtype=float).reshape(-1)
    if times.size < 2 or np.any(np.diff(times) <= 0):
        raise ValueError("give at least two increasing times")
    survival = np.asarray(survival, dtype=float)
    if survival.shape != (duration.size, times.size):
        raise ValueError("survival must have shape [n, len(times)]")
    if (censoring_duration is None) != (censoring_event is None):
        raise ValueError("give both censoring arguments or neither")
    if censoring_duration is None:
        censoring_duration, censoring_event = duration, event
    knots, g = _reverse_kaplan_meier(*_as_arrays(censoring_duration, censoring_event))

    def inverse(t: np.ndarray) -> np.ndarray:
        """Inverse censoring probability at the given step indices.

        Args:
            t: Indices into the censoring survival steps.

        Returns:
            ``1 / G`` at those steps, and 0 where ``G`` is 0.

        Example:
            >>> weights = inverse(np.searchsorted(times, duration))  # inside the caller
        """
        value = g[np.searchsorted(knots, t, side="right")]
        return np.divide(1.0, value, out=np.zeros_like(value), where=value > 0)

    case = (duration[:, None] <= times[None, :]) & event[:, None]
    at_risk = duration[:, None] > times[None, :]
    terms = case * survival**2 * inverse(duration)[:, None]
    terms = terms + at_risk * (1.0 - survival) ** 2 * inverse(times)[None, :]
    scores = terms.mean(axis=0)
    area = ((scores[1:] + scores[:-1]) / 2 * np.diff(times)).sum()
    return float(area / (times[-1] - times[0]))


def _reverse_kaplan_meier(
    duration: np.ndarray, event: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Censoring survival ``(times, G)``, where ``G`` starts with ``G(0) = 1``.

    At tied times events leave the risk set before censorings.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an event and 0 for censoring, shape ``[n]``.

    Returns:
        The distinct times ``[t]`` and the censoring survival ``[t + 1]``.

    Example:
        >>> times, g = _reverse_kaplan_meier(np.array([1.0, 2.0]), np.array([0.0, 1.0]))
        >>> g
        array([1. , 0.5, 0.5])
    """
    times, index = np.unique(duration, return_inverse=True)
    total = np.bincount(index.reshape(-1), minlength=times.size)
    events = np.bincount(index.reshape(-1), weights=event, minlength=times.size)
    censored = total - events
    at_risk = np.cumsum(total[::-1])[::-1] - events
    factor = 1.0 - np.divide(
        censored, at_risk, out=np.zeros_like(censored), where=at_risk > 0
    )
    return times, np.concatenate([[1.0], np.cumprod(factor)])


def mean_cumulative_dynamic_auc(
    duration: ArrayLike, event: ArrayLike, risk: ArrayLike, times: ArrayLike
) -> float:
    """Time-dependent AUC averaged over several horizons.

    Each horizon's :func:`cumulative_dynamic_auc` is weighted by the drop of
    the Kaplan-Meier survival curve since the previous horizon, the average
    used by ``scikit-survival``.

    Args:
        duration: Observed times, shape ``[n]``.
        event: 1 for an observed event, 0 for censoring, shape ``[n]``.
        risk: Risk scores, shape ``[n]``; higher means earlier events.
        times: Increasing horizons.

    Returns:
        The weighted mean AUC, or NaN when it is undefined.

    Examples:
        >>> mean_cumulative_dynamic_auc(
        ...     [1, 2, 3, 4], [1, 1, 1, 1], [4, 3, 2, 1], [1.5, 2.5])
        1.0
    """
    duration, event = _as_arrays(duration, event)
    times = np.unique(np.asarray(times, dtype=float))
    event_times = np.unique(duration[event])
    at_risk = np.array([(duration >= t).sum() for t in event_times], dtype=float)
    deaths = np.array([((duration == t) & event).sum() for t in event_times])
    survival = np.concatenate([[1.0], np.cumprod(1.0 - deaths / at_risk)])
    at_times = survival[np.searchsorted(event_times, times, side="right")]
    weights = -np.diff(np.concatenate([[1.0], at_times]))
    used = weights > 0
    if not used.any():
        return float("nan")
    aucs = [cumulative_dynamic_auc(duration, event, risk, t) for t in times[used]]
    return float(np.dot(aucs, weights[used]) / weights[used].sum())


def individual_fairness(
    risk: ArrayLike,
    features: ArrayLike,
    scale: float = 0.01,
    chunk_size: int = 512,
) -> float:
    """Individual fairness F_I of Keya et al.: similar patients, similar hazards.

    Sums ``[|exp(f_i) - exp(f_j)| - scale * ||x_i - x_j||]_+`` over pairs
    ``i < j`` and divides by ``n (n - 1)``, as the code released with Hu and
    Chen (2022) does. Their paper writes the sum without this divisor. The
    value depends on the scale of ``risk`` and of ``features``; the released
    code first scales each standardized feature vector to unit length.

    Args:
        risk: Log hazard ratios, shape ``[n]``.
        features: Feature vectors, shape ``[n, d]``.
        scale: The factor gamma; 0.01 in the paper.
        chunk_size: Rows compared at once, to bound memory.

    Returns:
        A non-negative value, or NaN for fewer than two records.

    Raises:
        ValueError: If the inputs do not match.

    Examples:
        >>> individual_fairness([0.0, 0.0], [[0.0], [1.0]])
        0.0
    """
    features = np.asarray(features, dtype=float)
    if features.ndim != 2:
        raise ValueError("features must have shape [n, d]")
    n = len(features)
    hazard = np.exp(_as_risk(risk, n))
    if n < 2:
        return float("nan")
    total = 0.0
    for start in range(0, n, chunk_size):
        rows = slice(start, start + chunk_size)
        squared = np.zeros((len(hazard[rows]), n))
        for column in features.T:
            squared += (column[rows, None] - column[None, :]) ** 2
        excess = np.abs(hazard[rows, None] - hazard[None, :])
        excess -= scale * np.sqrt(squared)
        total += float(np.maximum(excess, 0.0).sum())
    # Every unordered pair was counted twice; the diagonal adds nothing.
    return total / 2.0 / (n * (n - 1))


def intersectional_fairness(
    risk: ArrayLike, groups: Sequence[ArrayLike], smoothing: float = 0.0
) -> float:
    """Intersectional fairness of Keya et al. over combinations of attributes.

    The largest ``|log h(s) - log h(s')|`` between the mean hazard ratios
    ``h`` of two intersectional subgroups that occur in the data.

    Args:
        risk: Log hazard ratios, shape ``[n]``.
        groups: One label array per sensitive attribute, each of shape
            ``[n]``.
        smoothing: Pseudo-count as in :func:`group_fairness`.

    Returns:
        A non-negative value, or NaN with fewer than two subgroups.

    Raises:
        ValueError: If no attribute is given or the inputs do not match.

    Examples:
        >>> import math
        >>> value = intersectional_fairness([0.0, math.log(2)], [[0, 1], [0, 0]])
        >>> round(value, 4)
        0.6931
    """
    risk = np.asarray(risk, dtype=float).reshape(-1)
    risk = _as_risk(risk, risk.size)
    if len(groups) == 0:
        raise ValueError("give at least one attribute")
    if smoothing < 0:
        raise ValueError("smoothing must not be negative")
    codes = np.stack([_as_groups(g, risk.size)[0] for g in groups], axis=1)
    _, subgroup = np.unique(codes, axis=0, return_inverse=True)
    subgroup = subgroup.reshape(-1)
    count = np.bincount(subgroup)
    if len(count) < 2:
        return float("nan")
    total = np.bincount(subgroup, weights=np.exp(risk))
    logs = np.log((total + smoothing / 2) / (count + smoothing))
    return float(logs.max() - logs.min())


def cox_evaluation_fn(
    train_duration: ArrayLike,
    train_event: ArrayLike,
    train_risk: ArrayLike,
    duration: ArrayLike,
    event: ArrayLike,
    risk: ArrayLike,
    features: ArrayLike,
    groups: Mapping[str, Sequence],
    smoothing: float = 0.0,
) -> dict[str, float]:
    """All accuracy and fairness metrics of Hu and Chen (2022) for a Cox model.

    Time points follow the code released with the paper: the AUC averages 15
    horizons between the 5th and 81st percentile of the evaluated times, and
    the integrated Brier score uses 50 times from the larger of the two
    minimum times up to, but excluding, the largest evaluated time. As there,
    the Brier score estimates censoring on the training records. The AUC
    estimates it on the evaluated records, unlike the released code.

    Predictions and outcomes are matched record by record. The released script
    passes them to the Brier score in different row orders, so published
    values of that metric are not reproduced.

    ``f_individual`` and the group measures compare ``exp(risk)``, so adding a
    constant to every score changes them although a Cox model's ranking and
    likelihood stay the same. Compare them with care between models whose
    scores have different offsets, such as networks with an output bias.

    Args:
        train_duration: Training times, for the Breslow baseline hazard.
        train_event: Training event indicators.
        train_risk: Log hazard ratios of the training records.
        duration: Times of the evaluated records, shape ``[n]``.
        event: Their event indicators.
        risk: Their log hazard ratios.
        features: Their model inputs ``[n, d]``. Each vector is scaled to unit
            length for the individual fairness distance.
        groups: ``{attribute: labels}``. All attributes enter the
            intersectional measure.
        smoothing: Pseudo-count for the group and intersectional measures; the
            released code uses 1.

    Returns:
        ``c_index``, ``auc``, ``lpl``, ``ibs``, ``f_individual`` and
        ``f_intersectional``, plus for each attribute ``ci_<name>`` (a
        fraction), ``f_group_<name>`` and ``f_average_<name>``, the mean of
        the individual, group and intersectional measures.

    Examples:
        >>> time, event = [1, 2, 3, 4, 5, 6], [1, 1, 0, 1, 1, 0]
        >>> risk = [2.0, 1.5, 1.0, 0.5, 0.0, -0.5]
        >>> out = cox_evaluation_fn(
        ...     time, event, risk, time, event, risk,
        ...     [[r, 1.0] for r in risk], {"sex": [0, 1, 0, 1, 0, 1]})
        >>> sorted(out)[:4]
        ['auc', 'c_index', 'ci_sex', 'f_average_sex']
        >>> out["c_index"]
        1.0
    """
    duration, event = _as_arrays(duration, event)
    train_duration, train_event = _as_arrays(train_duration, train_event)
    risk = _as_risk(risk, duration.size)
    features = np.asarray(features, dtype=float)
    length = np.linalg.norm(features, axis=1, keepdims=True)
    unit = features / np.where(length > 0, length, 1.0)
    start = max(train_duration.min(), duration.min())
    grid = np.linspace(start, duration.max(), 50, endpoint=False)
    curves = breslow_survival(train_duration, train_event, train_risk, risk, grid)
    horizons = np.percentile(duration, np.linspace(5, 81, 15))
    out = {
        "c_index": concordance_index(duration, event, risk),
        "auc": mean_cumulative_dynamic_auc(duration, event, risk, horizons),
        "lpl": log_partial_likelihood(duration, event, risk),
        "ibs": integrated_ipcw_brier_score(
            duration, event, curves, grid, train_duration, train_event
        ),
        "f_individual": individual_fairness(risk, unit),
        "f_intersectional": intersectional_fairness(
            risk, list(groups.values()), smoothing
        ),
    }
    for name, labels in groups.items():
        out[f"ci_{name}"] = concordance_imparity(duration, event, risk, labels)
        out[f"f_group_{name}"] = group_fairness(risk, labels, smoothing)
        out[f"f_average_{name}"] = (
            out["f_individual"] + out[f"f_group_{name}"] + out["f_intersectional"]
        ) / 3
    return out
