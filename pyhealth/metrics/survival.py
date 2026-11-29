"""Metrics for right-censored survival predictions.

Harrell's concordance index ranks risk scores; the inverse-probability-of-
censoring weighted (IPCW) Brier score (Graf et al., 1999) and the cumulative /
dynamic AUC (Uno et al., 2007) evaluate predictions at a time horizon. The
censoring distribution is estimated with the Kaplan-Meier estimator of the
censoring times on the evaluated data.

Two group fairness metrics for risk scores follow Hu and Chen (2022),
https://arxiv.org/abs/2211.10508: concordance imparity (Zhang and Weiss, 2022)
and the group fairness measure of Keya et al. (2021). For both, 0 is fairest.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = [
    "concordance_imparity",
    "concordance_index",
    "cumulative_dynamic_auc",
    "group_fairness",
    "ipcw_brier_score",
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


def _as_groups(group, n: int) -> tuple[np.ndarray, int]:
    group = np.asarray(group).reshape(-1)
    if group.size != n:
        raise ValueError("group must have one value per record")
    values, index = np.unique(group, return_inverse=True)
    return index.reshape(-1), len(values)


def concordance_imparity(duration, event, risk, group, chunk_size: int = 1024) -> float:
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


def group_fairness(risk, group, smoothing: float = 0.0) -> float:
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
