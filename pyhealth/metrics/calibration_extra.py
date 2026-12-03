"""Calibration metrics from the CaliForest paper.

Author: Manivannan Palanichamy
NetID: mp94

Paper: CaliForest: Calibrated Random Forest for Health Data (Park and Ho,
CHIL 2020). https://dl.acm.org/doi/10.1145/3368555.3384461

PyHealth already ships Expected Calibration Error and a top-1 Brier score in
``pyhealth.metrics.calibration``. The CaliForest paper, however, reports its
results with a different set of statistics: the Hosmer-Lemeshow test, the
Spiegelhalter Z-test, a scaled (skill) Brier score, and reliability curves.
Those were missing, so the paper's central claim could not be checked inside
PyHealth. This module fills that gap. Everything here is for the binary
setting, where ``y_prob`` is the predicted probability of the positive class.

References:
    [1] Hosmer, D. W. and Lemeshow, S. Applied Logistic Regression. 1980.
    [2] Spiegelhalter, D. J. Probabilistic prediction in patient management
        and clinical trials. Statistics in Medicine, 1986.
    [3] Brier, G. W. Verification of forecasts expressed in terms of
        probability. Monthly Weather Review, 1950.
"""

from __future__ import annotations

import numpy as np
from scipy import stats


def _as_binary(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Flatten inputs to 1-D float arrays and sanity-check them."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_prob = np.asarray(y_prob, dtype=float).reshape(-1)
    if y_true.shape != y_prob.shape:
        raise ValueError("y_true and y_prob must have the same length")
    if y_true.size == 0:
        raise ValueError("empty input")
    return y_true, y_prob


def reliability_curve(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> dict[str, np.ndarray]:
    """Reliability (calibration) curve over equal-width probability bins.

    Args:
        y_true: Binary labels, shape (N,).
        y_prob: Predicted positive-class probability, shape (N,).
        n_bins: Number of equal-width bins across [0, 1]. Defaults to 10.

    Returns:
        A dict with ``mean_predicted`` (average prediction in each non-empty
        bin), ``observed_frequency`` (positive rate in that bin), and
        ``count`` (number of points). A perfectly calibrated model has
        ``observed_frequency`` close to ``mean_predicted`` everywhere.

    Examples:
        >>> y = np.array([0, 0, 1, 1])
        >>> p = np.array([0.1, 0.2, 0.8, 0.9])
        >>> out = reliability_curve(y, p, n_bins=2)
        >>> list(out["count"])
        [2, 2]
    """
    y_true, y_prob = _as_binary(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # clip so a prediction of exactly 1.0 lands in the last bin
    bin_ids = np.clip(np.digitize(y_prob, edges[1:-1]), 0, n_bins - 1)

    mean_pred, obs_freq, count = [], [], []
    for b in range(n_bins):
        mask = bin_ids == b
        n = int(mask.sum())
        if n == 0:
            continue
        mean_pred.append(float(y_prob[mask].mean()))
        obs_freq.append(float(y_true[mask].mean()))
        count.append(n)
    return {
        "mean_predicted": np.asarray(mean_pred),
        "observed_frequency": np.asarray(obs_freq),
        "count": np.asarray(count),
    }


def hosmer_lemeshow(
    y_true: np.ndarray, y_prob: np.ndarray, n_groups: int = 10
) -> dict[str, float]:
    """Hosmer-Lemeshow goodness-of-fit test for calibration.

    Patients are sorted by predicted risk and split into ``n_groups`` groups
    of roughly equal size. Within each group the observed and expected event
    counts are compared. A large statistic (small p-value) means the predicted
    probabilities do not match the observed outcomes, i.e. poor calibration.

    Args:
        y_true: Binary labels, shape (N,).
        y_prob: Predicted positive-class probability, shape (N,).
        n_groups: Number of risk groups (deciles by default).

    Returns:
        Dict with ``statistic``, ``p_value`` and ``dof``. Higher p-value is
        better here (the model is not rejected).

    Examples:
        >>> y = np.array([0, 0, 0, 1, 0, 1, 1, 1])
        >>> p = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        >>> res = hosmer_lemeshow(y, p, n_groups=2)
        >>> res["dof"]
        0
    """
    y_true, y_prob = _as_binary(y_true, y_prob)
    order = np.argsort(y_prob)
    y_true = y_true[order]
    y_prob = y_prob[order]

    groups = np.array_split(np.arange(len(y_prob)), n_groups)
    statistic = 0.0
    used = 0
    for g in groups:
        if len(g) == 0:
            continue
        used += 1
        obs_pos = y_true[g].sum()
        exp_pos = y_prob[g].sum()
        obs_neg = len(g) - obs_pos
        exp_neg = len(g) - exp_pos
        if exp_pos > 0:
            statistic += (obs_pos - exp_pos) ** 2 / exp_pos
        if exp_neg > 0:
            statistic += (obs_neg - exp_neg) ** 2 / exp_neg

    dof = max(used - 2, 0)
    if dof == 0:
        p_value = float("nan")
    else:
        p_value = float(stats.chi2.sf(statistic, dof))
    return {"statistic": float(statistic), "p_value": p_value, "dof": int(dof)}


def spiegelhalter_z(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Spiegelhalter Z-test for calibration.

    Z is standard-normal under the null that the probabilities are well
    calibrated, so a value far from 0 (small p-value) indicates miscalibration.

    Args:
        y_true: Binary labels, shape (N,).
        y_prob: Predicted positive-class probability, shape (N,).

    Returns:
        Dict with ``z`` and ``p_value`` (two-sided).

    Examples:
        >>> y = np.array([0, 1, 0, 1])
        >>> p = np.array([0.5, 0.5, 0.5, 0.5])
        >>> round(spiegelhalter_z(y, p)["z"], 6)
        0.0
    """
    y_true, y_prob = _as_binary(y_true, y_prob)
    numerator = np.sum((y_true - y_prob) * (1.0 - 2.0 * y_prob))
    denominator = np.sum((1.0 - 2.0 * y_prob) ** 2 * y_prob * (1.0 - y_prob))
    if denominator <= 0:
        return {"z": 0.0, "p_value": 1.0}
    z = float(numerator / np.sqrt(denominator))
    p_value = float(2.0 * stats.norm.sf(abs(z)))
    return {"z": z, "p_value": p_value}


def scaled_brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Scaled Brier score (Brier skill score), in (-inf, 1].

    The raw Brier score is rescaled against a no-skill model that always
    predicts the overall event rate. 1.0 is perfect, 0.0 means no better than
    predicting the prevalence, and negative means worse than that baseline.

    Args:
        y_true: Binary labels, shape (N,).
        y_prob: Predicted positive-class probability, shape (N,).

    Returns:
        The scaled Brier score as a float.

    Examples:
        >>> y = np.array([0, 0, 1, 1])
        >>> scaled_brier_score(y, y.astype(float))
        1.0
    """
    y_true, y_prob = _as_binary(y_true, y_prob)
    brier = np.mean((y_prob - y_true) ** 2)
    prevalence = y_true.mean()
    reference = prevalence * (1.0 - prevalence)
    if reference == 0:
        # only one class present; the reference is degenerate
        return float("nan")
    return float(1.0 - brier / reference)


def calibration_report(
    y_true: np.ndarray, y_prob: np.ndarray, n_groups: int = 10
) -> dict[str, float]:
    """Bundle the paper's calibration statistics into one dict.

    Args:
        y_true: Binary labels, shape (N,).
        y_prob: Predicted positive-class probability, shape (N,).
        n_groups: Number of groups for Hosmer-Lemeshow. Defaults to 10.

    Returns:
        Dict with ``hl_statistic``, ``hl_p_value``, ``spiegelhalter_z``,
        ``spiegelhalter_p_value`` and ``scaled_brier``.

    Examples:
        >>> y = np.array([0, 1, 0, 1])
        >>> report = calibration_report(y, np.array([0.2, 0.7, 0.3, 0.8]))
        >>> "scaled_brier" in report
        True
    """
    hl = hosmer_lemeshow(y_true, y_prob, n_groups=n_groups)
    sz = spiegelhalter_z(y_true, y_prob)
    return {
        "hl_statistic": hl["statistic"],
        "hl_p_value": hl["p_value"],
        "spiegelhalter_z": sz["z"],
        "spiegelhalter_p_value": sz["p_value"],
        "scaled_brier": scaled_brier_score(y_true, y_prob),
    }
