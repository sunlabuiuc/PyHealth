"""Reference values for judging observed coverage, and patient-level uncertainty.

For split conformal prediction with ``n`` calibration points, coverage over the draw of
the calibration set follows Beta(k, n + 1 - k) with k = ceil((1 - alpha)(n + 1)), and the
covered share of ``m`` test points is Beta-Binomial (Angelopoulos and Bates, "A Gentle
Introduction to Conformal Prediction", https://arxiv.org/abs/2107.07511, section 3.2 and
appendix C). The same distribution holds exactly for random calibration/test partitions
of a fixed pool of exchangeable points with distinct scores. It is a reference for
marginal split conformal methods with one sample per patient; several samples per
patient widen the real spread.
"""

import math

import numpy as np


def coverage_reference(n_calibration, n_test, alpha):
    """Mean and standard deviation of the observed coverage under exchangeability.

    Args:
        n_calibration: Calibration set size.
        n_test: Test set size.
        alpha: Target miscoverage.

    Returns:
        ``(mean, sd)`` of the share of test points covered. When the calibration set is
        too small for ``alpha`` every label is included, so this is ``(1.0, 0.0)``.

    Examples:
        >>> mean, sd = coverage_reference(99, 1000, 0.1)
        >>> round(mean, 3), round(sd, 3)
        (0.9, 0.031)
        >>> coverage_reference(5, 100, 0.1)
        (1.0, 0.0)
    """
    if n_calibration < 1 or n_test < 1 or not 0.0 < alpha < 1.0:
        raise ValueError("need n_calibration >= 1, n_test >= 1 and alpha in (0, 1)")
    # The 1e-9 matches the guard of the conformal quantile itself.
    k = math.ceil((1 - alpha) * (n_calibration + 1) - 1e-9)
    a, b = k, n_calibration + 1 - k  # b = 0 when the set is too small: mean 1, sd 0
    total = a + b
    variance = a * b * (total + n_test) / (n_test * total**2 * (total + 1))

    return a / total, math.sqrt(variance)


_DRAWS_AT_ONCE = 2_000_000  # patient indices held in memory together


def patient_bootstrap_interval(
    covered, patient_ids, *, n_resamples=2000, level=0.95, seed=0
):
    """Percentile interval of a per-sample rate, resampling whole patients.

    Samples of one patient are correlated, so resampling them one by one would give an
    interval that is too narrow.

    Args:
        covered: One value per sample, e.g. 1 if its label is in the prediction set.
        patient_ids: One patient id per sample.
        n_resamples: Bootstrap resamples.
        level: Interval level.
        seed: Seed of the resampling.

    Returns:
        ``(low, high)``.

    Examples:
        >>> low, high = patient_bootstrap_interval(
        ...     [1, 1, 1, 0], ["a", "a", "b", "c"], n_resamples=500
        ... )
        >>> 0.0 <= low <= 0.75 <= high <= 1.0
        True
    """
    values = np.asarray(covered, dtype=float)
    ids = np.asarray([str(p) for p in patient_ids])
    if values.ndim != 1 or len(values) != len(ids) or len(values) == 0:
        raise ValueError("covered and patient_ids must be equally long and nonempty")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")

    _, patient = np.unique(ids, return_inverse=True)
    sums = np.bincount(patient, weights=values)
    counts = np.bincount(patient)
    # A block of resamples at a time: all of them at once would take several GB
    # for tens of thousands of patients. The draws are the same either way.
    rng = np.random.default_rng(seed)
    block = max(1, _DRAWS_AT_ONCE // len(counts))
    rates = []
    for start in range(0, n_resamples, block):
        size = (min(block, n_resamples - start), len(counts))
        draws = rng.integers(0, len(counts), size=size)
        rates.append(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))
    rates = np.concatenate(rates)
    tail = (1.0 - level) / 2.0

    return float(np.quantile(rates, tail)), float(np.quantile(rates, 1.0 - tail))
