"""Conformal factuality: keep only the claims of a generated text whose score clears a calibrated threshold.

Paper:
    Mohri C., Hashimoto T. Language Models with Conformal Factuality Guarantees. ICML 2024.
    https://arxiv.org/abs/2402.10978

A generated text is split into claims; every claim has a confidence score and (on calibration data) a label,
true or false. For each calibration text the *conformity score* is the highest score among its false claims
(``-inf`` if all its claims are true). With ``n`` calibration texts the threshold is the ``k``-th smallest
conformity score, ``k = ceil((n + 1)(1 - alpha))``; a claim is kept when its score is strictly above the
threshold. Then, for an exchangeable new text, ``P(every kept claim is true) >= 1 - alpha``.
"""

from collections.abc import Sequence

import numpy as np

__all__ = ["ConformalFactuality", "FixedClaimThreshold", "KeepAllClaims", "factuality_metrics"]


def _as_arrays(scores: Sequence[float], labels: Sequence[bool] | None = None):
    s = np.asarray(scores, dtype=float).reshape(-1)
    if labels is None:
        return s
    y = np.asarray(labels, dtype=bool).reshape(-1)
    if s.shape != y.shape:
        raise ValueError("a text needs one label per claim score")
    return s, y


class ConformalFactuality:
    """Split-conformal claim filtering with a marginal factuality guarantee.

    Args:
        alpha: Miscoverage level in ``(0, 1)``: the chance that some kept claim is false.

    Attributes:
        threshold: Fitted threshold: claims with a score above it are kept. ``+inf`` when the calibration set is
            too small for the level (nothing is kept), ``-inf`` when no calibration text has a false claim.

    Examples:
        >>> cf = ConformalFactuality(alpha=0.25)
        >>> cf.calibrate([[0.9, 0.2], [0.8], [0.7, 0.1], [0.95, 0.3]], [[True, False], [True], [True, False], [True, False]])
        >>> [bool(k.all()) for k in cf.filter([[0.99, 0.5]])]
        [True]
    """

    def __init__(self, alpha: float) -> None:
        if not 0.0 < float(alpha) < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {alpha}")
        self.alpha = float(alpha)
        self.threshold: float | None = None

    def calibrate(self, claim_scores: Sequence[Sequence[float]], claim_labels: Sequence[Sequence[bool]]) -> None:
        """Fit the threshold from calibration texts.

        Args:
            claim_scores: One list of claim scores per text (higher = more confident).
            claim_labels: One list of True/False labels per text, aligned with the scores.
        """
        if len(claim_scores) != len(claim_labels):
            raise ValueError("scores and labels must cover the same texts")
        conformity = []
        for scores, labels in zip(claim_scores, claim_labels):
            s, y = _as_arrays(scores, labels)
            false_scores = s[~y]
            conformity.append(false_scores.max() if false_scores.size else -np.inf)
        n = len(conformity)
        if n == 0:
            raise ValueError("calibration needs at least one text")
        k = int(np.ceil((n + 1) * (1.0 - self.alpha) - 1e-9))
        self.threshold = np.inf if k > n else float(np.sort(conformity)[k - 1])

    def filter(self, claim_scores: Sequence[Sequence[float]]) -> list[np.ndarray]:
        """Boolean keep-masks, one per text.

        Raises:
            RuntimeError: If :meth:`calibrate` has not been called.
        """
        if self.threshold is None:
            raise RuntimeError("calibrate() must be called before filter()")
        return [_as_arrays(s) > self.threshold for s in claim_scores]


class FixedClaimThreshold:
    """Keep claims whose score is at least a fixed value: no calibration, no guarantee.

    Args:
        threshold: Keep a claim when ``score >= threshold``.

    Examples:
        >>> [m.tolist() for m in FixedClaimThreshold(0.5).filter([[0.9, 0.2]])]
        [[True, False]]
    """

    def __init__(self, threshold: float) -> None:
        self.threshold = float(threshold)

    def calibrate(self, claim_scores, claim_labels) -> None:  # nothing is fitted
        return None

    def filter(self, claim_scores: Sequence[Sequence[float]]) -> list[np.ndarray]:
        return [_as_arrays(s) >= self.threshold for s in claim_scores]


class KeepAllClaims:
    """Keep every claim: the unfiltered model output.

    Examples:
        >>> [m.tolist() for m in KeepAllClaims().filter([[0.1, 0.2]])]
        [[True, True]]
    """

    def calibrate(self, claim_scores, claim_labels) -> None:
        return None

    def filter(self, claim_scores: Sequence[Sequence[float]]) -> list[np.ndarray]:
        return [np.ones(len(s), dtype=bool) for s in claim_scores]


def factuality_metrics(
    keep: Sequence[np.ndarray], claim_labels: Sequence[Sequence[bool]]
) -> dict[str, float]:
    """Factuality and informativeness of filtered texts.

    Args:
        keep: Keep-mask per text.
        claim_labels: True/False label per claim, aligned with the masks.

    Returns:
        ``factuality``: share of texts whose kept claims are all true (a text with nothing kept counts as
        factual); ``claims_kept``: share of all claims kept; ``true_claims_kept``: share of the true claims
        kept; ``empty_rate``: share of texts with nothing kept; ``mean_kept``: kept claims per text;
        ``false_claim_rate``: share of kept claims that are false.

    Examples:
        >>> factuality_metrics([np.array([True, False])], [[True, False]])["factuality"]
        1.0
    """
    n = len(keep)
    if n == 0 or n != len(claim_labels):
        raise ValueError("need the same, non-zero number of masks and label lists")
    ok = empty = kept_claims = total = true_total = true_kept = false_kept = 0
    for mask, labels in zip(keep, claim_labels):
        m = np.asarray(mask, dtype=bool); y = np.asarray(labels, dtype=bool)
        if m.shape != y.shape:
            raise ValueError("a mask needs one entry per claim")
        ok += int(not np.any(m & ~y)); empty += int(not m.any())
        kept_claims += int(m.sum()); total += y.size
        true_total += int(y.sum()); true_kept += int((m & y).sum()); false_kept += int((m & ~y).sum())
    return {
        "factuality": ok / n,
        "claims_kept": kept_claims / total if total else float("nan"),
        "true_claims_kept": true_kept / true_total if true_total else float("nan"),
        "empty_rate": empty / n,
        "mean_kept": kept_claims / n,
        "false_claim_rate": false_kept / kept_claims if kept_claims else 0.0,
    }
