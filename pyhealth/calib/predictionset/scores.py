"""Shared, pluggable conformity/nonconformity score functions.

This module separates the *score* used by a conformal-prediction-set method
from the *calibration/thresholding procedure* it's plugged into. These are
two independent axes: the choice of score ("threshold"/LAC vs "aps" vs
"margin") does not depend on how the resulting scores get turned into a
threshold (marginal quantile, per-class quantile, per-cluster quantile,
weighted quantile for covariate shift, or localized weighted quantile for
neighborhood methods).

Supported score types:

    - "threshold" (a.k.a. LAC, Sadinle, Lei, and Wasserman 2019): the score
      for class k is simply based on the model's predicted probability for
      k. Simple, but not adaptive to how "peaked" or "flat" the predicted
      distribution is.

    - "aps" (Adaptive Prediction Sets, Romano, Sesia, and Candes 2020;
      score definition as restated in Angelopoulos, Bates, Malik, and
      Jordan 2021, "Uncertainty Sets for Image Classifiers using Conformal
      Prediction", Algorithm 2): the score for class k is the cumulative
      sum of predicted probabilities for all classes ranked strictly above
      k, plus a Uniform(0,1)-randomized fraction of k's own probability::

          E(x, k) = sum_{j : pi(x,j) > pi(x,k)} pi(x,j) + U * pi(x,k)

      where pi(x, ·) are the model's predicted class probabilities and
      U ~ Uniform(0,1) is drawn once per example and reused across every
      candidate class k for that example (so the resulting prediction sets
      are "nested": the set of included classes is always a prefix of the
      classes sorted by decreasing probability). This adapts the set size
      to the model's confidence for each individual input, which the
      "threshold" score does not.

    - "margin" (Papadopoulos, Vovk, and Gammerman, "Conformal Prediction
      with Neural Networks," 19th IEEE ICTAI 2007, vol. 2, pp. 388-395;
      restated in Section 4.2 of Papadopoulos, "Inductive Conformal
      Prediction: Theory and Application to Neural Networks," Tools in
      Artificial Intelligence, InTech, 2008, as the "natural nonconformity
      measure" for neural-network classifiers): the score for class k is
      how much the best *other* class beats k::

          alpha(x, k) = max_{j != k} pi(x, j) - pi(x, k)

      Unlike "threshold" (which only looks at k's own probability), this
      measure the margin between k and its strongest competitor, so it is
      more nonconforming for an example whose true class is only narrowly
      ahead of a rival than for one that's ahead by a landslide, even at
      the same raw probability for k.

    - "raps" (Regularized Adaptive Prediction Sets, Angelopoulos, Bates,
      Malik, and Jordan 2021, "Uncertainty Sets for Image Classifiers
      using Conformal Prediction", Algorithm 3): the APS score plus a
      regularization term that penalizes low-ranked classes, encouraging
      smaller prediction sets::

          S(x, k) = E(x, k) + lambda * (rank(x, k) - k_reg)^+

      where rank(x, k) is the 1-indexed rank of class k in descending
      probability order, lambda >= 0 is the penalty weight, k_reg >= 0 is
      the cutoff rank: ranks above k_reg are penalized, with weight
      lambda * (rank - k_reg), and (z)^+ = max(0, z). lambda
      and k_reg are tuned on a validation split in the paper; here they
      default to 0.1 and 1 as convenience defaults and are settable via
      the ``raps_lambda`` and ``raps_kreg`` arguments of the score
      functions (and of the predictors that accept ``score_type``).
      Unlike APS, whose scores never exceed 1, the penalty term can push
      RAPS scores above 1 for low-ranked classes.

    - "saps" (Sorted Adaptive Prediction Sets, Huang, Xi, Zhang, Yao, Qiu,
      and Wei 2024, "Conformal Prediction for Deep Classifier via Label
      Ranking", Eq. 10): discards every probability value except the
      maximum softmax probability, keeping only the label ranking. With
      pi_max(x) the row's maximum probability, o(x, k) the 1-indexed rank
      of class k in descending probability order, U ~ Uniform(0,1) drawn
      once per example, and lambda >= 0 the ranking-weight hyperparameter::

          S(x, k) = U * pi_max(x)                      if o(x, k) == 1
          S(x, k) = pi_max(x) + (o(x, k) - 2 + U) * lambda   otherwise

      Like APS, the scores are monotone in rank, so prediction sets are
      nested prefixes of the probability-sorted classes. lambda is tuned
      on a validation split in the paper (grid {0.02, ..., 0.6}); here it
      defaults to 0.1 as a convenience default and is settable via the
      ``saps_lambda`` argument of the score functions (and of the
      predictors that accept ``score_type``).

    - "topk" (the top-k sets of Angelopoulos, Bates, Malik, and Jordan 2021,
      "Uncertainty Sets for Image Classifiers using Conformal Prediction",
      Section 2.4 and Appendix B, https://arxiv.org/abs/2009.14193): only the
      rank of a class counts. With rank(x, k) the 1-indexed rank of class k in
      descending probability order and U ~ Uniform(0,1) drawn once per
      example::

          S(x, k) = rank(x, k) - 1 + U

      Without randomization (U = 1) the score is the rank itself, the threshold
      is the paper's k* (the smallest k whose top-k sets cover enough
      calibration examples) and every set holds k* classes. With randomization a
      set holds k* - 1 or k* classes, mixed so that coverage is not rounded up
      to the next whole k (Appendix B).

All scores are computed here in *nonconformity* convention (higher = less
conforming) since that's the convention BaseConformal/LABEL/ClusterLabel use
internally. "threshold", "aps", "raps" and "saps" are 1 minus a
probability-like quantity; "topk" is a randomized rank, so it lies in [0, K];
"margin" is a difference of probabilities, so it lies in [-1, 1] and is
negative for a class that is the clear winner. A *conformity*
(higher = more conforming) variant is also provided for CovariateLabel/
NeighborhoodLabel, which use the opposite sign convention internally; it is
simply `1 - nonconformity`, preserving the same ranking of examples either
way.
"""

import numpy as np

__all__ = [
    "SUPPORTED_SCORE_TYPES",
    "all_class_conformity_scores",
    "all_class_nc_scores",
    "true_class_conformity_scores",
    "true_class_nc_scores",
]

SUPPORTED_SCORE_TYPES = ("threshold", "aps", "raps", "saps", "topk", "margin")


def _validate_score_type(score_type: str) -> None:
    if score_type not in SUPPORTED_SCORE_TYPES:
        raise ValueError(
            f"Unknown score_type: {score_type!r}. Supported: "
            f"{SUPPORTED_SCORE_TYPES}."
        )


def _validate_raps_lambda(raps_lambda) -> float:
    """Validate the RAPS penalty-weight hyperparameter.

    Only called when score_type="raps" is selected, so other score types
    never fail on ``raps_lambda``.
    """
    if isinstance(raps_lambda, bool) or not isinstance(
        raps_lambda, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "raps_lambda must be a non-negative float, "
            f"got {raps_lambda!r}."
        )
    raps_lambda = float(raps_lambda)
    if not np.isfinite(raps_lambda) or raps_lambda < 0:
        raise ValueError(
            "raps_lambda must be a non-negative finite float, "
            f"got {raps_lambda!r}."
        )
    return raps_lambda


def _validate_raps_kreg(raps_kreg) -> int:
    """Validate the RAPS rank-cutoff hyperparameter.

    Only called when score_type="raps" is selected, so other score types
    never fail on ``raps_kreg``. A larger kreg is mathematically valid
    and simply disables regularization for that task; no upper bound is
    enforced.
    """
    if isinstance(raps_kreg, bool) or not isinstance(
        raps_kreg, (int, np.integer)
    ):
        raise TypeError(
            "raps_kreg must be a non-negative integer, "
            f"got {raps_kreg!r}."
        )
    raps_kreg = int(raps_kreg)
    if raps_kreg < 0:
        raise ValueError(
            "raps_kreg must be a non-negative integer, "
            f"got {raps_kreg!r}."
        )
    return raps_kreg


def _validate_saps_lambda(saps_lambda) -> float:
    """Validate the SAPS ranking-weight hyperparameter.

    Only called when score_type="saps" is selected, so other score types
    never fail on ``saps_lambda``.
    """
    if isinstance(saps_lambda, bool) or not isinstance(
        saps_lambda, (int, float, np.integer, np.floating)
    ):
        raise TypeError(
            "saps_lambda must be a non-negative float, "
            f"got {saps_lambda!r}."
        )
    saps_lambda = float(saps_lambda)
    if not np.isfinite(saps_lambda) or saps_lambda < 0:
        raise ValueError(
            "saps_lambda must be a non-negative finite float, "
            f"got {saps_lambda!r}."
        )
    return saps_lambda


def _aps_all_class_nc_scores_with_ranks(
    y_prob: np.ndarray,
    rng: np.random.Generator,
    randomize: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes the APS nonconformity score for every class, every row,
    together with each class's 1-indexed rank in descending probability
    order.

    E(x, k) = [sum of predicted probabilities for classes ranked strictly
    above k] + U * p(x, k), with U ~ Uniform(0,1) drawn once per row and
    reused across all classes in that row (Angelopoulos et al. 2021,
    Algorithm 2/3, with the regularization term lambda=0, i.e. plain APS
    rather than RAPS). The scores and the ranks come from one shared sort
    and one per-row uniform draw: tied probabilities are assigned distinct
    ranks at random, and the same assigned rank is used consistently for
    both the APS ordering and the RAPS regularization.

    Args:
        y_prob: Predicted probabilities, shape (N, K).
        rng: Random generator used to draw the per-row U ~ Uniform(0,1)
            tie-breaking/adaptivity term.
        randomize: If False, uses U=1 for every row (the conservative,
            non-randomized variant: ties are broken by always including the
            full probability mass of a class's own rank). If True (the
            variant the APS/RAPS papers use for their reported results),
            draws a genuine U ~ Uniform(0,1) per row.

    Returns:
        (scores, ranks), both of shape (N, K) in original class-index
        order; higher scores mean less conforming, ranks are 1-indexed.
    """
    n, k = y_prob.shape
    # Ties in probability are broken randomly by perturbing the sort key
    # infinitesimally, per the APS paper's note that "label-ordering ties
    # should be broken randomly" when probabilities aren't all distinct.
    tie_break = rng.uniform(0.0, 1e-12, size=y_prob.shape)
    order = np.argsort(-(y_prob + tie_break), axis=1)  # descending, per row
    sorted_probs = np.take_along_axis(y_prob, order, axis=1)
    cumsum = np.cumsum(sorted_probs, axis=1)
    # Sum of all classes ranked strictly above each rank r (0-indexed):
    # cumsum up to and including r, minus r's own probability.
    cumsum_excl_own = cumsum - sorted_probs

    if randomize:
        u = rng.uniform(0.0, 1.0, size=(n, 1))
    else:
        u = np.ones((n, 1))

    sorted_scores = cumsum_excl_own + u * sorted_probs  # (N, K), sorted order

    # Undo the sort to get back to original class-index order.
    inverse_order = np.argsort(order, axis=1)
    scores = np.take_along_axis(sorted_scores, inverse_order, axis=1)
    ranks_sorted = np.broadcast_to(np.arange(1, k + 1), (n, k))
    ranks = np.take_along_axis(ranks_sorted, inverse_order, axis=1)
    return scores, ranks


def _aps_all_class_nc_scores(
    y_prob: np.ndarray,
    rng: np.random.Generator,
    randomize: bool,
) -> np.ndarray:
    """Computes the APS nonconformity score for every class, every row.

    See :func:`_aps_all_class_nc_scores_with_ranks` for the definition.
    """
    scores, _ = _aps_all_class_nc_scores_with_ranks(y_prob, rng, randomize)
    return scores


def _raps_all_class_nc_scores(
    y_prob: np.ndarray,
    rng: np.random.Generator,
    randomize: bool,
    raps_lambda: float,
    raps_kreg: int,
) -> np.ndarray:
    """Computes the RAPS nonconformity score for every class, every row.

    S(x, k) = E(x, k) + lambda * (rank(x, k) - k_reg)^+, with E the APS
    score, rank the 1-indexed rank in descending probability order, and
    lambda, k_reg validated non-negative by the caller (Angelopoulos et
    al. 2021, Algorithm 3). The APS part and the penalty share one rank
    ordering and one per-row uniform draw, so tied probabilities cannot
    receive one rank under APS and a different rank under the penalty.

    Args:
        y_prob: Predicted probabilities, shape (N, K).
        rng: Random generator used for the APS tie-breaking and per-row
            U draws (same convention as the APS implementation above).
        randomize: If True, draws a genuine U ~ Uniform(0,1) per row. If
            False, uses U=1 for every row.
        raps_lambda: Penalty weight, validated non-negative and finite by
            the caller.
        raps_kreg: Ranks above k_reg are penalized, validated a
            non-negative integer by the caller.

    Returns:
        Nonconformity scores of shape (N, K); higher means less conforming.
    """
    aps_scores, ranks = _aps_all_class_nc_scores_with_ranks(
        y_prob, rng, randomize
    )
    penalty = raps_lambda * np.maximum(ranks - raps_kreg, 0)
    return aps_scores + penalty


def _saps_all_class_nc_scores(
    y_prob: np.ndarray,
    rng: np.random.Generator,
    randomize: bool,
    saps_lambda: float,
) -> np.ndarray:
    """Computes the SAPS nonconformity score for every class, every row.

    S(x, k) = U * pi_max(x) if rank(x, k) == 1, else
              pi_max(x) + (rank(x, k) - 2 + U) * lambda,
    with pi_max(x) the row's maximum probability, rank the 1-indexed rank
    in descending probability order, and U ~ Uniform(0,1) drawn once per
    row and reused across all classes in that row (Huang et al. 2024,
    Eq. 10). Only pi_max is used; every other probability value is
    discarded, so rows with the same max and rank structure score
    identically regardless of their tail probabilities.

    Args:
        y_prob: Predicted probabilities, shape (N, K).
        rng: Random generator used for the infinitesimal tie-breaking of
            the rank sort (same convention as the APS implementation
            above) and, when randomize=True, the per-row U draws.
        randomize: If True, draws a genuine U ~ Uniform(0,1) per row. If
            False, uses U=1 for every row (the conservative,
            non-randomized variant).
        saps_lambda: Ranking-weight hyperparameter, validated
            non-negative and finite by the caller.

    Returns:
        Nonconformity scores of shape (N, K); higher means less conforming.
        Scores are non-decreasing in rank, so thresholded prediction sets
        are nested prefixes of the probability-sorted classes.
    """
    n, k = y_prob.shape
    # Same tie-breaking convention as APS: perturb the sort key
    # infinitesimally so tied probabilities get a random rank order.
    tie_break = rng.uniform(0.0, 1e-12, size=y_prob.shape)
    order = np.argsort(-(y_prob + tie_break), axis=1)  # descending, per row
    # 1-indexed ranks in sorted order, broadcast over rows.
    ranks_sorted = np.arange(1, k + 1)
    pi_max = y_prob.max(axis=1, keepdims=True)

    if randomize:
        u = rng.uniform(0.0, 1.0, size=(n, 1))
    else:
        u = np.ones((n, 1))

    sorted_scores = np.where(
        ranks_sorted == 1,
        u * pi_max,
        pi_max + (ranks_sorted - 2 + u) * saps_lambda,
    )

    # Undo the sort to get back to original class-index order.
    inverse_order = np.argsort(order, axis=1)
    scores = np.take_along_axis(sorted_scores, inverse_order, axis=1)
    return scores


def _topk_all_class_nc_scores(
    y_prob: np.ndarray,
    rng: np.random.Generator,
    randomize: bool,
) -> np.ndarray:
    """Computes the top-k nonconformity score for every class, every row.

    S(x, k) = rank(x, k) - 1 + U (Angelopoulos et al. 2021; see the module
    docstring). Tied probabilities are ranked in random order, as for APS,
    RAPS and SAPS.

    Args:
        y_prob: Predicted probabilities, shape (N, K).
        rng: Random generator for the tie-breaking and the per-row U draws.
        randomize: If False, uses U=1 for every row, so the score is the rank.

    Returns:
        Nonconformity scores of shape (N, K) in original class order.
    """
    n, k = y_prob.shape
    tie_break = rng.uniform(0.0, 1e-12, size=y_prob.shape)
    order = np.argsort(-(y_prob + tie_break), axis=1)  # descending, per row
    u = rng.uniform(0.0, 1.0, size=(n, 1)) if randomize else np.ones((n, 1))
    sorted_scores = np.arange(k) + u  # rank - 1 + U, most probable first
    inverse_order = np.argsort(order, axis=1)
    return np.take_along_axis(sorted_scores, inverse_order, axis=1)


def _margin_all_class_nc_scores(y_prob: np.ndarray) -> np.ndarray:
    """Computes the margin nonconformity score for every class, every row.

    alpha(x, k) = max_{j != k} pi(x, j) - pi(x, k)

    (Papadopoulos, Vovk, and Gammerman 2007, Eq. for the "natural
    nonconformity measure"; see module docstring.) Vectorized via each
    row's top-2 probabilities, with ties at the row max handled so that a
    class tied for the top spot still has another class achieving that same
    max value as its "best other class."

    Args:
        y_prob: Predicted probabilities, shape (N, K).

    Returns:
        Nonconformity scores of shape (N, K); higher means less conforming.
    """
    n, k = y_prob.shape
    order = np.argsort(-y_prob, axis=1)
    sorted_probs = np.take_along_axis(y_prob, order, axis=1)
    top1 = sorted_probs[:, 0]
    top2 = sorted_probs[:, 1] if k >= 2 else np.full(n, -np.inf)
    is_top = y_prob == top1[:, None]
    num_top = is_top.sum(axis=1, keepdims=True)
    max_others = np.where(
        is_top,
        np.where(num_top > 1, top1[:, None], top2[:, None]),
        top1[:, None],
    )
    return max_others - y_prob


def all_class_nc_scores(
    y_prob: np.ndarray,
    score_type: str = "threshold",
    rng: np.random.Generator | None = None,
    randomize: bool = True,
    raps_lambda: float = 0.1,
    raps_kreg: int = 1,
    saps_lambda: float = 0.1,
) -> np.ndarray:
    """Nonconformity score (higher = less conforming) for every class.

    Args:
        y_prob: Predicted probabilities, shape (N, K).
        score_type: "threshold" (Sadinle, Lei, and Wasserman 2019), "aps"
            (Romano, Sesia, and Candes 2020), "raps" (Angelopoulos et
            al. 2021), "saps" (Huang et al. 2024), "topk" (Angelopoulos et
            al. 2021), or "margin" (Papadopoulos, Vovk, and Gammerman 2007).
            Default "threshold".
        rng: Random generator for the "aps", "raps", "saps" and "topk"
            draws and tie-breaking. A fresh one is made if not given.
        randomize: Whether to use the randomized ("exact coverage") variant
            of APS/RAPS/SAPS/top-k. Ignored for score_type="threshold" and
            "margin".
        raps_lambda: Penalty weight for score_type="raps" (default 0.1, a
            convenience default; the paper tunes it on a validation
            split). Ignored for other score types.
        raps_kreg: Ranks above k_reg are penalized for score_type="raps"
            (default 1, a convenience default). Ignored for other score
            types.
        saps_lambda: Ranking-weight hyperparameter for score_type="saps"
            (default 0.1, a convenience default; the paper tunes it on a
            validation split). Ignored for other score types.

    Returns:
        Nonconformity scores of shape (N, K).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.scores import all_class_nc_scores
        >>> y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        >>> all_class_nc_scores(y_prob, score_type="threshold")
        array([[0.3, 0.8, 0.9],
               [0.7, 0.5, 0.8]])
        >>> rng = np.random.default_rng(0)
        >>> scores = all_class_nc_scores(y_prob, score_type="aps", rng=rng)
        >>> np.round(scores, 2)
        array([[0.42, 0.82, 0.96],
               [0.72, 0.36, 0.95]])
        >>> all_class_nc_scores(y_prob, score_type="margin")
        array([[-0.5,  0.5,  0.6],
               [ 0.2, -0.2,  0.3]])
        >>> all_class_nc_scores(
        ...     np.array([[0.7, 0.2, 0.1]]), score_type="raps",
        ...     randomize=False, raps_lambda=0.1, raps_kreg=1)
        array([[0.7, 1. , 1.2]])
        >>> all_class_nc_scores(
        ...     np.array([[0.7, 0.2, 0.1]]), score_type="saps",
        ...     randomize=False, saps_lambda=0.1)
        array([[0.7, 0.8, 0.9]])
        >>> all_class_nc_scores(
        ...     np.array([[0.2, 0.7, 0.1]]), score_type="topk", randomize=False)
        array([[2., 1., 3.]])
    """
    _validate_score_type(score_type)
    if score_type == "threshold":
        return 1.0 - y_prob
    if score_type == "margin":
        return _margin_all_class_nc_scores(y_prob)
    if rng is None:
        rng = np.random.default_rng()
    if score_type == "aps":
        return _aps_all_class_nc_scores(y_prob, rng, randomize)
    if score_type == "saps":
        return _saps_all_class_nc_scores(
            y_prob, rng, randomize, _validate_saps_lambda(saps_lambda)
        )
    if score_type == "topk":
        return _topk_all_class_nc_scores(y_prob, rng, randomize)
    # score_type == "raps"
    return _raps_all_class_nc_scores(
        y_prob,
        rng,
        randomize,
        _validate_raps_lambda(raps_lambda),
        _validate_raps_kreg(raps_kreg),
    )


def all_class_conformity_scores(
    y_prob: np.ndarray,
    score_type: str = "threshold",
    rng: np.random.Generator | None = None,
    randomize: bool = True,
    raps_lambda: float = 0.1,
    raps_kreg: int = 1,
    saps_lambda: float = 0.1,
) -> np.ndarray:
    """Conformity score (higher = more conforming) for every class.

    Equivalent to ``1 - all_class_nc_scores(...)``: same ranking of
    examples, just the sign convention used by CovariateLabel and
    NeighborhoodLabel (which threshold with ``score >= t`` rather than
    ``nc_score <= t``).

    Args:
        raps_lambda: Penalty weight for score_type="raps" (default 0.1,
            validated non-negative and finite; ignored for other score
            types).
        raps_kreg: Ranks above k_reg are penalized for score_type="raps"
            (default 1, validated a non-negative integer; ignored for
            other score types).
        saps_lambda: Ranking-weight hyperparameter for score_type="saps"
            (default 0.1, validated non-negative and finite; ignored for
            other score types).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.scores import all_class_conformity_scores
        >>> y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        >>> all_class_conformity_scores(y_prob, score_type="threshold")
        array([[0.7, 0.2, 0.1],
               [0.3, 0.5, 0.2]])
    """
    return 1.0 - all_class_nc_scores(
        y_prob, score_type, rng, randomize, raps_lambda, raps_kreg,
        saps_lambda
    )


def true_class_nc_scores(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    score_type: str = "threshold",
    rng: np.random.Generator | None = None,
    randomize: bool = True,
    raps_lambda: float = 0.1,
    raps_kreg: int = 1,
    saps_lambda: float = 0.1,
) -> np.ndarray:
    """Nonconformity score of the true class only, shape (N,). Used during
    calibration, where only the true label's score is needed.

    Args:
        raps_lambda: Penalty weight for score_type="raps" (default 0.1,
            validated non-negative and finite; ignored for other score
            types).
        raps_kreg: Ranks above k_reg are penalized for score_type="raps"
            (default 1, validated a non-negative integer; ignored for
            other score types).
        saps_lambda: Ranking-weight hyperparameter for score_type="saps"
            (default 0.1, validated non-negative and finite; ignored for
            other score types).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.scores import true_class_nc_scores
        >>> y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        >>> y_true = np.array([0, 1])
        >>> true_class_nc_scores(y_prob, y_true, score_type="threshold")
        array([0.3, 0.5])
    """
    scores = all_class_nc_scores(
        y_prob, score_type, rng, randomize, raps_lambda, raps_kreg,
        saps_lambda
    )
    n = len(y_true)
    return scores[np.arange(n), y_true]


def true_class_conformity_scores(
    y_prob: np.ndarray,
    y_true: np.ndarray,
    score_type: str = "threshold",
    rng: np.random.Generator | None = None,
    randomize: bool = True,
    raps_lambda: float = 0.1,
    raps_kreg: int = 1,
    saps_lambda: float = 0.1,
) -> np.ndarray:
    """Conformity score of the true class only, shape (N,).

    Args:
        raps_lambda: Penalty weight for score_type="raps" (default 0.1,
            validated non-negative and finite; ignored for other score
            types).
        raps_kreg: Ranks above k_reg are penalized for score_type="raps"
            (default 1, validated a non-negative integer; ignored for
            other score types).
        saps_lambda: Ranking-weight hyperparameter for score_type="saps"
            (default 0.1, validated non-negative and finite; ignored for
            other score types).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.calib.predictionset.scores import true_class_conformity_scores
        >>> y_prob = np.array([[0.7, 0.2, 0.1], [0.3, 0.5, 0.2]])
        >>> y_true = np.array([0, 1])
        >>> true_class_conformity_scores(y_prob, y_true, score_type="threshold")
        array([0.7, 0.5])
    """
    return 1.0 - true_class_nc_scores(
        y_prob, y_true, score_type, rng, randomize, raps_lambda, raps_kreg,
        saps_lambda
    )
