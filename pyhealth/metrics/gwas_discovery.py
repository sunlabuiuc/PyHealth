"""Discovery-validity metrics for model-imputed phenotypes.

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Description:
    When a model fills in a missing label (the "proxy" label) and we then run
    an association study on it, prediction accuracy alone does not tell us
    whether the discoveries are valid. These functions score the study
    against known causal variables:

    * true positive rate (TPR): share of truly causal variants found
    * false discovery rate (FDR): share of discoveries that are not causal

    They work on plain numpy arrays, so they can be used for any
    imputed-label pipeline, not only GWAS.
"""


import numpy as np
from scipy import stats


def marginal_association_pvalues(features: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Tests each feature separately against ``y`` with simple linear regression.

    This is the per-variant test a basic GWAS runs.

    Args:
        features: Shape ``(n_samples, n_features)``, e.g. allele counts.
        y: Shape ``(n_samples,)``, the outcome (true or imputed phenotype).

    Returns:
        Two-sided p-values, shape ``(n_features,)``. A feature that never
        changes gets p-value 1.0.

    Raises:
        ValueError: If the shapes do not match, there are fewer than 3
            samples, or any value is NaN or infinite (for example the
            missing phenotypes of an unlabeled cohort).

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> genotypes = rng.binomial(2, 0.3, size=(200, 3))
        >>> y = genotypes[:, 0] + rng.normal(size=200)
        >>> pvalues = marginal_association_pvalues(genotypes, y)
        >>> bool(pvalues[0] < 0.001)
        True
    """
    features = np.asarray(features, dtype=float)
    y = np.asarray(y, dtype=float)
    if features.ndim != 2 or y.ndim != 1 or len(y) != features.shape[0]:
        raise ValueError("features must be (n, p) and y must be (n,)")
    if len(y) < 3:
        raise ValueError("need at least 3 samples")
    if not np.isfinite(y).all() or not np.isfinite(features).all():
        raise ValueError("features and y must not contain NaN or infinity")

    # Start with p = 1.0 ("no evidence") for every feature.
    pvalues = np.ones(features.shape[1])
    if y.std() == 0:
        return pvalues  # a constant outcome cannot be associated with anything

    # Fit one simple regression per feature and keep its p-value.
    for j in range(features.shape[1]):
        column = features[:, j]
        if column.std() == 0:
            continue  # a feature that never changes cannot be tested
        pvalues[j] = stats.linregress(column, y).pvalue
    return pvalues


def discovery_metrics(
    pvalues: np.ndarray,
    is_causal: np.ndarray,
    alpha: float | None = None,
) -> dict[str, float]:
    """Scores a set of tests against the known truth.

    Args:
        pvalues: P-value of each feature, shape ``(n_features,)``.
        is_causal: Bool array, True where the feature is truly causal for
            the outcome of interest.
        alpha: Significance cut-off. Default is Bonferroni, 0.05 divided by
            the number of features.

    Returns:
        Dict with ``tpr``, ``fdr``, ``tp`` (true positives), ``fp`` (false
        positives) and ``n_discoveries``. ``fdr`` is 0.0 when nothing is
        discovered, and ``tpr`` is 0.0 when nothing is causal.

    Raises:
        ValueError: If the shapes differ, ``pvalues`` is empty, or any
            p-value is NaN.

    Examples:
        >>> import numpy as np
        >>> pvalues = np.array([0.001, 0.2, 0.0001, 0.5])
        >>> is_causal = np.array([True, True, False, False])
        >>> result = discovery_metrics(pvalues, is_causal)
        >>> result["tpr"], result["fdr"]
        (0.5, 0.5)
    """
    pvalues = np.asarray(pvalues, dtype=float)
    is_causal = np.asarray(is_causal, dtype=bool)
    if pvalues.shape != is_causal.shape:
        raise ValueError("pvalues and is_causal must have the same shape")
    if len(pvalues) == 0:
        raise ValueError("pvalues is empty")
    if np.isnan(pvalues).any():
        raise ValueError("pvalues contains NaN")
    if alpha is None:
        alpha = 0.05 / len(pvalues)

    # Go through the features one at a time and count the outcomes.
    true_pos = 0  # found, and really causal
    false_pos = 0  # found, but not causal
    n_causal = 0  # all really causal features
    for i in range(len(pvalues)):
        if is_causal[i]:
            n_causal += 1
        if pvalues[i] < alpha:  # this feature is a "discovery"
            if is_causal[i]:
                true_pos += 1
            else:
                false_pos += 1
    n_found = true_pos + false_pos
    return {
        "tpr": true_pos / n_causal if n_causal else 0.0,
        "fdr": false_pos / n_found if n_found else 0.0,
        "tp": true_pos,
        "fp": false_pos,
        "n_discoveries": n_found,
    }


def correlation_decomposition(
    features: np.ndarray, true_y: np.ndarray, proxy_y: np.ndarray
) -> dict[str, float]:
    """Splits the true-vs-proxy correlation into what transfers and what not.

    Each of the two phenotypes is split into a part explained by the features
    (the genetic part) and the leftover. Only the genetic part can produce
    association signal that carries over to the true phenotype, so a high
    total correlation can hide a low genetic correlation.

    Args:
        features: Shape ``(n, p)``, e.g. genotypes.
        true_y: True phenotype, shape ``(n,)``.
        proxy_y: Imputed phenotype, shape ``(n,)``.

    Returns:
        Dict with ``corr_total``, ``corr_genetic`` and ``corr_residual``.

    Examples:
        >>> import numpy as np
        >>> rng = np.random.default_rng(0)
        >>> genotypes = rng.binomial(2, 0.3, size=(300, 5))
        >>> true_y = genotypes.sum(axis=1) + rng.normal(size=300)
        >>> proxy_y = true_y + rng.normal(size=300)
        >>> result = correlation_decomposition(genotypes, true_y, proxy_y)
        >>> sorted(result)
        ['corr_genetic', 'corr_residual', 'corr_total']
    """
    true_y = np.asarray(true_y, dtype=float)
    proxy_y = np.asarray(proxy_y, dtype=float)
    # Design matrix: a column of ones (the intercept) next to the features.
    design = np.column_stack([np.ones(len(true_y)), np.asarray(features, float)])

    true_gen, true_rest = _explained_and_leftover(design, true_y)
    proxy_gen, proxy_rest = _explained_and_leftover(design, proxy_y)
    return {
        "corr_total": float(np.corrcoef(true_y, proxy_y)[0, 1]),
        "corr_genetic": float(np.corrcoef(true_gen, proxy_gen)[0, 1]),
        "corr_residual": float(np.corrcoef(true_rest, proxy_rest)[0, 1]),
    }


def _explained_and_leftover(
    design: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Splits ``y`` into the part the design matrix explains and the rest.

    Fits a least-squares line (``y`` is approximately ``design @ coef``).
    The fitted values are the explained part; what is left over is the rest.
    """
    coef = np.linalg.lstsq(design, y, rcond=None)[0]
    explained = design @ coef
    return explained, y - explained


def expected_discovery_bounds(
    causal_target: np.ndarray,
    causal_biomarker: np.ndarray,
    mediated: np.ndarray,
    bypass: np.ndarray,
    biomarkers_upstream: bool,
) -> dict[str, float]:
    """The paper's two quantitative predictions about a proxy GWAS.

    * ``tpr_upper``: if only some target-causal variants act through the
      biomarkers (partial mediation), TPR cannot exceed that fraction.
    * ``fdr_lower``: if biomarkers are downstream and some genetic effects
      bypass the target, this is the fraction of biomarker-causal variants
      that bypass the target. It is the FDR reached once every
      biomarker-causal variant is detected, so the observed FDR approaches
      it as power grows. With less power, weak bypass variants are missed
      first, and the observed FDR can sit below it.

    Args:
        causal_target: Bool array, causal for the target.
        causal_biomarker: Bool array, causal for a biomarker.
        mediated: Bool array, causal for the target through the biomarkers.
        bypass: Bool array, affects a biomarker but not the target.
        biomarkers_upstream: True for upstream scenarios (the mediation cap
            applies), False for downstream ones.

    Returns:
        Dict with ``tpr_upper`` (1.0 when no cap applies) and ``fdr_lower``
        (0.0 when no floor applies).

    Examples:
        >>> import numpy as np
        >>> causal_target = np.array([True, True, False, False])
        >>> causal_biomarker = np.array([True, True, True, False])
        >>> mediated = np.zeros(4, dtype=bool)
        >>> bypass = np.array([False, False, True, False])
        >>> expected_discovery_bounds(
        ...     causal_target, causal_biomarker, mediated, bypass,
        ...     biomarkers_upstream=False,
        ... )
        {'tpr_upper': 1.0, 'fdr_lower': 0.3333333333333333}
    """
    n_target = int(np.sum(causal_target))
    n_biomarker = int(np.sum(causal_biomarker))
    tpr_upper = 1.0
    if biomarkers_upstream and n_target:
        tpr_upper = float(np.sum(mediated)) / n_target
    fdr_lower = float(np.sum(bypass)) / n_biomarker if n_biomarker else 0.0
    return {"tpr_upper": tpr_upper, "fdr_lower": fdr_lower}
