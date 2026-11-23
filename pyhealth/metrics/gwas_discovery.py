"""Discovery-validity metrics for model-imputed phenotypes.

Authors:
    Habib Ezimokhai (GT username: <fill in>)
    Tawheed Makhdoomi (GT username: <fill in>)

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

from typing import Dict, Optional, Tuple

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

    Examples:
        >>> x = np.array([[0, 1], [1, 1], [2, 1], [0, 1], [2, 1]])
        >>> y = np.array([0.0, 1.0, 2.1, 0.1, 1.9])
        >>> p = marginal_association_pvalues(x, y)
        >>> bool(p[0] < 0.05), float(p[1])
        (True, 1.0)
    """
    features = np.asarray(features, dtype=float)
    y = np.asarray(y, dtype=float)
    if features.ndim != 2 or y.ndim != 1 or len(y) != features.shape[0]:
        raise ValueError("features must be (n, p) and y must be (n,)")
    n = len(y)
    if n < 3:
        raise ValueError("need at least 3 samples")

    centered = features - features.mean(axis=0)
    y_centered = y - y.mean()
    scale = np.sqrt((centered**2).sum(axis=0) * (y_centered**2).sum())
    # Correlation of every feature with y (0 where the feature is constant).
    corr = np.divide(
        centered.T @ y_centered,
        scale,
        out=np.zeros(features.shape[1]),
        where=scale > 0,
    )
    corr = np.clip(corr, -0.999999, 0.999999)
    t_stat = corr * np.sqrt((n - 2) / (1 - corr**2))
    return 2 * stats.t.sf(np.abs(t_stat), df=n - 2)


def discovery_metrics(
    pvalues: np.ndarray,
    is_causal: np.ndarray,
    alpha: Optional[float] = None,
) -> Dict[str, float]:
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

    Examples:
        >>> p = np.array([1e-9, 0.2, 1e-9, 0.9])
        >>> truth = np.array([True, True, False, False])
        >>> m = discovery_metrics(p, truth)
        >>> m["tpr"], m["fdr"]
        (0.5, 0.5)
    """
    pvalues = np.asarray(pvalues, dtype=float)
    is_causal = np.asarray(is_causal, dtype=bool)
    if pvalues.shape != is_causal.shape:
        raise ValueError("pvalues and is_causal must have the same shape")
    if alpha is None:
        alpha = 0.05 / len(pvalues)

    found = pvalues < alpha
    true_pos = int((found & is_causal).sum())
    false_pos = int((found & ~is_causal).sum())
    n_found = true_pos + false_pos
    n_causal = int(is_causal.sum())
    return {
        "tpr": true_pos / n_causal if n_causal else 0.0,
        "fdr": false_pos / n_found if n_found else 0.0,
        "tp": true_pos,
        "fp": false_pos,
        "n_discoveries": n_found,
    }


def correlation_decomposition(
    features: np.ndarray, true_y: np.ndarray, proxy_y: np.ndarray
) -> Dict[str, float]:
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
        >>> rng = np.random.default_rng(0)
        >>> x = rng.normal(size=(300, 3))
        >>> y = x[:, 0] + rng.normal(size=300)
        >>> out = correlation_decomposition(x, y, y + rng.normal(size=300))
        >>> sorted(out)
        ['corr_genetic', 'corr_residual', 'corr_total']
    """
    design = np.column_stack([np.ones(len(true_y)), np.asarray(features, float)])

    def split(y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        coef = np.linalg.lstsq(design, y, rcond=None)[0]
        explained = design @ coef
        return explained, y - explained

    true_gen, true_rest = split(np.asarray(true_y, dtype=float))
    proxy_gen, proxy_rest = split(np.asarray(proxy_y, dtype=float))
    return {
        "corr_total": float(np.corrcoef(true_y, proxy_y)[0, 1]),
        "corr_genetic": float(np.corrcoef(true_gen, proxy_gen)[0, 1]),
        "corr_residual": float(np.corrcoef(true_rest, proxy_rest)[0, 1]),
    }


def expected_discovery_bounds(
    causal_target: np.ndarray,
    causal_biomarker: np.ndarray,
    mediated: np.ndarray,
    bypass: np.ndarray,
    biomarkers_upstream: bool,
) -> Dict[str, float]:
    """The paper's two quantitative predictions about a proxy GWAS.

    * ``tpr_upper``: if only some target-causal variants act through the
      biomarkers (partial mediation), TPR cannot exceed that fraction.
    * ``fdr_lower``: if biomarkers are downstream and some genetic effects
      bypass the target, FDR cannot fall below the fraction of
      biomarker-causal variants that bypass the target. This holds when all
      of those variants are detected (enough power); a weak variant that is
      missed can pull a single run slightly below it.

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
    """
    n_target = int(np.sum(causal_target))
    n_biomarker = int(np.sum(causal_biomarker))
    tpr_upper = 1.0
    if biomarkers_upstream and n_target:
        tpr_upper = float(np.sum(mediated)) / n_target
    fdr_lower = float(np.sum(bypass)) / n_biomarker if n_biomarker else 0.0
    return {"tpr_upper": tpr_upper, "fdr_lower": fdr_lower}
