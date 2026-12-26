"""Conditional-coverage and efficiency metrics of classification prediction sets.

These complement PyHealth's marginal metrics. A suite requests them by name next to
the native ones.

- ``empty_rate`` and ``singleton_rate``: share of sets with no class and with one class.
- ``singleton_accuracy``: among one-class sets, how often the class is the true one.
- ``worst_class_coverage``: the smallest per-class coverage over the classes in the
  test set.
- ``class_coverage_gap``: the mean over those classes of |coverage - (1 - alpha_k)|
  (Ding, Angelopoulos, Bates, Jordan, and Tibshirani, "Class-Conditional Conformal
  Prediction with Many Classes", NeurIPS 2023, CovGap, here as a fraction).
- ``size_stratified_coverage_violation``: the largest |coverage - (1 - alpha)| over
  groups of test points with similar set size (Angelopoulos, Bates, Malik, and
  Jordan 2021, "Uncertainty Sets for Image Classifiers using Conformal Prediction",
  SSCV). The paper leaves the size groups open; here each size is its own group up to
  10 classes, and larger problems use 0-1, 2-3, 4-10, 11-100 and above 100.

- ``contiguous_rate`` and ``mean_set_span``: for ordered classes (severity grades), the share of
  non-empty sets that are one unbroken run of classes, and the mean length from the lowest to
  the highest class in a set, empty sets left out.

A metric that is undefined (no singletons, or no target ``alpha``) is NaN.
"""

import numpy as np
from sklearn.metrics import roc_auc_score

SET_METRICS = (
    "empty_rate",
    "singleton_rate",
    "singleton_accuracy",
    "worst_class_coverage",
    "class_coverage_gap",
    "size_stratified_coverage_violation",
    "contiguous_rate",
    "mean_set_span",
)

_LARGE_STRATA = ((0, 1), (2, 3), (4, 10), (11, 100), (101, None))


def _size_strata(n_classes):
    if n_classes <= 10:
        return [(size, size) for size in range(n_classes + 1)]
    return list(_LARGE_STRATA)


def set_metrics(y_true, y_predset, names, alpha=None):
    """Compute the requested metrics of ``SET_METRICS``.

    Args:
        y_true: Encoded true classes, shape ``(n,)``.
        y_predset: Class membership of each set, shape ``(n, k)``.
        names: Metrics to compute.
        alpha: Target miscoverage: a number, one per class, or None.

    Returns:
        ``{name: float}``.

    Raises:
        ValueError: On an unknown name or per-class levels of the wrong length.

    Examples:
        >>> sets = [[1, 0], [1, 1], [0, 0], [0, 1]]
        >>> out = set_metrics([0, 1, 0, 0], sets, ["empty_rate", "singleton_accuracy"])
        >>> out["empty_rate"], out["singleton_accuracy"]
        (0.25, 0.5)
    """
    unknown = set(names) - set(SET_METRICS)
    if unknown:
        raise ValueError(f"unknown set metrics: {sorted(unknown)}")
    truth = np.asarray(y_true).astype(int).reshape(-1)
    sets = np.asarray(y_predset).astype(bool)
    n_classes = sets.shape[1]
    sizes = sets.sum(axis=1)
    covered = sets[np.arange(len(truth)), truth]
    single = sizes == 1
    nonempty = sizes > 0
    positions = np.arange(n_classes)[None, :]
    first = np.where(sets, positions, n_classes).min(axis=1)
    last = np.where(sets, positions, -1).max(axis=1)
    span = np.where(nonempty, last - first + 1, 0)
    contiguous = (span == sizes)[nonempty]

    targets = None
    if alpha is not None:
        levels = np.asarray(alpha, dtype=float)
        if levels.ndim == 0:
            levels = np.full(n_classes, float(levels))
        if levels.shape != (n_classes,):
            raise ValueError(f"alpha needs one level per class ({n_classes})")
        targets = 1.0 - levels

    classes = np.unique(truth)
    per_class = np.array([covered[truth == c].mean() for c in classes])

    def violation():
        if targets is None:
            return np.nan
        overall = float(targets.mean())
        gaps = []
        for low, high in _size_strata(n_classes):
            inside = (sizes >= low) & (sizes <= (n_classes if high is None else high))
            if inside.any():
                gaps.append(abs(covered[inside].mean() - overall))
        return max(gaps)

    values = {
        "empty_rate": lambda: np.mean(sizes == 0),
        "singleton_rate": lambda: np.mean(single),
        "singleton_accuracy": lambda: covered[single].mean() if single.any() else np.nan,
        "worst_class_coverage": lambda: per_class.min(),
        "class_coverage_gap": lambda: np.nan
        if targets is None
        else np.mean(np.abs(per_class - targets[classes])),
        "size_stratified_coverage_violation": violation,
        "contiguous_rate": lambda: contiguous.mean() if nonempty.any() else np.nan,
        "mean_set_span": lambda: span[nonempty].mean() if nonempty.any() else np.nan,
    }

    return {name: float(values[name]()) for name in names}


MULTILABEL_METRICS = (
    "false_negative_rate",
    "false_discovery_rate",
    "empty_rate",
    "label_auroc",
    "ddi_rate",
    "ground_truth_ddi_rate",
)

DDI_METRICS = ("ddi_rate", "ground_truth_ddi_rate")


def ddi_matrix(vocabulary):
    """Drug-interaction matrix (GAMENet pairs, ATC level 3) over a label vocabulary, as 0/1 floats.

    Examples:
        >>> ddi_matrix({"N02B": 0, "B01A": 1}).shape  # doctest: +SKIP
        (2, 2)
    """
    from pyhealth.models.utils import ddi_adjacency

    return ddi_adjacency(vocabulary).numpy().astype(float)


def _interaction_rate(sets, adjacency):
    from pyhealth.calib.predictionset.ddi_risk import interaction_rate

    return interaction_rate(sets, adjacency)


def _label_auroc(truth, y_prob):
    if y_prob is None:
        raise ValueError("label_auroc needs the model's probabilities")
    scores = np.asarray(y_prob, dtype=float)
    columns = np.flatnonzero(truth.any(axis=0) & ~truth.all(axis=0))
    if len(columns) == 0:
        return float("nan")
    return np.mean([roc_auc_score(truth[:, c], scores[:, c]) for c in columns])


def multilabel_set_metrics(y_true, y_predset, names, y_prob=None, ddi_adjacency=None):
    """Set metrics for multilabel predictions, each averaged over samples.

    ``false_negative_rate`` is the share of a sample's true labels missing from its
    set (0 for a sample without true labels), the loss conformal risk control bounds.
    ``false_discovery_rate`` is the share of a set's labels that are not true (0 for
    an empty set). ``empty_rate`` is the share of empty sets. ``label_auroc`` is the
    model's quality, not the sets': the AUROC of ``y_prob`` averaged over the labels
    that are both present and absent among the samples (NaN if there is none).

    Examples:
        >>> out = multilabel_set_metrics(
        ...     [[1, 1], [0, 0]], [[1, 0], [0, 1]],
        ...     ["false_negative_rate", "false_discovery_rate"],
        ... )
        >>> out["false_negative_rate"], out["false_discovery_rate"]
        (0.25, 0.5)
    """
    unknown = set(names) - set(MULTILABEL_METRICS)
    if unknown:
        raise ValueError(f"unknown multilabel set metrics: {sorted(unknown)}")
    if set(names) & set(DDI_METRICS) and ddi_adjacency is None:
        raise ValueError("the interaction metrics need ddi_adjacency")
    truth = np.asarray(y_true) > 0.5
    sets = np.asarray(y_predset) > 0.5
    positives = truth.sum(axis=1)
    sizes = sets.sum(axis=1)
    values = {
        "false_negative_rate": lambda: np.mean(
            (truth & ~sets).sum(axis=1) / np.maximum(positives, 1)
        ),
        "false_discovery_rate": lambda: np.mean(
            (sets & ~truth).sum(axis=1) / np.maximum(sizes, 1)
        ),
        "empty_rate": lambda: np.mean(sizes == 0),
        "label_auroc": lambda: _label_auroc(truth, y_prob),
        "ddi_rate": lambda: _interaction_rate(sets, ddi_adjacency).mean(),
        "ground_truth_ddi_rate": lambda: _interaction_rate(truth, ddi_adjacency).mean(),
    }

    return {name: float(values[name]()) for name in names}
