"""Synthetic scoring probes and comparison rules for published metrics."""

import numpy as np

from pyhealth.trainer import get_metrics_fn

_HIGHER = {
    "accuracy",
    "balanced_accuracy",
    "cohen_kappa",
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "jaccard",
    "f1",
}
_HIGHER.update(
    f"{metric}_{average}"
    for metric in ("roc_auc", "pr_auc", "precision", "recall", "jaccard", "f1")
    for average in ("micro", "macro", "weighted", "samples")
)
_HIGHER.update(
    f"roc_auc_{average}_{strategy}"
    for average in ("macro", "weighted")
    for strategy in ("ovo", "ovr")
)
_LOWER = {
    "brier",
    "brier_top1",
    "mae",
    "mse",
    "kl_divergence",
    "mean_rank",
    "hamming_loss",
    "ECE",
    "ECE_adapt",
    "cwECE",
    "cwECE_adapt",
    "cwECEt",
    "cwECEt_adapt",
}
DIRECTIONS = {
    **dict.fromkeys(_HIGHER, "higher"),
    **dict.fromkeys(_LOWER, "lower"),
    "calibration_slope": "closest to 1",
    "oe_ratio": "closest to 1",
    "calibration_intercept": "closest to 0",
}


def _probe(mode: str, names: list[str]) -> None:
    """Exercise the real scoring API on synthetic labels and predictions.

    Fixtures check that the scorer accepts the requested keys and returns
    them together. Their scores say nothing about model quality or the class
    distribution in a particular split.
    """
    if mode == "timeseries_binary":
        labels = [np.array([0, 1]), np.array([1, 0, 1])]
        probabilities = [np.array([0.2, 0.4]), np.array([0.8, 0.6, 0.7])]
    elif mode == "timeseries_regression":
        labels = [np.array([1.0, 2.0]), np.array([3.0])]
        probabilities = [np.array([0.9, 2.1]), np.array([3.2])]
    elif mode == "binary":
        labels = np.array([0, 0, 1, 1])
        probabilities = np.array([0.1, 0.6, 0.4, 0.8])
    elif mode == "multiclass":
        labels = np.array([0, 1, 2, 0, 1, 2])
        probabilities = np.array(
            [
                [0.7, 0.2, 0.1],
                [0.2, 0.6, 0.2],
                [0.1, 0.2, 0.7],
                [0.3, 0.5, 0.2],
                [0.2, 0.7, 0.1],
                [0.4, 0.3, 0.3],
            ]
        )
    elif mode == "multilabel":
        if "ddi" in names:
            raise ValueError(
                f"paper.metrics[{names.index('ddi')}].name: ddi requires model-specific adjacency"
            )
        labels = np.array([[1, 0, 1], [0, 1, 0], [1, 1, 0], [0, 0, 1]])
        probabilities = np.array(
            [[0.7, 0.3, 0.6], [0.2, 0.6, 0.4], [0.8, 0.4, 0.1], [0.6, 0.1, 0.9]]
        )
    else:
        labels = np.array([1.0, 2.0, 3.0, 4.0])
        probabilities = np.array([0.9, 2.2, 2.7, 4.1])
    scorer = get_metrics_fn(mode)
    try:
        scores = scorer(labels, probabilities, metrics=names)
    except Exception as exc:
        # Only retry on failure. A scorer may need additional model context.
        for index, name in enumerate(names):
            try:
                scorer(labels, probabilities, metrics=[name])
            except Exception as cause:
                raise ValueError(
                    f"paper.metrics[{index}].name ({name}): {mode} preflight unsupported: {cause}"
                ) from cause
        raise ValueError(f"paper.metrics: {mode} preflight unsupported: {exc}") from exc
    for index, name in enumerate(names):
        if name not in scores:
            raise ValueError(f"paper.metrics[{index}].name: scorer omitted {name!r}")
