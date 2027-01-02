"""Target class frequencies for label-shift methods."""

import numpy as np

SOURCES = ("oracle", "bbse")


def target_label_distribution(source, calibration, test, n_classes):
    """Class frequencies of the test distribution, for ``LabelShift``.

    ``calibration`` and ``test`` map ``y_prob`` (n, classes) and ``y_true`` to arrays.

    ``"oracle"`` returns the frequencies of the test labels, a reference no deployed
    method has. ``"bbse"`` is black box shift estimation (Lipton, Wang and Smola,
    "Detecting and Correcting for Label Shift with Black Box Predictors", ICML 2018)
    with soft predictions: with ``C_ij = E[p_i(x) 1{y = j}]`` on the calibration data
    and ``mu_i = E[p_i(x)]`` on the unlabeled test data, the class ratios solve
    ``C w = mu`` and the target frequencies are ``w`` times the calibration ones.
    Negative ratios are set to 0. Test labels are not used. The paper calls this
    BBSE-soft; :func:`pyhealth.calib.predictionset.label_shift.bbse` is its BBSE-hard,
    which takes predicted labels instead of probabilities.

    Examples:
        >>> eye = np.eye(2)
        >>> calibration = {"y_prob": eye[[0, 0, 0, 1]], "y_true": np.array([0, 0, 0, 1])}
        >>> test = {"y_prob": eye[[0, 1, 1, 1]], "y_true": np.array([0, 1, 1, 1])}
        >>> target_label_distribution("bbse", calibration, test, 2).tolist()
        [0.25, 0.75]
    """
    if source not in SOURCES:
        raise ValueError(f"target_label_dist must be one of {SOURCES}, got {source!r}")
    if source == "oracle":
        counts = np.bincount(np.asarray(test["y_true"], int), minlength=n_classes)
        return counts / counts.sum()

    labels = np.asarray(calibration["y_true"], int)
    probabilities = np.asarray(calibration["y_prob"], float)
    prior = np.bincount(labels, minlength=n_classes) / len(labels)
    if (prior == 0).any():
        raise ValueError("bbse needs every class in the calibration split")
    joint = np.stack(
        [probabilities[labels == j].sum(axis=0) for j in range(n_classes)], axis=1
    ) / len(labels)
    if not np.linalg.cond(joint) < 1e10:
        raise ValueError(
            "bbse cannot invert the model's confusion matrix: its predictions do not "
            "separate the classes"
        )
    ratios = np.linalg.solve(joint, np.asarray(test["y_prob"], float).mean(axis=0))
    target = np.clip(ratios, 0, None) * prior

    return target / target.sum()
