"""Calibration/test re-draws of a held-out pool of patients.

Split conformal coverage is a guarantee over the draw of the calibration set, so one
calibration set per trained model measures it with a lot of noise. With re-draws, a
suite's split yields a training part, an optional validation part and a held-out *pool*;
each re-draw divides the pool's patients into calibration and test, while the trained
model and the pool's model outputs are reused.
"""

import numpy as np


def calibration_rows(
    patient_ids, *, seed, index, calibration_fraction, calibration_patients=None
):
    """Which rows of the pool belong to the calibration part of one re-draw.

    Patients, not rows, are assigned, so a patient's samples stay together. The
    assignment depends only on the set of patient ids, ``seed`` and ``index``, so it
    is the same whether the rows come from the dataset or from cached outputs.

    Args:
        patient_ids: One patient id per pool row.
        seed: The repetition's seed.
        index: The re-draw number.
        calibration_fraction: Share of the pool's patients used for calibration.
        calibration_patients: Optional calibration budget: only this many of that
            share's patients, chosen so that a smaller budget is a subset of a larger
            one. The test part of a re-draw does not depend on the budget.

    Returns:
        Boolean array, True for calibration rows; the other rows are the test part.

    Raises:
        ValueError: If the pool holds fewer than two patients, or the budget exceeds
            the calibration share.

    Examples:
        >>> mask = calibration_rows(
        ...     ["a", "a", "b", "c", "d"], seed=1, index=0, calibration_fraction=0.5
        ... )
        >>> bool(mask[0] == mask[1])  # both rows of patient "a" are on one side
        True
        >>> int(mask.sum()) > 0 and int((~mask).sum()) > 0
        True
    """
    ids = np.asarray([str(patient) for patient in patient_ids])
    patients = np.unique(ids)
    if len(patients) < 2:
        raise ValueError("a re-draw needs at least two patients in the held-out pool")

    count = round(calibration_fraction * len(patients))
    count = min(max(count, 1), len(patients) - 1)
    if calibration_patients is not None:
        if calibration_patients > count:
            raise ValueError(
                f"a budget of {calibration_patients} calibration patients exceeds the "
                f"{count} that calibration_fraction leaves for calibration"
            )
        count = calibration_patients
    order = np.random.default_rng([seed, index]).permutation(len(patients))

    return np.isin(ids, patients[order[:count]])


def budget_rows(patient_ids, *, seed, index, calibration_patients=None):
    """Calibration rows taken from a source part that is used for calibration only.

    All rows, or with a budget those of ``calibration_patients`` patients, chosen from
    (seed, re-draw) so that a smaller budget is a subset of a larger one.

    Raises:
        ValueError: If the budget exceeds the number of patients.

    Examples:
        >>> budget_rows(["a", "a", "b"], seed=0, index=0).tolist()
        [True, True, True]
        >>> int(budget_rows(["a", "a", "b"], seed=0, index=0, calibration_patients=2).sum())
        3
    """
    ids = np.asarray([str(patient) for patient in patient_ids])
    if calibration_patients is None:
        return np.ones(len(ids), dtype=bool)
    patients = np.unique(ids)
    if calibration_patients > len(patients):
        raise ValueError(
            f"a budget of {calibration_patients} calibration patients exceeds the "
            f"{len(patients)} in the source calibration part"
        )
    # A stream of its own, independent of the pool's re-draw.
    order = np.random.default_rng([seed, index, 1]).permutation(len(patients))

    return np.isin(ids, patients[order[:calibration_patients]])


SHIFT_KINDS = ("label", "covariate", "confidence")
TILT_TAIL = 0.05  # share of rows whose tilted weight is cut off at the cap


def shift_rows(labels, embeddings=None, *, kind, strength, seed, index, probabilities=None):
    """Rows kept when a held-out pool is thinned toward a shifted distribution.

    The shift is exact and known, so what a shift-aware method has to estimate can be
    checked against the truth. Each row is kept independently, with a probability
    that depends on the row only through its class (``"label"``) or a coordinate of
    its embedding (``"covariate"``). ``strength`` 0 keeps every row.

    * ``"label"``: the class proportions ``p`` become ``q`` proportional to
      ``p * exp(strength * c / (C - 1))`` for class ``c`` of ``C`` (in index order), so
      for two classes ``strength`` is the log of the factor on the odds of class 1.
      P(x | y) does not change.
    * ``"covariate"``: with ``z`` the embedding's coordinate on its first principal
      direction (standardized, computed from all of the pool's rows), the density of
      ``x`` is multiplied by ``min(exp(strength * z), c)``. P(y | x) does not change.
    * ``"confidence"``: the same along the model's confidence (its largest predicted
      probability, standardized over the pool), so a negative strength moves the test
      inputs towards the ones the model is unsure about, where it errs more.

    The cap ``c`` is the 95th percentile of ``exp(strength * z)`` over the pool. Without
    it a strong tilt keeps almost no row when the score has a long tail (a mortality
    model is confident about nearly everyone). The density ratio is still exactly known:
    it is the capped weight.

    The rows kept depend only on the pool, the strength, ``seed`` and ``index``, never
    on the method that will use them.

    Args:
        labels: One class index per row.
        embeddings: One embedding per row (only for ``"covariate"``).
        probabilities: The model's predicted probabilities per row (only for
            ``"confidence"``): shape (n,) for the positive class or (n, classes).
        kind: ``"label"`` or ``"covariate"``.
        strength: A real number; its sign gives the direction.
        seed: The repetition's seed.
        index: The re-draw number.

    Returns:
        Boolean array, True for the rows kept.

    Raises:
        ValueError: On an unknown kind, missing or malformed inputs, or if no row is kept.

    Examples:
        >>> labels = np.array([0] * 900 + [1] * 100)
        >>> kept = shift_rows(labels, kind="label", strength=2.0, seed=0, index=0)
        >>> bool(labels[kept].mean() > 0.3)  # class 1 was 10 percent of the pool
        True
        >>> bool(shift_rows(labels, kind="label", strength=0.0, seed=0, index=0).all())
        True
    """
    if kind not in SHIFT_KINDS:
        raise ValueError(f"shift kind must be one of {SHIFT_KINDS}, got {kind!r}")
    labels = np.asarray(labels)
    if labels.ndim != 1 or not len(labels):
        raise ValueError("a shift needs one class index per row")
    strength = float(strength)
    if not np.isfinite(strength):
        raise ValueError("shift strength must be a finite number")
    if kind == "label":
        classes = np.unique(labels)
        place = np.arange(len(classes)) / max(len(classes) - 1, 1)
        ratio = np.exp(strength * place)  # target / prior up to one constant
        chance = (ratio / ratio.max())[np.searchsorted(classes, labels)]
    else:
        if kind == "covariate":
            points = None if embeddings is None else np.asarray(embeddings, dtype=np.float64)
            if points is None or points.ndim != 2 or len(points) != len(labels):
                raise ValueError("a covariate shift needs one embedding per row")
            centered = points - points.mean(axis=0)
            _, vectors = np.linalg.eigh(centered.T @ centered)
            direction = vectors[:, -1]
            direction = direction * np.sign(direction[np.argmax(np.abs(direction))])
            score = centered @ direction
        else:
            chances = None if probabilities is None else np.asarray(probabilities, dtype=np.float64)
            if chances is None or len(chances) != len(labels) or chances.ndim not in (1, 2):
                raise ValueError("a confidence shift needs the predicted probabilities of every row")
            if chances.ndim == 1 or chances.shape[1] == 1:
                chances = chances.reshape(-1)
                confidence = np.maximum(chances, 1.0 - chances)
            else:
                confidence = chances.max(axis=1)
            score = confidence - confidence.mean()
        spread = score.std()
        if not spread > 0:
            raise ValueError("the pool has no spread to shift along")
        tilt = np.exp(strength * (score / spread))
        cap = np.quantile(tilt, 1.0 - TILT_TAIL)
        chance = np.minimum(tilt, cap) / cap
    kept = np.random.default_rng([seed, index, 2]).random(len(labels)) < chance
    if not kept.any():
        raise ValueError("the shift leaves no row of the pool")

    return kept
