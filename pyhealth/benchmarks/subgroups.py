"""Score one binary benchmark endpoint at a preselected operating point."""

from collections import Counter
from collections.abc import Iterable, Mapping
from math import isfinite
from numbers import Real

from pyhealth.metrics.group_fairness import group_fairness_metrics_fn

_FIELDS = ("age_group", "sex", "race", "ethnicity")
_METRICS = ("auc", "acc", "fpr", "fnr")


def _key(row):
    key = tuple(row[name] for name in ("patient_id", "stay_id", "as_of"))
    if any(not isinstance(v, str) or not v.strip() or v.strip() != v for v in key):
        raise ValueError("Use nonempty canonical string keys")
    return key


def _probability(value):
    if isinstance(value, bool) or not isinstance(value, Real) or not 0 <= value <= 1:
        raise ValueError("Expected a probability in [0, 1]")
    return float(value)


def _finite_or_none(score):
    return float(score) if isfinite(score) else None


def subgroup_scores(
    samples: Iterable[Mapping], predictions: Iterable[Mapping], *, threshold: float
) -> dict:
    """Join held-out predictions to evaluation attributes and report group metrics.

    Supply one dataset, task, seed and endpoint per call. Both inputs must use
    the same canonical patient_id, stay_id and as_of strings. Each sample has
    a binary label plus optional age_group, sex, race and ethnicity categories.
    Use approved group labels, never free text or identifiers. Missing categories
    use None. Each prediction has a probability under the key 'prob'.

    Choose the threshold before scoring, e.g. on validation data. Counts refer
    to observations. No case keys are emitted. Apply the dataset's disclosure
    rules (including small-cell suppression) before sharing any results.

    Examples:
        >>> a = {"patient_id": "p1", "stay_id": "s1", "as_of": "hour-6"}
        >>> b = {"patient_id": "p2", "stay_id": "s2", "as_of": "hour-6"}
        >>> samples = [dict(a, label=1, sex="F"), dict(b, label=0, sex="F")]
        >>> predictions = [dict(b, prob=0.2), dict(a, prob=0.7)]
        >>> report = subgroup_scores(samples, predictions, threshold=0.5)
        >>> report["groups"]["sex"]["scores"]["F"]["acc"]
        1.0
    """
    threshold = _probability(threshold)
    samples = list(samples)
    keys = [_key(row) for row in samples]
    if not keys or len(set(keys)) != len(samples):
        raise ValueError("Expected nonempty, distinct evaluation samples")
    lookup = {}
    for row in predictions:
        k = _key(row)
        if k in lookup:
            raise ValueError("Duplicate prediction")
        lookup[k] = _probability(row["prob"])
    if set(keys) != set(lookup):
        raise ValueError("Predictions and samples must cover exactly the same keys")
    labels = [row["label"] for row in samples]
    if any(v not in (0, 1) for v in labels):
        raise ValueError("Expected binary labels")
    probs = [lookup[k] for k in keys]
    report = {}
    for field in _FIELDS:
        groups = []
        for row in samples:
            group = row.get(field)
            if group is not None and not isinstance(group, str):
                raise ValueError("Group labels must be strings or None")
            groups.append((group or "").strip() or "unknown")
        counts = Counter(groups)
        # Avoid collisions between source labels and summary keys such as auc_gap.
        ids = {g: str(i) for i, g in enumerate(sorted(counts))}
        result = {"counts": dict(counts), "scores": None}
        if set(counts) != {"unknown"}:
            scores = group_fairness_metrics_fn(
                labels,
                probs,
                [ids[g] for g in groups],
                metrics=list(_METRICS),
                threshold=threshold,
            )
            result["scores"] = {
                g: {m: _finite_or_none(scores[f"{m}_{ids[g]}"]) for m in _METRICS}
                for g in ids
            }
        report[field] = result
    return {"threshold": threshold, "groups": report}
