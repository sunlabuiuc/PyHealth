# Zhaojie Chai (ZhaojieC)
"""Attach a predeclared sex-group AUROC range and minimum to one result."""

from dataclasses import replace
from math import isfinite

from .model import summarize
from .subgroups import subgroup_scores

METRIC = "sex_auroc_gap"
WORST = "worst_auc__sex"


def _pair(rows, predictions, threshold, groups, minimum, max_unknown):
    rows = list(rows)
    report = subgroup_scores(rows, predictions, threshold=threshold)["groups"]["sex"]
    counts = report["counts"]
    if set(counts) - {"unknown"} != groups:
        return None
    if counts.get("unknown", 0) / len(rows) > max_unknown:
        return None

    # Repeated predictions of one patient cannot satisfy a support floor.
    support = {(g, y): set() for g in groups for y in (0, 1)}
    known = {}
    for row in rows:
        group = (row.get("sex") or "").strip()
        if group in groups:
            pid = row["patient_id"]
            if known.setdefault(pid, group) != group:
                return None
            support[group, row["label"]].add(pid)
    if any(len(ids) < minimum for ids in support.values()):
        return None
    aucs = [report["scores"][g]["auc"] for g in groups]
    if any(v is None or not isfinite(v) or not 0 <= v <= 1 for v in aucs):
        return None
    return {METRIC: max(aucs) - min(aucs), WORST: min(aucs)}


def with_sex_auroc_gap(result, runs, *, groups, min_patients_per_class, max_unknown):
    """Extend a fresh successful Result from one binary evaluation.

    Report the minimum group AUROC and the range separately for each seed.
    runs yields (integer seed, samples, predictions, explicit threshold).
    Use the same approved group vocabulary and eligibility policy for every
    seed. Unknown fraction is observation-weighted. No input rows are saved.

    Examples:
        >>> from pyhealth.benchmarks.base import Result
        >>> base = Result("success", {}, {"seeds": {"7": {"metrics": {}}}})
        >>> keys = [dict(patient_id=str(i), stay_id=str(i), as_of="hour-24")
        ...         for i in range(4)]
        >>> samples = [dict(k, sex="AABB"[i], label=i % 2)
        ...            for i, k in enumerate(keys)]
        >>> preds = [dict(k, prob=float(i % 2)) for i, k in enumerate(keys)]
        >>> out = with_sex_auroc_gap(
        ...     base, [(7, samples, preds, 0.5)], groups=("A", "B"),
        ...     min_patients_per_class=1, max_unknown=0)
        >>> float(out.metrics["sex_auroc_gap"]["mean"])
        0.0
    """
    if isinstance(groups, str):
        raise TypeError("Supply a collection of group labels")
    labels = tuple(groups)
    if (
        len(labels) < 2
        or any(
            not isinstance(g, str) or not g or g.strip() != g or g.lower() == "unknown"
            for g in labels
        )
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Expected distinct known groups")
    if type(min_patients_per_class) is not int or min_patients_per_class < 1:
        raise ValueError("Specify positive support")
    if type(max_unknown) not in (float, int) or not 0 <= max_unknown <= 1:
        raise ValueError("Specify the maximum unknown fraction")
    seeds = result.metadata.get("seeds")
    names = {METRIC, WORST}
    if result.status != "success" or not seeds or names.intersection(result.metrics):
        raise ValueError("Expected an unaugmented, successful seeded result")
    pairs = {}
    for seed, samples, predictions, threshold in runs:
        key = str(seed)
        if type(seed) is not int or key not in seeds or key in pairs:
            raise ValueError("Unexpected or duplicate seed")
        if names.intersection(seeds[key]["metrics"]):
            raise ValueError("Refusing to overwrite a seed metric")
        pairs[key] = _pair(
            samples,
            predictions,
            threshold,
            set(labels),
            min_patients_per_class,
            max_unknown,
        )
    if pairs.keys() != seeds.keys():
        raise ValueError("Missing seed")
    missing = {METRIC: None, WORST: None}
    updated = {
        key: {**entry, "metrics": {**entry["metrics"], **(pairs[key] or missing)}}
        for key, entry in seeds.items()
    }
    metrics = dict(result.metrics)
    if None not in pairs.values():
        metrics.update(summarize([pairs[k] for k in seeds]))
    return replace(
        result, metrics=metrics, metadata={**result.metadata, "seeds": updated}
    )
