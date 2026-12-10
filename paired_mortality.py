"""Paired ICU-stay performance and fairness changes using patient-cluster bootstrap."""

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from mortality_fairness import METRICS, adjust_gap_pvalues, fairness_groups, fairness_masks
from preprocess_mimic_mortality import DEMOGRAPHIC_FIELDS


def paired_mortality_changes(predictions, baseline_gaps, *, n_bootstrap=1000, min_denominator=5, seed=42):
    """Pair each arm to 'original' and estimate arm minus baseline on the same patient draws.

    Fairness changes are differences in absolute gap size for a fixed group comparison.
    Signed gaps and subgroup rates remain available in the individual-arm evaluations.
    """
    if n_bootstrap < 1 or min_denominator < 1:
        raise ValueError("Bootstrap count and minimum denominator must be positive")
    original = predictions["original"].set_index("visit_id", verify_integrity=True)
    if original.empty or original["patient_id"].isna().any():
        raise ValueError("Paired comparisons require test stays with patient IDs")
    metadata = ["patient_id", "label", *DEMOGRAPHIC_FIELDS]
    arms = list(predictions)
    aligned = []
    for name in arms:
        frame = predictions[name].set_index("visit_id", verify_integrity=True)
        if len(frame) != len(original) or not original.index.isin(frame.index).all():
            raise ValueError(f"Test stays differ for {name}")
        frame = frame.reindex(original.index)
        if not frame[metadata].equals(original[metadata]):
            raise ValueError(f"Test labels or demographics differ for {name}")
        aligned.append(frame)

    actual = original["label"].to_numpy(dtype=bool)
    probabilities = [frame["probability"].to_numpy() for frame in aligned]
    masks = [fairness_masks(actual, frame["prediction"].to_numpy(dtype=bool)) for frame in aligned]
    groups = {attribute: fairness_groups(original[attribute], attribute)[0] for attribute in DEMOGRAPHIC_FIELDS}
    metadata = [{"measure": "performance", "metric": metric} for metric in ("AUROC", "AUPRC")]
    contrasts = []
    for gap in baseline_gaps.itertuples(index=False):
        metric_index = METRICS.index(gap.metric)
        values = groups[gap.attribute]
        reference = values.eq(gap.reference).fillna(False).to_numpy(dtype=bool)
        group = values.eq(gap.group).fillna(False).to_numpy(dtype=bool)
        denominator = masks[0][1][metric_index]
        left, right = reference & denominator, group & denominator
        metadata.append(dict(measure="absolute_gap", metric=gap.metric, attribute=gap.attribute,
                             reference=gap.reference, group=gap.group))
        if min(left.sum(), right.sum()) < min_denominator:
            contrasts.append(None)
            continue
        subsets = [(reference & numerator[metric_index], group & numerator[metric_index])
                   for numerator, _ in masks]
        contrasts.append((left, right, subsets))

    def statistics(weights):
        scores = np.full((len(arms), len(metadata)), np.nan)
        has_positives, has_negatives = weights[actual].sum() > 0, weights[~actual].sum() > 0
        for index, prob in enumerate(probabilities):
            if has_positives:
                scores[index, 1] = average_precision_score(actual, prob, sample_weight=weights)
                if has_negatives:
                    scores[index, 0] = roc_auc_score(actual, prob, sample_weight=weights)
        for column, contrast in enumerate(contrasts, start=2):
            if contrast is None:
                continue
            left, right, subsets = contrast
            n_left, n_right = weights[left].sum(), weights[right].sum()
            if n_left and n_right:
                scores[:, column] = [abs(weights[a].sum() / n_left - weights[b].sum() / n_right) for a, b in subsets]
        return scores

    patient_ids, patients = pd.factorize(original["patient_id"], sort=True)
    rng = np.random.default_rng(seed)
    observed = statistics(np.ones(len(original), dtype=int))
    baseline = arms.index("original")
    draws = np.empty((n_bootstrap, len(arms), len(metadata)))
    for trial in range(n_bootstrap):
        patient_counts = np.bincount(rng.integers(len(patients), size=len(patients)), minlength=len(patients))
        scores = statistics(patient_counts[patient_ids])
        draws[trial] = scores - scores[baseline]

    rows = []
    for index, arm in enumerate(arms):
        if index == baseline:
            continue
        for column, comparison in enumerate(metadata):
            before, after = observed[baseline, column], observed[index, column]
            delta = after - before
            replicates = draws[:, index, column]
            replicates = replicates[np.isfinite(replicates)]
            low, high, p_value, significant = np.nan, np.nan, np.nan, None
            if np.isfinite(delta) and len(replicates) >= math.ceil(0.9 * n_bootstrap):
                low, high = np.percentile(replicates, [2.5, 97.5])
                p_value = (1 + np.count_nonzero(np.abs(replicates - delta) >= abs(delta))) / (1 + len(replicates))
                significant = bool(low > 0 or high < 0)
            rows.append(dict(arm=arm, **comparison, baseline=before, value=after, delta=delta,
                             ci_low=low, ci_high=high, p_value=p_value, significant_95=significant,
                             valid_bootstraps=len(replicates)))
    return adjust_gap_pvalues(pd.DataFrame(rows))
