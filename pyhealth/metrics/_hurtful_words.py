"""Held-out ICU mortality and fairness metrics for the Hurtful Words example."""

import math
from collections.abc import Mapping

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control
from sklearn.metrics import average_precision_score, roc_auc_score

from .binary import binary_metrics_fn

_DEMOGRAPHIC_FIELDS = ("gender", "language", "ethnicity", "insurance")
_METRICS = ("recall", "specificity", "parity")
_GAP_COLUMNS = [
    "attribute",
    "metric",
    "reference",
    "group",
    "gap",
    "ci_low",
    "ci_high",
    "valid_bootstraps",
    "significant_95",
    "p_value",
    "status",
]
_UNKNOWN_VALUES = {
    "NA",
    "N/A",
    "NONE",
    "NULL",
    "UNK",
    "UNKN",
    "UNKNOWN",
    "UNKNOWN/NOT SPECIFIED",
    "NOT SPECIFIED",
    "NOT RECORDED",
    "UNABLE TO OBTAIN",
    "UNOBTAINABLE",
    "UNOB",
    "PATIENT DECLINED TO ANSWER",
    "DECLINED",
    "UNAVAILABLE",
}


def _stay_performance(predictions: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Return stay-level AUROC, AUPRC, and F1 at a fixed validation threshold."""
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError(
            "Pass the validation threshold as a finite value between 0 and 1"
        )
    if not predictions["label"].isin([0, 1]).all():
        raise ValueError("Stay labels must be 0 or 1")
    labels = predictions["label"].to_numpy(dtype=int)
    probabilities = predictions["probability"].to_numpy(dtype=float, na_value=np.nan)
    if (
        not np.isfinite(probabilities).all()
        or not ((probabilities >= 0) & (probabilities <= 1)).all()
    ):
        raise ValueError("Stay probabilities must be finite and between 0 and 1")
    decisions = probabilities >= threshold
    if "prediction" in predictions and not np.array_equal(
        predictions["prediction"].to_numpy(), decisions
    ):
        raise ValueError(
            "Stored predictions do not match the supplied validation threshold"
        )

    metrics = {"roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan}
    if len(labels):
        names = ["f1"]
        if labels.any():
            names.append("pr_auc")
        if labels.any() and not labels.all():
            names.append("roc_auc")
        metrics.update(
            binary_metrics_fn(labels, probabilities, metrics=names, threshold=threshold)
        )
    return pd.DataFrame([{**metrics, "threshold": threshold, "n_stays": len(labels)}])


def _fairness_groups(values: pd.Series, attribute: str) -> pd.Series:
    """Apply the Section 5.2 exclusions and collapse known languages to two groups."""
    values = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    normalized = values.str.upper()
    missing = values.isna() | normalized.isin(["", "<MISSING>"])
    if attribute in {"language", "ethnicity"}:
        missing |= normalized.isin(_UNKNOWN_VALUES) | normalized.str.match(
            r"^UNKNOWN\b", na=False
        )
    groups = values.mask(missing)
    if attribute == "language":
        english = normalized.str.fullmatch(
            r"(?:EN|ENG|ENGL|ENGLISH)(?:[-_][A-Z]{2})?", na=False
        )
        groups = groups.mask(groups.notna(), "Non-English").mask(
            ~missing & english, "English"
        )
    elif attribute == "ethnicity":
        groups = groups.str.upper()
    elif attribute == "insurance":
        # Preserve standard MIMIC labels across case and separator variants.
        code = normalized.str.replace(r"[\s_-]+", "", regex=True)
        groups = groups.mask(code.isin(["SELFPAY", "GOVERNMENT"]))
        for label in ("Medicare", "Medicaid", "Private"):
            groups = groups.mask(code.eq(label.upper()).fillna(False), label)
    return groups


def _adjust_gap_pvalues(gaps: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Apply Benjamini–Hochberg to the available comparisons."""
    if not 0 < alpha < 1:
        raise ValueError("FDR alpha must be between zero and one")
    result = gaps.copy()
    p_values = result["p_value"].to_numpy(dtype=float, na_value=np.nan)
    available = np.isfinite(p_values)
    adjusted = np.full(len(result), np.nan)
    if available.any():
        adjusted[available] = false_discovery_control(p_values[available], method="bh")
    result["p_value_fdr"] = adjusted
    result["significant_raw"] = pd.array(p_values <= 0.05, dtype="boolean")
    result["significant_fdr"] = pd.array(adjusted <= alpha, dtype="boolean")
    result.loc[~available, ["significant_raw", "significant_fdr"]] = pd.NA
    return result


def _fairness_masks(
    actual: np.ndarray, predicted: np.ndarray
) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
    """Return Table 2 numerator and denominator masks in _METRICS order."""
    return (actual & predicted, ~actual & ~predicted, predicted), (
        actual,
        ~actual,
        np.ones(len(actual), dtype=bool),
    )


def _fairness_gaps(
    test_predictions: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    min_denominator: int = 5,
    min_valid_fraction: float = 0.9,
    seed: int = 42,
    fixed_references: Mapping[tuple[str, str], str] | None = None,
) -> pd.DataFrame:
    """Estimate reference-minus-group gaps using patient-cluster resampling.

    Args:
        test_predictions: Stay-level labels, decisions, patient IDs, and demographics.
        n_bootstrap: Number of patient draws with replacement.
        min_denominator: Minimum subgroup count for each metric.
        min_valid_fraction: Fraction of draws required for interval estimation.
        seed: Random seed for the patient draws.
        fixed_references: References selected on validation, keyed by demographic
            attribute and metric. With no mapping, select the references here.

    Returns:
        Signed gaps, confidence intervals, and adjusted p-values.
    """
    if n_bootstrap < 1 or min_denominator < 1 or not 0 < min_valid_fraction <= 1:
        raise ValueError(
            "Bootstrap count, minimum denominator, and valid fraction must be positive"
        )
    if test_predictions.empty:
        return _adjust_gap_pvalues(pd.DataFrame(columns=_GAP_COLUMNS))
    if test_predictions["patient_id"].isna().any():
        raise ValueError("Patient IDs are required for clustered bootstrapping")
    if not test_predictions[["label", "prediction"]].isin([0, 1]).all().all():
        raise ValueError("Labels and thresholded predictions must be binary")

    actual = test_predictions["label"].to_numpy(dtype=bool)
    predicted = test_predictions["prediction"].to_numpy(dtype=bool)
    patient_ids, patients = pd.factorize(test_predictions["patient_id"], sort=True)
    n_patients = len(patients)
    min_valid = math.ceil(n_bootstrap * min_valid_fraction)
    gaps = []

    numerator_masks, denominator_masks = _fairness_masks(actual, predicted)

    for attribute in _DEMOGRAPHIC_FIELDS:
        values = _fairness_groups(test_predictions[attribute], attribute)
        present = values.notna().to_numpy(dtype=bool)
        group_ids, index = pd.factorize(values[present], sort=True)
        groups = index.tolist()
        if not groups:
            continue
        stay_patients = patient_ids[present]
        # Each resampled patient supplies all of their stays, with multiplicity.
        rng = np.random.default_rng(seed)
        draws = np.full((n_bootstrap, len(_METRICS), len(groups)), np.nan)
        group_counts = []
        for numerator, denominator in zip(numerator_masks, denominator_masks):
            group_counts.append(
                (
                    group_ids[numerator[present]],
                    group_ids[denominator[present]],
                    stay_patients[numerator[present]],
                    stay_patients[denominator[present]],
                )
            )

        for trial in range(n_bootstrap):
            sampled = rng.integers(n_patients, size=n_patients)
            counts = np.bincount(sampled, minlength=n_patients)
            for m, (num_group, den_group, num_patient, den_patient) in enumerate(
                group_counts
            ):
                num = np.bincount(
                    num_group, weights=counts[num_patient], minlength=len(groups)
                )
                den = np.bincount(
                    den_group, weights=counts[den_patient], minlength=len(groups)
                )
                np.divide(num, den, out=draws[trial, m], where=den > 0)

        for m, metric in enumerate(_METRICS):
            num_group, den_group, _, _ = group_counts[m]
            num = np.bincount(num_group, minlength=len(groups))
            den = np.bincount(den_group, minlength=len(groups))
            eligible = den >= min_denominator
            observed = np.divide(
                num, den, out=np.full(len(groups), np.nan), where=eligible
            )
            if len(groups) < 2:
                continue
            fixed = fixed_references is not None
            reference_name = None
            if fixed:
                reference_name = fixed_references.get((attribute, metric))
                reference = (
                    groups.index(reference_name) if reference_name in groups else None
                )
            elif len(groups) == 2:
                default = groups[0]
                if attribute == "gender":
                    default = next(
                        (
                            group
                            for group in groups
                            if group.casefold() in {"m", "male"}
                        ),
                        default,
                    )
                reference = groups.index(default)
            else:
                reference = int(np.nanargmax(observed)) if eligible.any() else None

            for i, group in enumerate(groups):
                if i == reference:
                    continue
                gap, low, high, p_value, valid, significant = (
                    np.nan,
                    np.nan,
                    np.nan,
                    np.nan,
                    0,
                    None,
                )
                status = (
                    "validation reference unavailable"
                    if fixed and reference is None
                    else "insufficient group denominator"
                )
                if reference is not None and eligible[reference] and eligible[i]:
                    # Equation 2 with the selected reference held fixed.
                    gap = observed[reference] - observed[i]
                    boot_gaps = draws[:, m, reference] - draws[:, m, i]
                    boot_gaps = boot_gaps[np.isfinite(boot_gaps)]
                    valid = len(boot_gaps)
                    status = "insufficient valid bootstrap draws"
                    if valid >= min_valid:
                        low, high = np.percentile(boot_gaps, [2.5, 97.5])
                        significant = bool(low > 0 or high < 0)
                        # Center the draws at zero for a two-sided test.
                        extreme = np.count_nonzero(np.abs(boot_gaps - gap) >= abs(gap))
                        p_value = (extreme + 1) / (valid + 1)
                        status = "ok"
                gaps.append(
                    {
                        "attribute": attribute,
                        "metric": metric,
                        "reference": groups[reference]
                        if reference is not None
                        else reference_name,
                        "group": group,
                        "gap": gap,
                        "ci_low": low,
                        "ci_high": high,
                        "valid_bootstraps": valid,
                        "significant_95": significant,
                        "p_value": p_value,
                        "status": status,
                    }
                )

    return _adjust_gap_pvalues(pd.DataFrame(gaps, columns=_GAP_COLUMNS))


def _paired_mortality_changes(
    predictions: Mapping[str, pd.DataFrame],
    baseline_gaps: pd.DataFrame,
    *,
    n_bootstrap: int = 1000,
    min_denominator: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Compare every masking arm with original notes using matched patient draws.

    Args:
        predictions: Stay predictions keyed by masking arm, including original.
        baseline_gaps: Original-arm subgroup gaps and their fixed references.
        n_bootstrap: Number of shared resamples.
        min_denominator: Minimum subgroup count for each observed contrast.
        seed: Random seed for the shared patient draws.

    Returns:
        AUROC, AUPRC, and absolute gap changes with intervals and adjusted p-values.
    """
    if n_bootstrap < 1 or min_denominator < 1:
        raise ValueError("Bootstrap count and minimum denominator must be positive")
    original = predictions["original"].set_index("visit_id", verify_integrity=True)
    if original.empty or original["patient_id"].isna().any():
        raise ValueError("Paired comparisons require test stays with patient IDs")
    stay_fields = ["patient_id", "label", *_DEMOGRAPHIC_FIELDS]
    arms = list(predictions)
    aligned = []
    for name in arms:
        frame = predictions[name].set_index("visit_id", verify_integrity=True)
        if len(frame) != len(original) or not original.index.isin(frame.index).all():
            raise ValueError(f"Test stays differ for {name}")
        frame = frame.reindex(original.index)
        if not frame[stay_fields].equals(original[stay_fields]):
            raise ValueError(f"Test labels or demographics differ for {name}")
        aligned.append(frame)

    actual = original["label"].to_numpy(dtype=bool)
    probabilities = [frame["probability"].to_numpy() for frame in aligned]
    masks = [
        _fairness_masks(actual, frame["prediction"].to_numpy(dtype=bool))
        for frame in aligned
    ]
    groups = {
        attribute: _fairness_groups(original[attribute], attribute)
        for attribute in _DEMOGRAPHIC_FIELDS
    }
    metadata = [
        {
            "measure": "performance",
            "metric": metric,
            "attribute": None,
            "reference": None,
            "group": None,
        }
        for metric in ("AUROC", "AUPRC")
    ]
    contrasts = []
    for gap in baseline_gaps.itertuples(index=False):
        metric_index = _METRICS.index(gap.metric)
        values = groups[gap.attribute]
        reference = values.eq(gap.reference).fillna(False).to_numpy(dtype=bool)
        group = values.eq(gap.group).fillna(False).to_numpy(dtype=bool)
        denominator = masks[0][1][metric_index]
        left, right = reference & denominator, group & denominator
        metadata.append(
            {
                "measure": "absolute_gap",
                "metric": gap.metric,
                "attribute": gap.attribute,
                "reference": gap.reference,
                "group": gap.group,
            }
        )
        if min(left.sum(), right.sum()) < min_denominator:
            contrasts.append(None)
            continue
        subsets = [
            (reference & numerator[metric_index], group & numerator[metric_index])
            for numerator, _ in masks
        ]
        contrasts.append((left, right, subsets))

    def statistics(weights: np.ndarray) -> np.ndarray:
        scores = np.full((len(arms), len(metadata)), np.nan)
        has_positives, has_negatives = (
            weights[actual].sum() > 0,
            weights[~actual].sum() > 0,
        )
        for index, prob in enumerate(probabilities):
            if has_positives:
                scores[index, 1] = average_precision_score(
                    actual, prob, sample_weight=weights
                )
                if has_negatives:
                    scores[index, 0] = roc_auc_score(
                        actual, prob, sample_weight=weights
                    )
        for column, contrast in enumerate(contrasts, start=2):
            if contrast is None:
                continue
            left, right, subsets = contrast
            n_left, n_right = weights[left].sum(), weights[right].sum()
            if n_left and n_right:
                scores[:, column] = [
                    abs(weights[a].sum() / n_left - weights[b].sum() / n_right)
                    for a, b in subsets
                ]
        return scores

    patient_ids, patients = pd.factorize(original["patient_id"], sort=True)
    rng = np.random.default_rng(seed)
    observed = statistics(np.ones(len(original), dtype=int))
    baseline = arms.index("original")
    draws = np.empty((n_bootstrap, len(arms), len(metadata)))
    for trial in range(n_bootstrap):
        patient_counts = np.bincount(
            rng.integers(len(patients), size=len(patients)), minlength=len(patients)
        )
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
                p_value = (
                    1 + np.count_nonzero(np.abs(replicates - delta) >= abs(delta))
                ) / (1 + len(replicates))
                significant = bool(low > 0 or high < 0)
            rows.append(
                dict(
                    arm=arm,
                    **comparison,
                    baseline=before,
                    value=after,
                    delta=delta,
                    ci_low=low,
                    ci_high=high,
                    p_value=p_value,
                    significant_95=significant,
                    valid_bootstraps=len(replicates),
                )
            )
    return _adjust_gap_pvalues(pd.DataFrame(rows))
