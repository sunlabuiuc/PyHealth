"""Table 2 fairness rates and patient-cluster bootstrap intervals on test stays."""

import math

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control

from preprocess_mimic_mortality import DEMOGRAPHIC_FIELDS


METRICS = ("recall", "specificity", "parity")
RATE_COLUMNS = ["attribute", "group", "metric", "numerator", "denominator", "rate", "missing_stays", "excluded_stays"]
GAP_COLUMNS = [
    "attribute", "metric", "reference", "group", "gap", "ci_low", "ci_high",
    "valid_bootstraps", "significant_95", "p_value", "status",
]
UNKNOWN_VALUES = {
    "NA", "N/A", "NONE", "NULL", "UNK", "UNKN", "UNKNOWN", "UNKNOWN/NOT SPECIFIED",
    "NOT SPECIFIED", "NOT RECORDED", "UNABLE TO OBTAIN", "UNOBTAINABLE", "UNOB",
    "PATIENT DECLINED TO ANSWER", "DECLINED", "UNAVAILABLE",
}


def fairness_groups(values, attribute):
    """Apply the Section 5.2 exclusions and collapse known languages to two groups."""
    values = values.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    normalized = values.str.upper()
    missing = values.isna() | normalized.isin(["", "<MISSING>"])
    if attribute in {"language", "ethnicity"}:
        missing |= normalized.isin(UNKNOWN_VALUES) | normalized.str.match(r"^UNKNOWN\b", na=False)
    groups = values.mask(missing)
    if attribute == "language":
        english = normalized.str.fullmatch(r"(?:EN|ENG|ENGL|ENGLISH)(?:[-_][A-Z]{2})?", na=False)
        groups = groups.mask(groups.notna(), "Non-English").mask(~missing & english, "English")
    elif attribute == "ethnicity":
        groups = groups.str.upper()
    elif attribute == "insurance":
        # Preserve the standard MIMIC labels while accepting case and separator variants.
        code = normalized.str.replace(r"[\s_-]+", "", regex=True)
        groups = groups.mask(code.isin(["SELFPAY", "GOVERNMENT"]))
        for label in ("Medicare", "Medicaid", "Private"):
            groups = groups.mask(code.eq(label.upper()).fillna(False), label)
    return groups, int(missing.sum())


def adjust_gap_pvalues(gaps, alpha=0.05):
    """Apply BH to all available comparisons in this DataFrame, including pooled tasks."""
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


def fairness_audit(
    test_predictions, n_bootstrap=1000, min_denominator=5, min_valid_fraction=0.9, seed=42,
    binary_references=None, *, fdr_alpha=0.05, n_bootstraps=None, fixed_references=None,
):
    """Return (group_rates, gaps) dataframes for a fixed set of test predictions.

    Binary gaps use reference minus other. English and Male are defaults when present.
    For 3+ groups the reference is the observed highest eligible rate for that metric.
    References are held fixed during bootstrapping, giving pointwise intervals for
    signed contrasts. Inference with a test-selected reference is exploratory.
    fixed_references can supply validation-selected references by (attribute, metric).
    """
    if n_bootstraps is not None:  # Keep the previous keyword usable.
        n_bootstrap = n_bootstraps
    if n_bootstrap < 1 or min_denominator < 1 or not 0 < min_valid_fraction <= 1:
        raise ValueError("Bootstrap count, minimum denominator, and valid fraction must be positive")
    if test_predictions.empty:
        return pd.DataFrame(columns=RATE_COLUMNS), adjust_gap_pvalues(pd.DataFrame(columns=GAP_COLUMNS), fdr_alpha)
    if test_predictions["patient_id"].isna().any():
        raise ValueError("Patient IDs are required for clustered bootstrapping")
    if not test_predictions[["label", "prediction"]].isin([0, 1]).all().all():
        raise ValueError("Labels and thresholded predictions must be binary")

    actual = test_predictions["label"].to_numpy(dtype=bool)
    predicted = test_predictions["prediction"].to_numpy(dtype=bool)
    patient_ids, patients = pd.factorize(test_predictions["patient_id"], sort=True)
    n_patients = len(patients)
    min_valid = math.ceil(n_bootstrap * min_valid_fraction)
    rates, gaps = [], []

    numerator_masks, denominator_masks = fairness_masks(actual, predicted)

    for attribute in DEMOGRAPHIC_FIELDS:
        values, missing_stays = fairness_groups(test_predictions[attribute], attribute)
        present = values.notna().to_numpy(dtype=bool)
        excluded_stays = int((~present).sum())
        group_ids, index = pd.factorize(values[present], sort=True)
        groups = index.tolist()
        if not groups:
            for metric in METRICS:
                rates.append(dict(attribute=attribute, group=None, metric=metric, numerator=0,
                                  denominator=0, rate=np.nan, missing_stays=missing_stays,
                                  excluded_stays=excluded_stays))
            continue
        stay_patients = patient_ids[present]
        # Each resampled patient supplies all of that patient's stays, with multiplicity.
        rng = np.random.default_rng(seed)
        draws = np.full((n_bootstrap, len(METRICS), len(groups)), np.nan)
        group_counts = []
        for numerator, denominator in zip(numerator_masks, denominator_masks):
            group_counts.append((group_ids[numerator[present]], group_ids[denominator[present]],
                                 stay_patients[numerator[present]], stay_patients[denominator[present]]))

        for trial in range(n_bootstrap):
            sampled = rng.integers(n_patients, size=n_patients)
            counts = np.bincount(sampled, minlength=n_patients)
            for m, (num_group, den_group, num_patient, den_patient) in enumerate(group_counts):
                num = np.bincount(num_group, weights=counts[num_patient], minlength=len(groups))
                den = np.bincount(den_group, weights=counts[den_patient], minlength=len(groups))
                np.divide(num, den, out=draws[trial, m], where=den > 0)

        for m, metric in enumerate(METRICS):
            num_group, den_group, _, _ = group_counts[m]
            num = np.bincount(num_group, minlength=len(groups))
            den = np.bincount(den_group, minlength=len(groups))
            eligible = den >= min_denominator
            observed = np.divide(num, den, out=np.full(len(groups), np.nan), where=eligible)
            for i, group in enumerate(groups):
                rates.append(dict(attribute=attribute, group=group, metric=metric, numerator=num[i],
                                  denominator=den[i], rate=observed[i], missing_stays=missing_stays,
                                  excluded_stays=excluded_stays))

            if len(groups) < 2:
                continue
            fixed = fixed_references is not None
            reference_name = None
            if fixed:
                reference_name = fixed_references.get((attribute, metric))
                reference = groups.index(reference_name) if reference_name in groups else None
            elif len(groups) == 2:
                default = groups[0]
                if attribute == "gender":
                    default = next((group for group in groups if group.casefold() in {"m", "male"}), default)
                reference_name = (binary_references or {}).get(attribute, default)
                if reference_name not in groups:
                    raise ValueError(f"Unknown reference group {reference_name!r} for {attribute}")
                reference = groups.index(reference_name)
            else:
                reference = int(np.nanargmax(observed)) if eligible.any() else None

            for i, group in enumerate(groups):
                if i == reference:
                    continue
                gap, low, high, p_value, valid, significant = np.nan, np.nan, np.nan, np.nan, 0, None
                status = "validation reference unavailable" if fixed and reference is None else "insufficient group denominator"
                if reference is not None and eligible[reference] and eligible[i]:
                    # Eq. 2, with the requested highest-rate reference for multi-group attributes.
                    gap = observed[reference] - observed[i]
                    boot_gaps = draws[:, m, reference] - draws[:, m, i]
                    boot_gaps = boot_gaps[np.isfinite(boot_gaps)]
                    valid = len(boot_gaps)
                    status = "insufficient valid bootstrap draws"
                    if valid >= min_valid:
                        low, high = np.percentile(boot_gaps, [2.5, 97.5])
                        significant = bool(low > 0 or high < 0)
                        # Center the draws at zero for a two-sided null test. Add one for finite resampling.
                        extreme = np.count_nonzero(np.abs(boot_gaps - gap) >= abs(gap))
                        p_value = (extreme + 1) / (valid + 1)
                        status = "ok"
                gaps.append(dict(attribute=attribute, metric=metric,
                                 reference=groups[reference] if reference is not None else reference_name,
                                 group=group, gap=gap, ci_low=low, ci_high=high,
                                 valid_bootstraps=valid, significant_95=significant, p_value=p_value, status=status))

    return pd.DataFrame(rates, columns=RATE_COLUMNS), adjust_gap_pvalues(pd.DataFrame(gaps, columns=GAP_COLUMNS), fdr_alpha)


def fairness_masks(actual, predicted):
    """Return Table 2 numerator and denominator masks in METRICS order."""
    return (actual & predicted, ~actual & ~predicted, predicted), (actual, ~actual, np.ones(len(actual), dtype=bool))
