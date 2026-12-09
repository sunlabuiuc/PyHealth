"""Table 2 fairness rates and patient-cluster bootstrap intervals on test stays."""

import math

import numpy as np
import pandas as pd

from preprocess_mimic_mortality import DEMOGRAPHIC_FIELDS


METRICS = ("parity", "recall", "specificity")
RATE_COLUMNS = ["attribute", "group", "metric", "numerator", "denominator", "rate", "missing_stays"]
GAP_COLUMNS = [
    "attribute", "metric", "reference", "group", "gap", "ci_low", "ci_high",
    "valid_bootstraps", "significant_95", "status",
]


def fairness_audit(
    test_predictions, n_bootstraps=1000, min_denominator=5, min_valid_fraction=0.9, seed=42,
    binary_references=None,
):
    """Return (group_rates, gaps) dataframes for a fixed set of test predictions.

    Binary gaps use reference minus other, with the first sorted group as default.
    For 3+ groups the reference is the observed highest eligible rate for that metric.
    References are held fixed during bootstrapping, giving pointwise intervals for
    signed contrasts. Inference with a test-selected reference is exploratory.
    """
    if n_bootstraps < 1 or min_denominator < 1 or not 0 < min_valid_fraction <= 1:
        raise ValueError("Bootstrap count, minimum denominator, and valid fraction must be positive")
    if test_predictions.empty:
        return pd.DataFrame(columns=RATE_COLUMNS), pd.DataFrame(columns=GAP_COLUMNS)
    if test_predictions["patient_id"].isna().any():
        raise ValueError("Patient IDs are required for clustered bootstrapping")
    if not test_predictions[["label", "prediction"]].isin([0, 1]).all().all():
        raise ValueError("Labels and thresholded predictions must be binary")

    actual = test_predictions["label"].to_numpy(dtype=bool)
    predicted = test_predictions["prediction"].to_numpy(dtype=bool)
    patient_ids, patients = pd.factorize(test_predictions["patient_id"], sort=True)
    n_patients = len(patients)
    min_valid = math.ceil(n_bootstraps * min_valid_fraction)
    rates, gaps = [], []

    # Table 2 denominators are all stays, positive stays, and negative stays.
    denominator_masks = (np.ones(len(actual), dtype=bool), actual, ~actual)
    numerator_masks = (predicted, actual & predicted, ~actual & ~predicted)

    for attribute in DEMOGRAPHIC_FIELDS:
        values = test_predictions[attribute].astype("string").str.strip()
        present = (values.notna() & ~values.isin(["", "<MISSING>"])).to_numpy(dtype=bool)
        group_ids, index = pd.factorize(values[present], sort=True)
        groups = index.tolist()
        if not groups:
            for metric in METRICS:
                rates.append(dict(attribute=attribute, group=None, metric=metric, numerator=0,
                                  denominator=0, rate=np.nan, missing_stays=len(values)))
            continue
        stay_patients = patient_ids[present]
        # Each resampled patient supplies all of that patient's stays, with multiplicity.
        rng = np.random.default_rng(seed)
        draws = np.full((n_bootstraps, len(METRICS), len(groups)), np.nan)
        group_counts = []
        for numerator, denominator in zip(numerator_masks, denominator_masks):
            group_counts.append((group_ids[numerator[present]], group_ids[denominator[present]],
                                 stay_patients[numerator[present]], stay_patients[denominator[present]]))

        for trial in range(n_bootstraps):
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
                                  denominator=den[i], rate=observed[i], missing_stays=(~present).sum()))

            if len(groups) < 2:
                continue
            if len(groups) == 2:
                reference_name = (binary_references or {}).get(attribute, groups[0])
                if reference_name not in groups:
                    raise ValueError(f"Unknown reference group {reference_name!r} for {attribute}")
                reference = groups.index(reference_name)
            else:
                reference = int(np.nanargmax(observed)) if eligible.any() else None

            for i, group in enumerate(groups):
                if i == reference:
                    continue
                gap, low, high, valid, significant = np.nan, np.nan, np.nan, 0, None
                status = "insufficient group denominator"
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
                        status = "ok"
                gaps.append(dict(attribute=attribute, metric=metric,
                                 reference=groups[reference] if reference is not None else None,
                                 group=group, gap=gap, ci_low=low, ci_high=high,
                                 valid_bootstraps=valid, significant_95=significant, status=status))

    return pd.DataFrame(rates, columns=RATE_COLUMNS), pd.DataFrame(gaps, columns=GAP_COLUMNS)
