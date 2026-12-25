"""Patient-averaged medication scoring with pooled drug interactions.

Contributor: Giovanni Dall'Olio.
Supports BTY-107's GiantMed evaluation, independently of model training.
Paper: https://doi.org/10.1145/3770854.3780297.
"""

from typing import Literal

import numpy as np
from sklearn.metrics import average_precision_score

from .predictions import MedicationPredictions


def score_medication_predictions(
    predictions: MedicationPredictions,
    *,
    medication_count_aggregation: Literal["patient", "visit"] = "patient",
) -> dict[str, dict[str, float]]:
    """Score all arms on identical medication labels and patient/visit rows.

    Jaccard, F1 and average precision (``pr_auc``) are computed per visit,
    then averaged within each patient, then across patients. ``pr_auc`` is
    average precision, not trapezoidal area. Empty targets have AP zero;
    empty target/prediction sets have Jaccard/F1 zero, matching the released
    GiantMed evaluator. Decisions use the saved inclusive threshold.

    DDI rate pools interacting unordered pairs over all predicted pairs in
    all visits. Either adjacency direction denotes an interaction. No pairs
    yields zero. Medication counts use patient averaging by default, as in
    the released LLM evaluator; ``visit`` selects a visit-weighted mean.

    Args:
        predictions: Validated private labels and aligned arm predictions.
        medication_count_aggregation: Weight patients equally, or visits
            equally, for ``mean_medications`` only.

    Returns:
        Arm names mapped to aggregate scores only, with no row IDs, labels,
        predictions or free-text provenance.

    Examples:
        >>> batch = MedicationPredictions(
        ...     medication_codes=["A", "B"], ddi_medication_codes=["A", "B"],
        ...     patient_ids=["p"], visit_ids=["v"], y_true=[[1, 0]],
        ...     probabilities={"refined": [[0.8, 0.1]]},
        ...     ddi_adj=[[0, 1], [1, 0]], seed=42,
        ... )
        >>> score_medication_predictions(batch)["refined"]["jaccard"]
        1.0
    """
    if not isinstance(predictions, MedicationPredictions):
        raise TypeError("predictions must be MedicationPredictions")
    if medication_count_aggregation not in ("patient", "visit"):
        raise ValueError("medication_count_aggregation must be 'patient' or 'visit'")
    _, patient_indices = np.unique(predictions.patient_ids, return_inverse=True)
    visit_counts = np.bincount(patient_indices)

    def patient_mean(values):
        totals = np.bincount(patient_indices, weights=values)
        return float(np.mean(totals / visit_counts))

    truth = predictions.y_true.astype(bool)
    positive_counts = truth.sum(axis=1)
    adjacency = predictions.ddi_adj.astype(bool)
    interactions = adjacency | adjacency.T
    scores = {}
    for arm, probabilities in predictions.probabilities.items():
        selected = probabilities >= predictions.threshold
        counts = selected.sum(axis=1)
        hits = (truth & selected).sum(axis=1)
        unions = positive_counts + counts - hits
        f1_denominators = positive_counts + counts
        jaccard = np.divide(hits, unions, out=np.zeros(len(hits)), where=unions > 0)
        f1 = np.divide(
            2 * hits,
            f1_denominators,
            out=np.zeros(len(hits)),
            where=f1_denominators > 0,
        )
        average_precision = np.zeros(len(truth))
        # Avoid sklearn's all-negative warning; the reference uses AP zero.
        for index in np.flatnonzero(positive_counts):
            average_precision[index] = average_precision_score(
                truth[index], probabilities[index]
            )
        interacting_pairs = 0
        for row in selected:
            indices = np.flatnonzero(row)
            interacting_pairs += int(
                np.triu(interactions[np.ix_(indices, indices)], k=1).sum()
            )
        total_pairs = int(np.sum(counts * (counts - 1) // 2))
        scores[arm] = {
            "jaccard": patient_mean(jaccard),
            "f1": patient_mean(f1),
            "pr_auc": patient_mean(average_precision),
            "ddi_rate": interacting_pairs / total_pairs if total_pairs else 0.0,
            "mean_medications": patient_mean(counts)
            if medication_count_aggregation == "patient"
            else float(np.mean(counts)),
        }
    return scores


def paired_patient_bootstrap(
    predictions: MedicationPredictions,
    *,
    arm: str = "giantmed",
    baseline: str = "gru",
    replicates: int = 1000,
    seed: int = 0,
    include_arms: bool = False,
) -> dict:
    """Paired patient-cluster percentile intervals for arm-minus-baseline gaps.

    Reuses the same sampled patients for both arms. Visits are averaged within
    patient for Jaccard, F1, average precision and medication counts; the DDI
    pair numerator and denominator are pooled over the sampled visits. These
    intervals measure held-out patient sampling within one fitted model, not
    uncertainty across retraining seeds or folds.

    Set ``include_arms`` to also return intervals for each arm separately.

    Examples:
        >>> batch = MedicationPredictions(
        ...     medication_codes=["A", "B"], ddi_medication_codes=["A", "B"],
        ...     patient_ids=["p"], visit_ids=["v"], y_true=[[1, 0]],
        ...     probabilities={"giantmed": [[0.8, 0.1]], "gru": [[0.2, 0.9]]},
        ...     ddi_adj=[[0, 0], [0, 0]], seed=42,
        ... )
        >>> paired_patient_bootstrap(batch, replicates=2)["jaccard"]["low"]
        1.0
    """
    if not isinstance(predictions, MedicationPredictions):
        raise TypeError("predictions must be MedicationPredictions")
    if (
        arm not in predictions.probabilities
        or baseline not in predictions.probabilities
    ):
        raise ValueError("both comparison arms must exist")
    if (
        isinstance(replicates, bool)
        or not isinstance(replicates, int)
        or replicates < 2
    ):
        raise ValueError("replicates must be an integer of at least two")
    patients, inverse = np.unique(predictions.patient_ids, return_inverse=True)
    n_patients = len(patients)
    counts_per_patient = np.bincount(inverse)
    truth = predictions.y_true.astype(bool)
    positives = truth.sum(axis=1)
    interactions = predictions.ddi_adj.astype(bool) | predictions.ddi_adj.astype(bool).T
    components = {}
    for name in (arm, baseline):
        probability = predictions.probabilities[name]
        selected = probability >= predictions.threshold
        counts = selected.sum(axis=1)
        hits = (truth & selected).sum(axis=1)
        union = positives + counts - hits
        total = positives + counts
        ap = np.zeros(len(truth))
        for index in np.flatnonzero(positives):
            ap[index] = average_precision_score(truth[index], probability[index])
        metrics = {
            "jaccard": np.divide(hits, union, out=np.zeros(len(hits)), where=union > 0),
            "f1": np.divide(2 * hits, total, out=np.zeros(len(hits)), where=total > 0),
            "pr_auc": ap,
            "mean_medications": counts,
        }
        grouped = {
            key: np.bincount(inverse, weights=values, minlength=n_patients)
            / counts_per_patient
            for key, values in metrics.items()
        }
        row_pairs = counts * (counts - 1) // 2
        row_ddi = np.array(
            [
                np.triu(interactions[np.ix_(ids, ids)], k=1).sum()
                for ids in (np.flatnonzero(row) for row in selected)
            ]
        )
        grouped["pair_count"] = np.bincount(
            inverse, weights=row_pairs, minlength=n_patients
        )
        grouped["ddi_count"] = np.bincount(
            inverse, weights=row_ddi, minlength=n_patients
        )
        components[name] = grouped
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_patients, size=(replicates, n_patients))
    diffs = {}
    arm_intervals = {name: {} for name in (arm, baseline)}
    for key in ("jaccard", "f1", "pr_auc", "mean_medications", "ddi_rate"):
        samples = []
        for name in (arm, baseline):
            group = components[name]
            if key == "ddi_rate":
                numerator = group["ddi_count"][draws].sum(axis=1)
                denominator = group["pair_count"][draws].sum(axis=1)
                value = np.divide(
                    numerator,
                    denominator,
                    out=np.zeros(replicates),
                    where=denominator > 0,
                )
            else:
                value = group[key][draws].mean(axis=1)
            samples.append(value)
        low, high = np.quantile(samples[0] - samples[1], [0.025, 0.975])
        diffs[key] = {"low": float(low), "high": float(high)}
        for name, values in zip((arm, baseline), samples):
            low, high = np.quantile(values, [0.025, 0.975])
            arm_intervals[name][key] = {"low": float(low), "high": float(high)}
    return {"gap": diffs, "arms": arm_intervals} if include_arms else diffs
