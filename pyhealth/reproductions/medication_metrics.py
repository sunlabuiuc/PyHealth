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
