"""Rare-disease prediction tasks and common/rare evaluation utilities for UDC.

Implements the common/rare code partition (``eta = 20%``) and multi-cohort
diagnosis prediction and medication recommendation tasks across MIMIC-III,
MIMIC-IV, and eICU following UDC (WWW 2025).

Paper:
    "Unveiling Discrete Clues: A Disentangled Representation Learning
    Framework for Rare Disease Prediction" (WWW 2025).
    Official reference code: https://github.com/Data-Designer/UDCHealth
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any, ClassVar

import numpy as np
from sklearn import metrics as sklearn_metrics

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask
from pyhealth.tasks.drug_recommendation import (
    DrugRecommendationEICU,
    DrugRecommendationMIMIC3,
    DrugRecommendationMIMIC4,
)

__all__ = [
    "RareDiseaseDiagnosisEICU",
    "RareDiseaseDiagnosisMIMIC3",
    "RareDiseaseDiagnosisMIMIC4",
    "RareDiseaseDrugRecommendationEICU",
    "RareDiseaseDrugRecommendationMIMIC3",
    "RareDiseaseDrugRecommendationMIMIC4",
    "compute_rare_disease_metrics",
    "split_common_rare_codes",
]


def split_common_rare_codes(
    samples: Iterable[dict[str, Any]],
    label_key: str = "labels",
    eta: float = 0.20,
) -> dict[str, Any]:
    """Partitions target medical codes into rare (bottom ``eta``) and common sets.

    Following UDC (WWW 2025), codes are sorted in ascending order of training
    frequency and the least frequent ``eta`` fraction (default ``20%``) forms
    the rare-disease set while the remaining codes form the common set.

    Args:
        samples: Iterable of sample dictionaries containing ``label_key``.
        label_key: Sample field storing multi-label target codes.
        eta: Fraction of least-frequent codes designated as rare (in ``(0, 1)``).

    Returns:
        Dictionary with keys ``"rare_codes"`` (set of rare codes),
        ``"common_codes"`` (set of common codes), ``"counts"`` (frequency dict),
        and ``"eta"``.

    Examples:
        >>> samples = [
        ...     {"labels": ["A", "B"]},
        ...     {"labels": ["A", "C"]},
        ...     {"labels": ["A", "B", "D"]},
        ...     {"labels": ["A", "B", "C", "E"]},
        ... ]
        >>> split = split_common_rare_codes(samples, eta=0.20)
        >>> len(split["rare_codes"])
        1
    """
    if not (0.0 < eta < 1.0):
        raise ValueError(f"eta must be in (0, 1), got {eta}.")

    counts: Counter[str] = Counter()
    for sample in samples:
        raw = sample.get(label_key, [])
        if isinstance(raw, str):
            counts[raw] += 1
        else:
            for code in raw:
                counts[str(code)] += 1

    sorted_codes = [code for code, _ in sorted(counts.items(), key=lambda kv: (kv[1], kv[0]))]
    if not sorted_codes:
        return {"rare_codes": set(), "common_codes": set(), "counts": {}, "eta": eta}

    n_rare = max(1, int(round(len(sorted_codes) * eta)))
    if n_rare >= len(sorted_codes) and len(sorted_codes) > 1:
        n_rare = len(sorted_codes) - 1
    rare_codes = set(sorted_codes[:n_rare])
    common_codes = set(sorted_codes[n_rare:])
    return {
        "rare_codes": rare_codes,
        "common_codes": common_codes,
        "counts": dict(counts),
        "eta": eta,
    }


def _topk_acc_and_pres(
    y_true: np.ndarray, y_prob: np.ndarray, k: int
) -> tuple[float, float]:
    """Computes sample-averaged Acc@K (recall@K) and Pres@K (precision@K)."""
    n_samples, n_classes = y_true.shape
    k_eff = max(1, min(k, n_classes))
    accs: list[float] = []
    press: list[float] = []
    for i in range(n_samples):
        true_idx = np.flatnonzero(y_true[i] > 0)
        if true_idx.size == 0:
            continue
        top_idx = np.argpartition(y_prob[i], -k_eff)[-k_eff:]
        hits = int(np.isin(true_idx, top_idx, assume_unique=True).sum())
        accs.append(hits / float(true_idx.size))
        press.append(hits / float(min(true_idx.size, k_eff)))
    return (
        float(np.mean(accs)) if accs else 0.0,
        float(np.mean(press)) if press else 0.0,
    )


def compute_rare_disease_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    rare_mask: np.ndarray | None = None,
    k_values: Sequence[int] = (10, 20),
) -> dict[str, float]:
    """Computes Acc@K, Pres@K, AUPRC, and AUROC overall and on rare/common splits.

    Args:
        y_true: Binary ground-truth matrix of shape ``[N, C]``.
        y_prob: Predicted probability matrix of shape ``[N, C]``.
        rare_mask: Optional boolean mask of shape ``[C]`` marking rare codes.
        k_values: Top-K cutoffs for Acc@K and Pres@K.

    Returns:
        Dictionary of scalar evaluation metrics.

    Examples:
        >>> import numpy as np
        >>> y = np.array([[1, 0, 1, 0], [0, 1, 0, 1]])
        >>> p = np.array([[0.9, 0.1, 0.8, 0.2], [0.2, 0.85, 0.1, 0.7]])
        >>> m = compute_rare_disease_metrics(y, p, k_values=(2,))
        >>> round(m["acc@2"], 2)
        1.0
    """
    y_true_arr = np.asarray(y_true, dtype=np.float32)
    y_prob_arr = np.asarray(y_prob, dtype=np.float32)
    results: dict[str, float] = {}

    def _subset_scores(yt: np.ndarray, yp: np.ndarray, prefix: str) -> None:
        valid_rows = (yt.sum(axis=1) > 0) & (yt.sum(axis=1) < yt.shape[1])
        if valid_rows.any():
            results[f"{prefix}auprc"] = float(
                sklearn_metrics.average_precision_score(
                    yt[valid_rows], yp[valid_rows], average="samples"
                )
            )
            results[f"{prefix}auroc"] = float(
                sklearn_metrics.roc_auc_score(
                    yt[valid_rows], yp[valid_rows], average="samples"
                )
            )
        else:
            results[f"{prefix}auprc"] = 0.0
            results[f"{prefix}auroc"] = 0.0
        for k in k_values:
            acc_k, pres_k = _topk_acc_and_pres(yt, yp, k)
            results[f"{prefix}acc@{k}"] = acc_k
            results[f"{prefix}pres@{k}"] = pres_k

    _subset_scores(y_true_arr, y_prob_arr, prefix="")
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.any():
            _subset_scores(y_true_arr[:, rm], y_prob_arr[:, rm], prefix="rare_")
        cm = ~rm
        if cm.any():
            _subset_scores(y_true_arr[:, cm], y_prob_arr[:, cm], prefix="common_")
    return results


def _nonempty_codes(events: Iterable[Any], attr: str) -> list[str]:
    """Extracts deduplicated non-empty string codes from PyHealth events."""
    out: list[str] = []
    seen: set[str] = set()
    for ev in events:
        val = getattr(ev, attr, None)
        if val is None:
            continue
        code = str(val).strip()
        if code and code.lower() not in {"nan", "none", "<na>"} and code not in seen:
            seen.add(code)
            out.append(code)
    return out


class RareDiseaseDiagnosisMIMIC3(BaseTask):
    """Next-visit rare-disease diagnosis prediction on MIMIC-III (UDC, WWW 2025).

    Uses historical visits' diagnoses, procedures, and prescriptions to predict
    the next admission's diagnosis set, paired with ``eta = 0.20`` rare/common
    partitioning via :func:`split_common_rare_codes`.

    Examples:
        >>> task = RareDiseaseDiagnosisMIMIC3(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDiagnosisMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        admissions = patient.get_events(event_type="admissions")
        if len(admissions) < 2:
            return []

        visits_data: list[tuple[str, list[str], list[str], list[str]]] = []
        for adm in admissions:
            hadm_id = getattr(adm, "hadm_id", None)
            if hadm_id is None:
                continue
            conds = _nonempty_codes(
                patient.get_events(
                    event_type="diagnoses_icd", filters=[("hadm_id", "==", hadm_id)]
                ),
                "icd9_code",
            )
            procs = _nonempty_codes(
                patient.get_events(
                    event_type="procedures_icd", filters=[("hadm_id", "==", hadm_id)]
                ),
                "icd9_code",
            )
            drugs = _nonempty_codes(
                patient.get_events(
                    event_type="prescriptions", filters=[("hadm_id", "==", hadm_id)]
                ),
                "ndc",
            )
            if conds:
                visits_data.append((str(hadm_id), conds, procs, drugs))

        samples: list[dict[str, Any]] = []
        hist_conds: list[str] = []
        hist_procs: list[str] = []
        hist_drugs: list[str] = []
        for idx in range(len(visits_data) - 1):
            visit_id, conds, procs, drugs = visits_data[idx]
            next_conds = visits_data[idx + 1][1]
            hist_conds.extend(conds)
            hist_procs.extend(procs)
            hist_drugs.extend(drugs)
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": visit_id,
                    "conditions": list(hist_conds),
                    "procedures": list(hist_procs) or ["<none>"],
                    "drugs": list(hist_drugs) or ["<none>"],
                    "labels": list(next_conds),
                }
            )
        return samples


class RareDiseaseDiagnosisMIMIC4(BaseTask):
    """Next-visit rare-disease diagnosis prediction on MIMIC-IV (UDC, WWW 2025).

    Examples:
        >>> task = RareDiseaseDiagnosisMIMIC4(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDiagnosisMIMIC4"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        admissions = patient.get_events(event_type="admissions")
        if len(admissions) < 2:
            return []

        visits_data: list[tuple[str, list[str], list[str], list[str]]] = []
        for adm in admissions:
            hadm_id = getattr(adm, "hadm_id", None)
            if hadm_id is None:
                continue
            conds = _nonempty_codes(
                patient.get_events(
                    event_type="diagnoses_icd", filters=[("hadm_id", "==", hadm_id)]
                ),
                "icd_code",
            )
            procs = _nonempty_codes(
                patient.get_events(
                    event_type="procedures_icd", filters=[("hadm_id", "==", hadm_id)]
                ),
                "icd_code",
            )
            drugs = _nonempty_codes(
                patient.get_events(
                    event_type="prescriptions", filters=[("hadm_id", "==", hadm_id)]
                ),
                "ndc",
            )
            if conds:
                visits_data.append((str(hadm_id), conds, procs, drugs))

        samples: list[dict[str, Any]] = []
        hist_conds: list[str] = []
        hist_procs: list[str] = []
        hist_drugs: list[str] = []
        for idx in range(len(visits_data) - 1):
            visit_id, conds, procs, drugs = visits_data[idx]
            next_conds = visits_data[idx + 1][1]
            hist_conds.extend(conds)
            hist_procs.extend(procs)
            hist_drugs.extend(drugs)
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": visit_id,
                    "conditions": list(hist_conds),
                    "procedures": list(hist_procs) or ["<none>"],
                    "drugs": list(hist_drugs) or ["<none>"],
                    "labels": list(next_conds),
                }
            )
        return samples


class RareDiseaseDiagnosisEICU(BaseTask):
    """Next-stay rare-disease diagnosis prediction on eICU (UDC, WWW 2025).

    Examples:
        >>> task = RareDiseaseDiagnosisEICU(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDiagnosisEICU"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        stays = patient.get_events(event_type="patient")
        if len(stays) < 2:
            return []

        visits_data: list[tuple[str, list[str], list[str], list[str]]] = []
        for stay in stays:
            stay_id = getattr(stay, "patientunitstayid", None)
            if stay_id is None:
                continue
            conds = _nonempty_codes(
                patient.get_events(
                    event_type="diagnosis",
                    filters=[("patientunitstayid", "==", stay_id)],
                ),
                "icd9code",
            )
            procs = _nonempty_codes(
                patient.get_events(
                    event_type="treatment",
                    filters=[("patientunitstayid", "==", stay_id)],
                ),
                "treatmentstring",
            )
            drugs = _nonempty_codes(
                patient.get_events(
                    event_type="medication",
                    filters=[("patientunitstayid", "==", stay_id)],
                ),
                "drugname",
            )
            if conds:
                visits_data.append((str(stay_id), conds, procs, drugs))

        samples: list[dict[str, Any]] = []
        hist_conds: list[str] = []
        hist_procs: list[str] = []
        hist_drugs: list[str] = []
        for idx in range(len(visits_data) - 1):
            visit_id, conds, procs, drugs = visits_data[idx]
            next_conds = visits_data[idx + 1][1]
            hist_conds.extend(conds)
            hist_procs.extend(procs)
            hist_drugs.extend(drugs)
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": visit_id,
                    "conditions": list(hist_conds),
                    "procedures": list(hist_procs) or ["<none>"],
                    "drugs": list(hist_drugs) or ["<none>"],
                    "labels": list(next_conds),
                }
            )
        return samples


class RareDiseaseDrugRecommendationMIMIC3(DrugRecommendationMIMIC3):
    """Rare-disease medication recommendation on MIMIC-III with ``eta = 20%`` split.

    Examples:
        >>> task = RareDiseaseDrugRecommendationMIMIC3(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationMIMIC3"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta


class RareDiseaseDrugRecommendationMIMIC4(DrugRecommendationMIMIC4):
    """Rare-disease medication recommendation on MIMIC-IV with ``eta = 20%`` split.

    Examples:
        >>> task = RareDiseaseDrugRecommendationMIMIC4(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationMIMIC4"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta


class RareDiseaseDrugRecommendationEICU(DrugRecommendationEICU):
    """Rare-disease medication recommendation on eICU with ``eta = 20%`` split.

    Examples:
        >>> task = RareDiseaseDrugRecommendationEICU(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationEICU"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = eta
