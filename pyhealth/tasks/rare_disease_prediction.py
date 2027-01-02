"""Rare-disease prediction tasks and common/rare evaluation utilities for UDC.

Implements the common/rare code partition (``eta = 20%``) and multi-cohort
diagnosis prediction and medication recommendation tasks across MIMIC-III,
MIMIC-IV, and eICU following UDC (WWW 2025).

Paper:
    Chuang Zhao, Hui Tang, Jiheng Zhang, Xiaomeng Li. "Unveiling Discrete
    Clues: Superior Healthcare Predictions for Rare Diseases." The Web
    Conference (WWW 2025). https://arxiv.org/abs/2501.16373
    Official reference code: https://github.com/Data-Designer/UDCHealth
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, ClassVar

import numpy as np
from sklearn import metrics as sklearn_metrics

from pyhealth.data import Patient
from pyhealth.tasks.base_task import BaseTask
from pyhealth.tasks.drug_recommendation import (
    DrugRecommendationEICU,
    DrugRecommendationMIMIC3,
    DrugRecommendationMIMIC4,
    _eicu_stay_order,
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
    vocab: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Partitions target medical codes into rare (bottom ``eta``) and common sets.

    Following UDC (WWW 2025), codes are sorted in ascending order of training
    frequency and the least frequent ``eta`` fraction (default ``20%``) forms
    the rare-disease set while the remaining codes form the common set. When
    ``vocab`` is provided, vocabulary codes with zero training occurrences are
    initialized with count ``0`` so unseen codes fall into the rare set rather
    than being omitted and treated as common.

    Args:
        samples: Iterable of sample dictionaries containing ``label_key``.
        label_key: Sample field storing multi-label target codes.
        eta: Fraction of least-frequent codes designated as rare (in ``(0, 1)``).
        vocab: Optional full label vocabulary to include unseen codes with
            count ``0``.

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
    if vocab is not None:
        special = {"<pad>", "<unk>", "<none>"}
        for code in vocab:
            c = str(code)
            if c not in special:
                counts.setdefault(c, 0)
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

    n_rare = max(1, round(len(sorted_codes) * eta))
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
    y_true: np.ndarray,
    y_prob: np.ndarray,
    k: int,
    subset_mask: np.ndarray | None = None,
) -> tuple[float, float]:
    """Computes sample-averaged Acc@K (recall@K) and UDC Pres@K.

    Note:
        Top-K predictions are always ranked over the full label set so
        rare/common subset metrics do not saturate at 1.0 when a subset has
        ``K`` or fewer codes. Matches the official UDC evaluation script by
        normalizing Pres@K by ``min(|Y_i|, K)`` rather than ``K``, so samples
        with fewer than ``K`` ground-truth codes can still achieve 1.0
        precision when all true codes appear in the full-vocabulary top-K
        predictions.
    """
    n_samples, n_classes = y_true.shape
    k_eff = max(1, min(k, n_classes))
    accs: list[float] = []
    press: list[float] = []
    for i in range(n_samples):
        if subset_mask is None:
            true_idx = np.flatnonzero(y_true[i] > 0)
        else:
            true_idx = np.flatnonzero((y_true[i] > 0) & subset_mask)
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

    For rare and common subsets, Acc@K and Pres@K rank predictions over the
    full label vocabulary and evaluate hits on the subset's ground-truth codes
    so small subsets (``|subset| <= K``) do not trivially score 1.0.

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

    def _subset_scores(mask: np.ndarray | None, prefix: str) -> None:
        yt = y_true_arr if mask is None else y_true_arr[:, mask]
        yp = y_prob_arr if mask is None else y_prob_arr[:, mask]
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
            acc_k, pres_k = _topk_acc_and_pres(
                y_true_arr, y_prob_arr, k, subset_mask=mask
            )
            results[f"{prefix}acc@{k}"] = acc_k
            results[f"{prefix}pres@{k}"] = pres_k

    _subset_scores(None, prefix="")
    if rare_mask is not None:
        rm = np.asarray(rare_mask, dtype=bool)
        if rm.any():
            _subset_scores(rm, prefix="rare_")
        cm = ~rm
        if cm.any():
            _subset_scores(cm, prefix="common_")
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


def _build_cumulative_visit_samples(
    patient_id: str,
    visits_data: Sequence[tuple[str, list[str], list[str], list[str]]],
) -> list[dict[str, Any]]:
    """Builds cumulative multi-modal next-visit diagnosis samples from visit tuples."""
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
                "patient_id": patient_id,
                "visit_id": visit_id,
                "conditions": list(hist_conds),
                "procedures": list(hist_procs) or ["<none>"],
                "drugs": list(hist_drugs) or ["<none>"],
                "labels": list(next_conds),
            }
        )
    return samples


class _RareDiseaseSplitMixin:
    """Shared ``eta`` rare/common partitioning and evaluation protocol for UDC tasks."""

    default_label_key: ClassVar[str] = "labels"
    eta: float

    def _validate_eta(self, eta: float) -> float:
        if not (0.0 < float(eta) < 1.0):
            raise ValueError(f"eta must be in (0, 1), got {eta}.")
        return float(eta)

    def partition_codes(
        self,
        samples: Iterable[dict[str, Any]],
        label_key: str | None = None,
        vocab: Iterable[str] | None = None,
    ) -> dict[str, Any]:
        """Partitions ``samples`` into rare (bottom ``self.eta``) and common code sets."""
        return split_common_rare_codes(
            samples,
            label_key=label_key or self.default_label_key,
            eta=self.eta,
            vocab=vocab,
        )

    def evaluate_rare_common(
        self,
        y_true: np.ndarray,
        y_prob: np.ndarray,
        train_samples: Iterable[dict[str, Any]],
        label_vocab: Mapping[str, int],
        k_values: Sequence[int] = (10, 20),
        label_key: str | None = None,
    ) -> dict[str, float]:
        """Computes overall, rare, and common metrics using ``self.eta`` on ``train_samples``.

        Includes every code in ``label_vocab`` (with count ``0`` if unseen in
        ``train_samples``) so zero-frequency vocabulary codes are assigned to
        the rare set rather than defaulting to common.
        """
        split = self.partition_codes(
            train_samples,
            label_key=label_key,
            vocab=label_vocab.keys(),
        )
        rare_mask = np.zeros(len(label_vocab), dtype=bool)
        for code, idx in label_vocab.items():
            if code in split["rare_codes"]:
                rare_mask[idx] = True
        return compute_rare_disease_metrics(
            y_true, y_prob, rare_mask=rare_mask, k_values=k_values
        )


class RareDiseaseDiagnosisMIMIC3(_RareDiseaseSplitMixin, BaseTask):
    """Next-visit rare-disease diagnosis prediction on MIMIC-III (UDC, WWW 2025).

    Uses flat cumulative ``"sequence"`` histories aggregating diagnoses,
    procedures, and prescriptions across prior visits to predict the next
    admission's diagnosis set, paired with ``eta`` rare/common partitioning via
    :meth:`partition_codes`. Because each modality is emitted as a flat
    ``"sequence"`` rather than a nested visit-by-visit tensor, :class:`UDC`
    encodes the history as a single visit without visit-level temporal
    recurrence.

    Examples:
        >>> task = RareDiseaseDiagnosisMIMIC3(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDiagnosisMIMIC3"
    default_label_key: ClassVar[str] = "labels"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)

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

        return _build_cumulative_visit_samples(patient.patient_id, visits_data)


class RareDiseaseDiagnosisMIMIC4(_RareDiseaseSplitMixin, BaseTask):
    """Next-visit rare-disease diagnosis prediction on MIMIC-IV (UDC, WWW 2025).

    Emits flat cumulative ``"sequence"`` histories per modality (which
    :class:`UDC` encodes as a single visit without visit-level temporal
    recurrence).

    Args:
        eta: Fraction of least-frequent training codes treated as rare.
        icd_version: Optional ICD coding version filter (``9`` or ``10``) to
            avoid mixing ICD-9 and ICD-10 codes; ``None`` keeps all versions.

    Examples:
        >>> task = RareDiseaseDiagnosisMIMIC4(eta=0.20, icd_version=10)
        >>> (task.eta, task.icd_version)
        (0.2, 10)
    """

    task_name: str = "RareDiseaseDiagnosisMIMIC4"
    default_label_key: ClassVar[str] = "labels"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(
        self,
        eta: float = 0.20,
        icd_version: int | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)
        self.icd_version = icd_version

    def _filter_icd(self, events: Iterable[Any]) -> list[Any]:
        if self.icd_version is None:
            return list(events)
        target = str(self.icd_version)
        return [
            ev
            for ev in events
            if getattr(ev, "icd_version", None) is None
            or str(getattr(ev, "icd_version", "")).strip() == target
        ]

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
                self._filter_icd(
                    patient.get_events(
                        event_type="diagnoses_icd", filters=[("hadm_id", "==", hadm_id)]
                    )
                ),
                "icd_code",
            )
            procs = _nonempty_codes(
                self._filter_icd(
                    patient.get_events(
                        event_type="procedures_icd", filters=[("hadm_id", "==", hadm_id)]
                    )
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

        return _build_cumulative_visit_samples(patient.patient_id, visits_data)


_EICU_ICD9_RE = re.compile(
    r"^(?:\d{3}(?:\.\d{1,2})?|V\d{2}(?:\.\d{1,2})?|E\d{3}(?:\.\d)?)$",
    re.IGNORECASE,
)


def _split_eicu_icd_codes(events: Iterable[Any], attr: str = "icd9code") -> list[str]:
    """Splits comma-separated eICU diagnosis ``icd9code`` cells into single codes.

    In eICU-CRD, ``diagnosis.icd9code`` frequently stores paired ICD-9 and ICD-10
    translations (for example ``"038.9, A41.9"``) or multiple comma-separated
    codes. When a cell contains both ICD-9 and non-ICD-9 tokens, ICD-9 tokens are
    retained so translated pairs are not double-counted; otherwise all distinct
    non-empty tokens in the cell are preserved.
    """
    codes: list[str] = []
    for ev in events:
        val = getattr(ev, attr, None)
        if val is None:
            continue
        raw_tokens = [
            tok.strip()
            for tok in str(val).split(",")
            if tok.strip() and tok.strip().lower() not in {"nan", "none"}
        ]
        if not raw_tokens:
            continue
        icd9_tokens = [tok for tok in raw_tokens if _EICU_ICD9_RE.fullmatch(tok)]
        chosen = icd9_tokens if icd9_tokens else raw_tokens
        for tok in chosen:
            if tok not in codes:
                codes.append(tok)
    return codes


class RareDiseaseDiagnosisEICU(_RareDiseaseSplitMixin, BaseTask):
    """Next-stay rare-disease diagnosis prediction on eICU (UDC, WWW 2025).

    Sorts ICU stays chronologically via ``_eicu_stay_order`` and emits flat
    cumulative ``"sequence"`` histories per modality (which :class:`UDC`
    encodes as a single visit without visit-level temporal recurrence).

    Examples:
        >>> task = RareDiseaseDiagnosisEICU(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDiagnosisEICU"
    default_label_key: ClassVar[str] = "labels"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"labels": "multilabel"}

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        stays = patient.get_events(event_type="patient")
        if len(stays) < 2:
            return []

        stays = sorted(stays, key=_eicu_stay_order)

        visits_data: list[tuple[str, list[str], list[str], list[str]]] = []
        for stay in stays:
            stay_id = getattr(stay, "patientunitstayid", None)
            if stay_id is None:
                continue
            conds = _split_eicu_icd_codes(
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

        return _build_cumulative_visit_samples(patient.patient_id, visits_data)


class RareDiseaseDrugRecommendationMIMIC3(
    _RareDiseaseSplitMixin, DrugRecommendationMIMIC3
):
    """Rare-disease medication recommendation on MIMIC-III with ``eta = 20%`` split.

    Subclasses :class:`~pyhealth.tasks.DrugRecommendationMIMIC3` to reuse
    canonical MIMIC-III medication cohort construction while binding UDC's
    ``eta`` rare/common partitioning (:meth:`partition_codes`) and stratified
    evaluation (:meth:`evaluate_rare_common`).

    Examples:
        >>> task = RareDiseaseDrugRecommendationMIMIC3(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationMIMIC3"
    default_label_key: ClassVar[str] = "drugs"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)


class RareDiseaseDrugRecommendationMIMIC4(
    _RareDiseaseSplitMixin, DrugRecommendationMIMIC4
):
    """Rare-disease medication recommendation on MIMIC-IV with ``eta = 20%`` split.

    Subclasses :class:`~pyhealth.tasks.DrugRecommendationMIMIC4` with UDC's
    ``eta`` rare/common partitioning and stratified evaluation protocol.

    Examples:
        >>> task = RareDiseaseDrugRecommendationMIMIC4(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationMIMIC4"
    default_label_key: ClassVar[str] = "drugs"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)


class RareDiseaseDrugRecommendationEICU(
    _RareDiseaseSplitMixin, DrugRecommendationEICU
):
    """Rare-disease medication recommendation on eICU with ``eta = 20%`` split.

    Subclasses :class:`~pyhealth.tasks.DrugRecommendationEICU` with UDC's
    ``eta`` rare/common partitioning and stratified evaluation protocol.

    Examples:
        >>> task = RareDiseaseDrugRecommendationEICU(eta=0.20)
        >>> task.eta
        0.2
    """

    task_name: str = "RareDiseaseDrugRecommendationEICU"
    default_label_key: ClassVar[str] = "drugs"

    def __init__(self, eta: float = 0.20, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.eta = self._validate_eta(eta)
