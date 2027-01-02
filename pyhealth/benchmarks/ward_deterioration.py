"""RQ6 general-ward deterioration benchmark: NEWS2 & MEWS vs. learned models (BTY-114).

Implements the RQ6 protocol (:doc:`/research/rq6_clinical_scores`) for general-ward
clinical deterioration (any ward-to-ICU transfer or in-hospital death within 24 h)
on MIMIC-IV (:class:`~pyhealth.tasks.WardDeteriorationMIMIC4`).

Compares two validated bedside early warning scores — NEWS2 (Royal College of
Physicians, 2017; supporting both SpO2 Scale 1 and hypercapnic Scale 2) and
MEWS (Subbe et al., 2001) — against logistic regression, histogram gradient
boosting (:class:`~pyhealth.benchmarks.TabularHistGBM`), and MLP models on
identical :class:`~pyhealth.datasets.PatientSplit` partitions and seeds.

Citations:
    - Royal College of Physicians. (2017). *National Early Warning Score
      (NEWS) 2: Standardising the assessment of acute-illness severity in the
      NHS*. London: RCP.
    - Subbe, C. P., Kruger, M., Rutherford, P., & Gemmel, L. (2001).
      Validation of a modified Early Warning Score in medical admissions.
      *QJM*, 94(10), 521-526. https://doi.org/10.1093/qjmed/94.10.521
    - Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: a novel
      method for evaluating prediction models. *Medical Decision Making*,
      26(6), 565-574. https://doi.org/10.1177/0272989X06295361
"""

from __future__ import annotations

import gc
import inspect
import logging
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, override

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from torch import nn

from ..datasets import PatientSplit, SampleDataset, get_dataloader
from ..metrics.binary import binary_metrics_fn
from ..metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff
from ..metrics.clinical import (
    MIN_CELL,
    alert_rate_metrics,
    calibration_bins,
    net_benefit,
    subgroup_metrics,
)
from ..models.base_model import BaseModel
from ..tasks.ward_deterioration_mimic4 import (
    AVPU_CODE_MAP,
    WardDeteriorationMIMIC4,
    _to_float,
)
from ..trainer import Trainer
from ..utils import set_seed
from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .leakage import check_patient_overlap
from .model import _write_json, summarize
from .pediatric_appendicitis import TabularHistGBM

logger = logging.getLogger(__name__)

WARD_BENCHMARK_SEEDS: tuple[int, ...] = (42, 1337, 2024)
WARD_SPLIT_RATIOS: tuple[float, float, float] = (0.7, 0.1, 0.2)
NEWS2_MAX_SCORE: float = 20.0
MEWS_MAX_SCORE: float = 14.0

#: Published RCP (2017) NEWS2 clinical response cutoffs.
NEWS2_CUTOFFS: tuple[int, ...] = (5, 7)
#: Published Subbe et al. (2001) MEWS clinical escalation cutoffs.
MEWS_CUTOFFS: tuple[int, ...] = (3, 4, 5)
#: Standard alert rates for matched-workload comparison.
WARD_ALERT_RATES: tuple[float, ...] = (0.05, 0.10, 0.20)
#: Clinical decision-curve probability thresholds.
WARD_NET_BENEFIT_THRESHOLDS: tuple[float, ...] = (
    0.02,
    0.05,
    0.10,
    0.15,
    0.20,
    0.30,
)


def _lookup(items: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in items:
            return items[key]
    return None


def _parse_bool_flag(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return False
    fval = _to_float(value)
    if fval is not None:
        return fval >= 0.5
    return str(value).strip().lower() in ("1", "true", "yes", "y", "o2", "oxygen")


def _parse_avpu(value: Any) -> int:
    """Parse AVPU/ACVPU input into integer code 0..4 (default 0 = Alert)."""
    if value is None:
        return 0
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if math.isnan(float(value)):
            return 0
        return int(min(max(round(float(value)), 0), 4))
    text = str(value).strip().lower()
    if text in AVPU_CODE_MAP:
        return AVPU_CODE_MAP[text]
    return 0


def compute_news2_score(items: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the Royal College of Physicians (2017) NEWS2 score.

    Implements the full 7-parameter NEWS2 chart including both SpO2 Scale 1
    (standard) and SpO2 Scale 2 (hypercapnic respiratory failure, target
    88-92%):

    - **Respiration rate (/min)**: ``<=8`` (3), ``9-11`` (1), ``12-20`` (0),
      ``21-24`` (2), ``>=25`` (3).
    - **SpO2 Scale 1 (%)**: ``<=91`` (3), ``92-93`` (2), ``94-95`` (1),
      ``>=96`` (0).
    - **SpO2 Scale 2 (%)**: ``<=83`` (3), ``84-85`` (2), ``86-87`` (1),
      ``88-92`` (0); on room air: ``>=93`` (0); on supplemental O2: ``93-94`` (1),
      ``95-96`` (2), ``>=97`` (3).
    - **Air or oxygen**: supplemental O2 (2), room air (0).
    - **Systolic BP (mmHg)**: ``<=90`` (3), ``91-100`` (2), ``101-110`` (1),
      ``111-219`` (0), ``>=220`` (3).
    - **Pulse (/min)**: ``<=40`` (3), ``41-50`` (1), ``51-90`` (0),
      ``91-110`` (1), ``111-130`` (2), ``>=131`` (3).
    - **Consciousness (ACVPU)**: Alert ``0`` (0); New confusion ``1``, Voice
      ``2``, Pain ``3``, or Unresponsive ``4`` (3).
    - **Temperature (°C)**: ``<=35.0`` (3), ``35.1-36.0`` (1),
      ``36.1-38.0`` (0), ``38.1-39.0`` (1), ``>=39.1`` (2).

    Missing vital parameters contribute ``0`` points (standard EHR imputation
    to normal baseline when unmeasured) and are counted in ``n_observed``.

    Args:
        items: Mapping containing vital signs (``respiratory_rate``, ``spo2``,
            ``supplemental_o2``, ``sbp``, ``heart_rate``, ``temperature_c``,
            ``avpu_level`` or ``avpu``, and optional ``hypercapnic_scale2``).

    Returns:
        Dictionary with ``score`` (int in ``[0, 20]``), ``normalized_score``
        (``score / 20.0``), ``components`` (per-parameter points),
        ``has_red_score`` (any single parameter scored 3),
        ``risk_category`` (``"low"``, ``"low_medium"``, ``"medium"``,
        ``"high"``), ``scale_used`` (``1`` or ``2``), and ``n_observed``.

    Examples:
        >>> res = compute_news2_score({
        ...     "respiratory_rate": 22, "spo2": 93, "supplemental_o2": 1,
        ...     "sbp": 98, "heart_rate": 115, "temperature_c": 38.4,
        ...     "avpu_level": 0,
        ... })
        >>> res["score"]
        11
        >>> res["risk_category"]
        'high'
    """
    rr = _to_float(_lookup(items, "respiratory_rate", "resp", "resprate"))
    spo2 = _to_float(_lookup(items, "spo2", "o2sat"))
    on_o2 = _parse_bool_flag(_lookup(items, "supplemental_o2", "on_oxygen"))
    scale2 = _parse_bool_flag(_lookup(items, "hypercapnic_scale2", "scale2"))
    sbp = _to_float(_lookup(items, "sbp", "systolic_bp"))
    hr = _to_float(_lookup(items, "heart_rate", "hr", "pulse"))
    temp = _to_float(_lookup(items, "temperature_c", "temp", "temperature"))
    avpu_raw = _lookup(items, "avpu_level", "avpu", "consciousness")
    avpu = _parse_avpu(avpu_raw)

    components: dict[str, int] = {}
    n_observed = 0

    # 1. Respiration rate
    if rr is None:
        components["respiratory_rate"] = 0
    else:
        n_observed += 1
        if rr <= 8.0 or rr >= 25.0:
            components["respiratory_rate"] = 3
        elif rr >= 21.0:
            components["respiratory_rate"] = 2
        elif rr <= 11.0:
            components["respiratory_rate"] = 1
        else:
            components["respiratory_rate"] = 0

    # 2. SpO2 (Scale 1 or Scale 2)
    if spo2 is None:
        components["spo2"] = 0
    else:
        n_observed += 1
        if scale2:
            if spo2 <= 83.0:
                components["spo2"] = 3
            elif spo2 <= 85.0:
                components["spo2"] = 2
            elif spo2 <= 87.0:
                components["spo2"] = 1
            elif spo2 <= 92.0 or not on_o2:
                components["spo2"] = 0
            elif spo2 <= 94.0:
                components["spo2"] = 1
            elif spo2 <= 96.0:
                components["spo2"] = 2
            else:
                components["spo2"] = 3
        else:
            if spo2 <= 91.0:
                components["spo2"] = 3
            elif spo2 <= 93.0:
                components["spo2"] = 2
            elif spo2 <= 95.0:
                components["spo2"] = 1
            else:
                components["spo2"] = 0

    # 3. Air or supplemental oxygen
    components["supplemental_o2"] = 2 if on_o2 else 0
    if _lookup(items, "supplemental_o2", "on_oxygen") is not None:
        n_observed += 1

    # 4. Systolic blood pressure
    if sbp is None:
        components["sbp"] = 0
    else:
        n_observed += 1
        if sbp <= 90.0 or sbp >= 220.0:
            components["sbp"] = 3
        elif sbp <= 100.0:
            components["sbp"] = 2
        elif sbp <= 110.0:
            components["sbp"] = 1
        else:
            components["sbp"] = 0

    # 5. Pulse / heart rate
    if hr is None:
        components["heart_rate"] = 0
    else:
        n_observed += 1
        if hr <= 40.0 or hr >= 131.0:
            components["heart_rate"] = 3
        elif hr >= 111.0:
            components["heart_rate"] = 2
        elif hr <= 50.0 or hr >= 91.0:
            components["heart_rate"] = 1
        else:
            components["heart_rate"] = 0

    # 6. Consciousness (ACVPU)
    components["consciousness"] = 3 if avpu >= 1 else 0
    if avpu_raw is not None:
        n_observed += 1

    # 7. Temperature (°C)
    if temp is None:
        components["temperature_c"] = 0
    else:
        n_observed += 1
        if temp <= 35.0:
            components["temperature_c"] = 3
        elif temp >= 39.1:
            components["temperature_c"] = 2
        elif temp <= 36.0 or temp >= 38.1:
            components["temperature_c"] = 1
        else:
            components["temperature_c"] = 0

    total = int(sum(components.values()))
    has_red = any(pts >= 3 for pts in components.values())
    if total >= 7:
        category = "high"
    elif total >= 5:
        category = "medium"
    elif has_red:
        category = "low_medium"
    else:
        category = "low"

    return {
        "score": total,
        "normalized_score": float(total / NEWS2_MAX_SCORE),
        "components": components,
        "has_red_score": has_red,
        "risk_category": category,
        "scale_used": 2 if scale2 else 1,
        "n_observed": n_observed,
    }


def compute_mews_score(items: Mapping[str, Any]) -> dict[str, Any]:
    """Compute the Modified Early Warning Score (Subbe et al., QJM 2001).

    Implements the 5-parameter Subbe et al. (2001) table:

    - **Systolic BP (mmHg)**: ``<=70`` (3), ``71-80`` (2), ``81-100`` (1),
      ``101-199`` (0), ``>=200`` (2).
    - **Heart rate (/min)**: ``<=40`` (2), ``41-50`` (1), ``51-100`` (0),
      ``101-110`` (1), ``111-129`` (2), ``>=130`` (3).
    - **Respiratory rate (/min)**: ``<9`` (2), ``9-14`` (0), ``15-20`` (1),
      ``21-29`` (2), ``>=30`` (3).
    - **Temperature (°C)**: ``<35.0`` (2), ``35.0-38.4`` (0), ``>=38.5`` (2).
    - **AVPU**: Alert ``0`` (0), Reacting to Voice ``2`` (1), Reacting to
      Pain ``3`` (2), Unresponsive ``4`` (3). New confusion ``1`` maps to ``0``
      under classic AVPU unless Voice/Pain/Unresponsive is present.

    Missing vital parameters contribute ``0`` points (standard EHR imputation
    to normal baseline when unmeasured) and are counted in ``n_observed``.

    Args:
        items: Mapping containing vital signs and AVPU level.

    Returns:
        Dictionary with ``score`` (int in ``[0, 14]``), ``normalized_score``
        (``score / 14.0``), ``components``, and ``n_observed``.

    Examples:
        >>> res = compute_mews_score({
        ...     "sbp": 78, "heart_rate": 118, "respiratory_rate": 24,
        ...     "temperature_c": 38.7, "avpu_level": 2,
        ... })
        >>> res["score"]
        9
    """
    sbp = _to_float(_lookup(items, "sbp", "systolic_bp"))
    hr = _to_float(_lookup(items, "heart_rate", "hr", "pulse"))
    rr = _to_float(_lookup(items, "respiratory_rate", "resp", "resprate"))
    temp = _to_float(_lookup(items, "temperature_c", "temp", "temperature"))
    avpu_raw = _lookup(items, "avpu_level", "avpu", "consciousness")
    avpu = _parse_avpu(avpu_raw)

    components: dict[str, int] = {}
    n_observed = 0

    # 1. Systolic BP
    if sbp is None:
        components["sbp"] = 0
    else:
        n_observed += 1
        if sbp <= 70.0:
            components["sbp"] = 3
        elif sbp <= 80.0 or sbp >= 200.0:
            components["sbp"] = 2
        elif sbp <= 100.0:
            components["sbp"] = 1
        else:
            components["sbp"] = 0

    # 2. Heart rate
    if hr is None:
        components["heart_rate"] = 0
    else:
        n_observed += 1
        if hr >= 130.0:
            components["heart_rate"] = 3
        elif hr <= 40.0 or hr >= 111.0:
            components["heart_rate"] = 2
        elif hr <= 50.0 or hr >= 101.0:
            components["heart_rate"] = 1
        else:
            components["heart_rate"] = 0

    # 3. Respiratory rate
    if rr is None:
        components["respiratory_rate"] = 0
    else:
        n_observed += 1
        if rr >= 30.0:
            components["respiratory_rate"] = 3
        elif rr < 9.0 or rr >= 21.0:
            components["respiratory_rate"] = 2
        elif rr >= 15.0:
            components["respiratory_rate"] = 1
        else:
            components["respiratory_rate"] = 0

    # 4. Temperature (°C)
    if temp is None:
        components["temperature_c"] = 0
    else:
        n_observed += 1
        if temp < 35.0 or temp >= 38.5:
            components["temperature_c"] = 2
        else:
            components["temperature_c"] = 0

    # 5. AVPU (A=0, V=1, P=2, U=3; C=1 treated as 0 under classic Subbe AVPU)
    if avpu >= 4:
        components["avpu"] = 3
    elif avpu == 3:
        components["avpu"] = 2
    elif avpu == 2:
        components["avpu"] = 1
    else:
        components["avpu"] = 0
    if avpu_raw is not None:
        n_observed += 1

    total = int(sum(components.values()))
    return {
        "score": total,
        "normalized_score": float(total / MEWS_MAX_SCORE),
        "components": components,
        "n_observed": n_observed,
    }


def _collate_raw_items(raw_items: Any) -> list[dict[str, Any]]:
    if isinstance(raw_items, list):
        return [dict(item) for item in raw_items]
    if isinstance(raw_items, Mapping):
        keys = list(raw_items.keys())
        if not keys:
            return []
        first = raw_items[keys[0]]
        if isinstance(first, (list, tuple)):
            n = len(first)
            return [{k: raw_items[k][i] for k in keys} for i in range(n)]
        if isinstance(first, torch.Tensor) and first.ndim > 0:
            n = int(first.shape[0])
            return [
                {
                    k: raw_items[k][i].item()
                    if isinstance(raw_items[k], torch.Tensor)
                    else raw_items[k][i]
                    for k in keys
                }
                for i in range(n)
            ]
        return [dict(raw_items)]
    raise TypeError(f"Unsupported raw_items batch type: {type(raw_items)!r}")


def _extract_label_vector(batch: Mapping[str, Any], label_key: str) -> torch.Tensor:
    y = batch[label_key]
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y, dtype=torch.float32)
    return y.float().view(-1, 1)


class _EarlyWarningScoreModel(BaseModel):
    """Base rule-based early warning score model compatible with PyHealth's Trainer.

    Supports both uncalibrated raw score probabilities (``score / max_score``)
    and train-only Platt-calibrated probabilities (logistic regression fitted
    on the integer score on the training split only).
    """

    fit_outside_trainer: bool = True
    max_score: float = 20.0
    published_cutoffs: tuple[int, ...] = (5, 7)

    def __init__(
        self,
        dataset: SampleDataset,
        calibrate: bool = False,
        label_key: str | None = None,
    ) -> None:
        super().__init__(dataset=dataset)
        self.calibrate = bool(calibrate)
        self.label_key = label_key or self.label_keys[0]
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)
        self._calibrator: SklearnLogisticRegression | None = None

    def score_item(self, item: Mapping[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _raw_scores(self, raw_items: Sequence[Mapping[str, Any]]) -> np.ndarray:
        return np.array(
            [float(self.score_item(item)["score"]) for item in raw_items],
            dtype=np.float64,
        )

    def fit(self, train_dataset: SampleDataset) -> None:
        """Fit optional train-only Platt calibration on integer clinical scores."""
        if not self.calibrate:
            self._calibrator = None
            return
        raw_items = [sample["raw_items"] for sample in train_dataset]
        y_vals = np.array(
            [
                float(
                    sample[self.label_key].item()
                    if isinstance(sample[self.label_key], torch.Tensor)
                    else sample[self.label_key]
                )
                for sample in train_dataset
            ],
            dtype=np.int64,
        )
        scores = self._raw_scores(raw_items).reshape(-1, 1)
        if len(np.unique(y_vals)) < 2:
            self._calibrator = None
            return
        clf = SklearnLogisticRegression(C=10.0, max_iter=500)
        clf.fit(scores, y_vals)
        self._calibrator = clf

    def predict_proba_from_items(
        self, raw_items: Sequence[Mapping[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray]:
        scores = self._raw_scores(raw_items)
        if self._calibrator is not None:
            probs = self._calibrator.predict_proba(scores.reshape(-1, 1))[:, 1]
        else:
            probs = np.clip(scores / self.max_score, 0.0, 1.0)
        return probs.astype(np.float64), scores

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        items = _collate_raw_items(kwargs["raw_items"])
        probs_np, _ = self.predict_proba_from_items(items)
        device = self._dummy.device
        y_prob = torch.as_tensor(probs_np, dtype=torch.float32, device=device).view(-1, 1)
        out: dict[str, torch.Tensor] = {"y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = _extract_label_vector(kwargs, self.label_key).to(device)
            p_clamped = y_prob.clamp(1e-6, 1.0 - 1e-6)
            loss = -(
                y_true * torch.log(p_clamped)
                + (1.0 - y_true) * torch.log(1.0 - p_clamped)
            ).mean()
            out["y_true"] = y_true
            out["loss"] = loss
        return out


class NEWS2ScoreModel(_EarlyWarningScoreModel):
    """Rule-based NEWS2 (RCP 2017) model for :class:`WardDeteriorationMIMIC4`.

    Args:
        dataset: Sample dataset built by :class:`WardDeteriorationMIMIC4`.
        calibrate: If ``True``, fit train-only Platt calibration mapping raw
            NEWS2 integers to deterioration probabilities.

    Examples:
        >>> NEWS2ScoreModel.published_cutoffs
        (5, 7)
    """

    max_score: float = NEWS2_MAX_SCORE
    published_cutoffs: tuple[int, ...] = NEWS2_CUTOFFS

    def score_item(self, item: Mapping[str, Any]) -> dict[str, Any]:
        return compute_news2_score(item)


class MEWSScoreModel(_EarlyWarningScoreModel):
    """Rule-based MEWS (Subbe et al., 2001) model for :class:`WardDeteriorationMIMIC4`.

    Args:
        dataset: Sample dataset built by :class:`WardDeteriorationMIMIC4`.
        calibrate: If ``True``, fit train-only Platt calibration mapping raw
            MEWS integers to deterioration probabilities.

    Examples:
        >>> MEWSScoreModel.published_cutoffs
        (3, 4, 5)
    """

    max_score: float = MEWS_MAX_SCORE
    published_cutoffs: tuple[int, ...] = MEWS_CUTOFFS

    def score_item(self, item: Mapping[str, Any]) -> dict[str, Any]:
        return compute_mews_score(item)


def cutoff_operating_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    cutoffs: Sequence[float],
    prefix: str = "score>=",
) -> dict[str, dict[str, float]]:
    """Compute sensitivity, specificity, PPV, NPV, and alert rate at published cutoffs.

    Examples:
        >>> import numpy as np
        >>> out = cutoff_operating_metrics(
        ...     np.array([0, 0, 1, 1]), np.array([2.0, 4.0, 5.0, 8.0]), (5,), prefix="NEWS2>="
        ... )
        >>> out["NEWS2>=5"]["sensitivity"], out["NEWS2>=5"]["specificity"]
        (1.0, 1.0)
    """
    y = np.asarray(y_true, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = len(y)
    out: dict[str, dict[str, float]] = {}
    for cutoff in cutoffs:
        pred = (s >= float(cutoff)).astype(np.int64)
        tp = int(((pred == 1) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
        alert = (tp + fp) / n if n > 0 else float("nan")
        label = f"{prefix}{int(cutoff)}" if float(cutoff).is_integer() else f"{prefix}{cutoff}"
        out[label] = {
            "cutoff": float(cutoff),
            "sensitivity": round(float(sens), 4),
            "specificity": round(float(spec), 4),
            "ppv": round(float(ppv), 4),
            "npv": round(float(npv), 4),
            "alert_rate": round(float(alert), 4),
        }
    return out


DEFAULT_WARD_DETERIORATION_MODELS: dict[str, dict[str, Any]] = {
    "news2_raw": {
        "model": NEWS2ScoreModel,
        "model_kwargs": {"calibrate": False},
    },
    "news2_calibrated": {
        "model": NEWS2ScoreModel,
        "model_kwargs": {"calibrate": True},
    },
    "mews_raw": {
        "model": MEWSScoreModel,
        "model_kwargs": {"calibrate": False},
    },
    "mews_calibrated": {
        "model": MEWSScoreModel,
        "model_kwargs": {"calibrate": True},
    },
    "logistic_regression": {
        "model": "pyhealth.models.LogisticRegression",
        "model_kwargs": {},
    },
    "hist_gbm": {
        "model": TabularHistGBM,
        "model_kwargs": {"max_iter": 150, "max_depth": 4, "learning_rate": 0.05},
    },
    "mlp": {
        "model": "pyhealth.models.MLP",
        "model_kwargs": {"hidden_dim": 64, "n_layers": 2},
    },
}


def _predict_model(
    model: BaseModel,
    test_dataset: SampleDataset,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    loader = get_dataloader(test_dataset, batch_size=batch_size, shuffle=False)
    model.eval()
    ys: list[np.ndarray] = []
    ps: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            out = model(**batch)
            y_prob = out["y_prob"].detach().cpu().numpy().ravel()
            y_true = out["y_true"].detach().cpu().numpy().ravel()
            ps.append(y_prob)
            ys.append(y_true)
    return np.concatenate(ys).astype(np.int64), np.concatenate(ps).astype(np.float64)


def _bootstrap_metric_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: Sequence[str],
    metric_name: Literal["roc_auc", "pr_auc"],
    n_resamples: int = 500,
    seed: int = 42,
) -> dict[str, float]:
    res = bootstrap_ci(
        y_true,
        y_prob,
        metric_name,
        groups=np.asarray(patient_ids),
        n_boot=n_resamples,
        seed=seed,
    )
    return {
        "value": round(float(res["estimate"]), 4),
        "ci_low": round(float(res["lower"]), 4),
        "ci_high": round(float(res["upper"]), 4),
    }


def compare_deterioration_models(
    y_true: np.ndarray,
    model_probs: Mapping[str, np.ndarray],
    patient_ids: Sequence[str],
    reference_models: Sequence[str] = ("news2_raw", "mews_raw"),
    n_resamples: int = 500,
    seed: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute paired patient-clustered bootstrap AUROC & AUPRC gains vs. clinical scores.

    Examples:
        >>> import numpy as np
        >>> cmp = compare_deterioration_models(
        ...     np.array([0, 0, 1, 1]),
        ...     {"news2_raw": np.array([0.1, 0.2, 0.7, 0.9]), "lr": np.array([0.1, 0.2, 0.8, 0.9])},
        ...     patient_ids=["p1", "p2", "p3", "p4"],
        ...     reference_models=("news2_raw",),
        ...     n_resamples=20,
        ...     seed=42,
        ... )
        >>> cmp["news2_raw"]["lr"]["delta_roc_auc"]
        0.0
    """
    out: dict[str, dict[str, Any]] = {}
    clusters = np.asarray(patient_ids)

    for ref in reference_models:
        if ref not in model_probs:
            continue
        ref_p = model_probs[ref]
        ref_cmp: dict[str, Any] = {}
        for mname, mp in model_probs.items():
            if mname == ref:
                continue
            auc_res = paired_bootstrap_diff(
                y_true,
                mp,
                ref_p,
                "roc_auc",
                groups=clusters,
                n_boot=n_resamples,
                seed=seed,
            )
            prc_res = paired_bootstrap_diff(
                y_true,
                mp,
                ref_p,
                "pr_auc",
                groups=clusters,
                n_boot=n_resamples,
                seed=seed,
            )
            ref_cmp[mname] = {
                "delta_roc_auc": round(float(auc_res["estimate"]), 4),
                "delta_roc_auc_ci": [
                    round(float(auc_res["lower"]), 4),
                    round(float(auc_res["upper"]), 4),
                ],
                "delta_pr_auc": round(float(prc_res["estimate"]), 4),
                "delta_pr_auc_ci": [
                    round(float(prc_res["lower"]), 4),
                    round(float(prc_res["upper"]), 4),
                ],
            }
        out[ref] = ref_cmp
    return out


class WardDeteriorationBenchmark(Benchmark):
    """RQ6 benchmark comparing NEWS2, MEWS, and learned models on MIMIC-IV ward deterioration.

    Evaluates all models on identical patient-level :class:`~pyhealth.datasets.PatientSplit`
    partitions across ``seeds`` (default ``(42, 1337, 2024)``), enforcing zero patient
    overlap (:func:`~pyhealth.benchmarks.check_patient_overlap`), train-only processor
    fitting, patient-clustered bootstrap CIs, published-cutoff operating points,
    matched alert-rate metrics, Vickers & Elkin decision-curve net benefit, calibration
    bins, and ``age_group``/``sex`` subgroup metrics (with ``MIN_CELL = 11`` small-cell
    suppression and zero per-patient outputs in serialized JSON).

    Args:
        dataset: An initialized :class:`~pyhealth.datasets.MIMIC4EHRDataset` or
            :class:`~pyhealth.datasets.MIMIC4Dataset`.
        task: :class:`WardDeteriorationMIMIC4` instance (defaults to ``vitals_labs``).
        models: Mapping from model name to ``{"model": cls_or_path, "model_kwargs": {...}}``.
        seeds: Random seeds for patient-level splits and model initialization.
        ratios: Train/val/test split ratios.
        epochs: Training epochs for PyTorch neural models.
        batch_size: Mini-batch size.
        lr: Learning rate for PyTorch neural models.
        n_bootstrap: Bootstrap resamples for CIs.
        output_dir: Optional directory for aggregate ``result.json`` artifacts.
        device: Torch device (defaults to CPU).

    Examples:
        >>> from pyhealth.benchmarks import WardDeteriorationBenchmark
        >>> from pyhealth.tasks import WardDeteriorationMIMIC4
        >>> bench = WardDeteriorationBenchmark(dataset=None, task=WardDeteriorationMIMIC4())
        >>> bench.name
        'ward_deterioration'
    """

    def __init__(
        self,
        dataset: Any,
        task: WardDeteriorationMIMIC4 | None = None,
        models: Mapping[str, Mapping[str, Any]] | None = None,
        seeds: Sequence[int] = WARD_BENCHMARK_SEEDS,
        ratios: tuple[float, float, float] = WARD_SPLIT_RATIOS,
        epochs: int = 20,
        batch_size: int = 64,
        lr: float = 1e-3,
        n_bootstrap: int = 500,
        output_dir: str | Path | None = None,
        device: str = "cpu",
    ) -> None:
        self.dataset = dataset
        self.task = task or WardDeteriorationMIMIC4(feature_set="vitals_labs")
        self.models = dict(models or DEFAULT_WARD_DETERIORATION_MODELS)
        self.seeds = tuple(int(s) for s in seeds)
        self.ratios = ratios
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.n_bootstrap = int(n_bootstrap)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.device = device
        self.evaluations: list[Evaluation] = []
        self._last_report: dict[str, Any] = {}

    @property
    @override
    def name(self) -> str:
        return "ward_deterioration"

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        out: dict[Evaluation, Result] = {}
        prev_out = self.output_dir
        if output_dir is not None:
            self.output_dir = Path(output_dir)
        try:
            for ev in evaluations:
                fset = ev.params.get("feature_set", self.task.feature_set)
                prev_task = self.task
                try:
                    if fset != self.task.feature_set:
                        self.task = WardDeteriorationMIMIC4(
                            feature_set=fset,
                            horizon_hours=self.task.horizon_hours,
                            sample_every_hours=self.task.sample_every_hours,
                            min_ward_hours=self.task.min_ward_hours,
                            lookback_hours=self.task.lookback_hours,
                            min_age=self.task.min_age,
                            max_samples_per_admission=self.task.max_samples_per_admission,
                            require_any_vital=self.task.require_any_vital,
                            infer_hypercapnic_scale2=self.task.infer_hypercapnic_scale2,
                        )
                    out[ev] = self.run()
                except (RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
                    out[ev] = Result(
                        "failed",
                        {},
                        {"error": str(exc), "error_type": type(exc).__name__},
                    )
                finally:
                    self.task = prev_task
        finally:
            self.output_dir = prev_out
        return out

    def _fit_and_eval_one(
        self,
        model_name: str,
        model_spec: Mapping[str, Any],
        train_ds: SampleDataset,
        val_ds: SampleDataset,
        test_ds: SampleDataset,
        seed: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        set_seed(seed)
        raw_model = model_spec["model"]
        model_cls = _resolve(raw_model) if isinstance(raw_model, str) else raw_model
        model_kwargs = dict(model_spec.get("model_kwargs") or {})
        raw_scores: np.ndarray | None = None

        if getattr(model_cls, "fit_outside_trainer", False):
            if issubclass(model_cls, _EarlyWarningScoreModel):
                model = model_cls(dataset=train_ds, **model_kwargs)
                model.fit(train_ds)
                y_true, y_prob = _predict_model(model, test_ds, batch_size=self.batch_size)
                raw_scores = model._raw_scores([s["raw_items"] for s in test_ds])
                return y_true, y_prob, raw_scores

            # TabularHistGBM or other external tabular estimator
            sig = inspect.signature(model_cls.__init__)
            if "random_state" in sig.parameters and "random_state" not in model_kwargs:
                model_kwargs["random_state"] = seed
            model = model_cls(dataset=train_ds, **model_kwargs)
            tr_loader = get_dataloader(train_ds, batch_size=self.batch_size, shuffle=False)
            va_loader = (
                get_dataloader(val_ds, batch_size=self.batch_size, shuffle=False)
                if len(val_ds) > 0
                else None
            )
            model.fit(tr_loader, va_loader)
            y_true, y_prob = _predict_model(model, test_ds, batch_size=self.batch_size)
            return y_true, y_prob, None

        # PyTorch neural model (LogisticRegression, MLP, etc.)
        model = model_cls(dataset=train_ds, **model_kwargs)
        tr_loader = get_dataloader(train_ds, batch_size=self.batch_size, shuffle=True)
        va_loader = get_dataloader(val_ds, batch_size=self.batch_size, shuffle=False)
        trainer = Trainer(model=model, device=self.device, enable_logging=False)
        trainer.train(
            train_dataloader=tr_loader,
            val_dataloader=va_loader if len(val_ds) > 0 else None,
            epochs=self.epochs,
            optimizer_params={"lr": self.lr},
            monitor="pr_auc" if len(val_ds) > 0 else None,
            load_best_model_at_last=False,
        )
        y_true, y_prob = _predict_model(model, test_ds, batch_size=self.batch_size)
        return y_true, y_prob, None

    def run(self) -> Result:
        per_model_seed_metrics: dict[str, list[dict[str, float]]] = {
            m: [] for m in self.models
        }
        per_model_detail: dict[str, dict[str, Any]] = {}
        pooled_probs: dict[str, list[np.ndarray]] = {m: [] for m in self.models}
        pooled_raw_scores: dict[str, list[np.ndarray]] = {}
        pooled_y: list[np.ndarray] = []
        pooled_pids: list[str] = []
        pooled_age_groups: list[str] = []
        pooled_sexes: list[str] = []

        for seed in self.seeds:
            split = PatientSplit(ratios=self.ratios, seed=seed)
            train_ds, val_ds, test_ds = self.dataset.set_task(self.task, split=split)
            overlap_report = check_patient_overlap(
                {
                    "train": train_ds.patient_to_index,
                    "val": val_ds.patient_to_index,
                    "test": test_ds.patient_to_index,
                }
            )
            leaking = [f for f in overlap_report.findings if f.n_leaking > 0]
            if leaking:
                raise RuntimeError(f"Patient overlap detected across splits: {leaking}")

            test_pids = [str(s["patient_id"]) for s in test_ds]
            test_ages = [str(s["raw_items"].get("age_group", "unknown")) for s in test_ds]
            test_sex = [str(s["raw_items"].get("sex", "unknown")) for s in test_ds]
            seed_y_ref: np.ndarray | None = None

            for mname, mspec in self.models.items():
                y_true, y_prob, raw_scores = self._fit_and_eval_one(
                    mname, mspec, train_ds, val_ds, test_ds, seed
                )
                if seed_y_ref is None:
                    seed_y_ref = y_true
                    pooled_y.append(y_true)
                    pooled_pids.extend(test_pids)
                    pooled_age_groups.extend(test_ages)
                    pooled_sexes.extend(test_sex)

                metrics = binary_metrics_fn(
                    y_true,
                    y_prob,
                    metrics=["roc_auc", "pr_auc", "brier", "oe_ratio"],
                )
                per_model_seed_metrics[mname].append(
                    {k: float(v) for k, v in metrics.items()}
                )
                pooled_probs[mname].append(y_prob)
                if raw_scores is not None:
                    pooled_raw_scores.setdefault(mname, []).append(raw_scores)

            gc.collect()

        y_all = np.concatenate(pooled_y)
        prob_all = {m: np.concatenate(v) for m, v in pooled_probs.items()}
        pairwise = compare_deterioration_models(
            y_all,
            prob_all,
            pooled_pids,
            n_resamples=self.n_bootstrap,
            seed=self.seeds[0],
        )

        summary_metrics: dict[str, dict[str, Any]] = {}
        for mname in self.models:
            agg = summarize(per_model_seed_metrics[mname])
            yp = prob_all[mname]
            ci_auc = _bootstrap_metric_ci(
                y_all, yp, pooled_pids, "roc_auc", n_resamples=self.n_bootstrap, seed=self.seeds[0]
            )
            ci_prc = _bootstrap_metric_ci(
                y_all, yp, pooled_pids, "pr_auc", n_resamples=self.n_bootstrap, seed=self.seeds[0]
            )
            alerts = alert_rate_metrics(
                y_all, yp, rates=WARD_ALERT_RATES, min_count=MIN_CELL, groups=pooled_pids
            )
            dc = net_benefit(
                y_all, yp, thresholds=WARD_NET_BENEFIT_THRESHOLDS, min_count=MIN_CELL, groups=pooled_pids
            )
            cal = calibration_bins(
                y_all, yp, n_bins=10, min_count=MIN_CELL, groups=pooled_pids
            )
            subs = subgroup_metrics(
                y_all,
                yp,
                subgroups={"age_group": pooled_age_groups, "sex": pooled_sexes},
                min_count=MIN_CELL,
                groups=pooled_pids,
            )

            cutoffs: dict[str, Any] = {}
            if mname in pooled_raw_scores:
                rs = np.concatenate(pooled_raw_scores[mname])
                if mname.startswith("news2"):
                    cutoffs = cutoff_operating_metrics(y_all, rs, NEWS2_CUTOFFS, prefix="NEWS2>=")
                elif mname.startswith("mews"):
                    cutoffs = cutoff_operating_metrics(y_all, rs, MEWS_CUTOFFS, prefix="MEWS>=")

            detail = {
                "model": mname,
                "feature_set": self.task.feature_set,
                "seeds": list(self.seeds),
                "n_eval_samples": len(y_all),
                "event_rate": round(float(y_all.mean()), 4),
                "seed_summary": agg,
                "bootstrap_ci": {"roc_auc": ci_auc, "pr_auc": ci_prc},
                "published_cutoffs": cutoffs,
                "alert_rate_metrics": alerts,
                "net_benefit": dc,
                "calibration_bins": cal,
                "subgroups": subs,
            }
            per_model_detail[mname] = detail
            summary_metrics[mname] = {
                "roc_auc": ci_auc["value"],
                "pr_auc": ci_prc["value"],
            }

            if self.output_dir is not None:
                model_dir = (
                    self.output_dir
                    / "mimic4"
                    / f"ward_deterioration_{self.task.feature_set}"
                    / mname
                )
                model_dir.mkdir(parents=True, exist_ok=True)
                _write_json(model_dir / "result.json", detail)

        self._last_report = {
            "task": self.task.task_name,
            "feature_set": self.task.feature_set,
            "seeds": list(self.seeds),
            "models": per_model_detail,
            "pairwise_vs_clinical_scores": pairwise,
        }
        if self.output_dir is not None:
            summary_path = (
                self.output_dir
                / "mimic4"
                / f"ward_deterioration_{self.task.feature_set}"
                / "comparison_summary.json"
            )
            summary_path.parent.mkdir(parents=True, exist_ok=True)
            _write_json(summary_path, self._last_report)

        return Result(
            status="success",
            metrics=summary_metrics,
            metadata=self._last_report,
        )
