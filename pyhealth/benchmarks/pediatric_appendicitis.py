"""RQ6 pediatric appendicitis benchmark: clinical scores vs. learned models.

Implements the RQ6 protocol (:doc:`/research/rq6_clinical_scores`) on the
public Regensburg Pediatric Appendicitis dataset (UCI 938 / Zenodo
``10.5281/zenodo.7711412``), comparing the published Alvarado score and
Pediatric Appendicitis Score (PAS) against learned tabular, ultrasound and
multimodal models on identical :class:`~pyhealth.datasets.PatientSplit` seeds.
All components in this module are self-contained subclasses of
:class:`~pyhealth.benchmarks.Benchmark` and :class:`~pyhealth.models.BaseModel`
and do not modify any base class, :class:`~pyhealth.benchmarks.ModelBenchmark`,
or :class:`~pyhealth.trainer.Trainer`.

Citations:
    - Alvarado, A. (1986). A practical score for the early diagnosis of acute
      appendicitis. *Annals of Emergency Medicine*, 15(5), 557-564.
      https://doi.org/10.1016/S0196-0644(86)80993-3
    - Samuel, M. (2002). Pediatric appendicitis score. *Journal of Pediatric
      Surgery*, 37(6), 877-881. https://doi.org/10.1053/jpsu.2002.32893
    - Marcinkevics, R., et al. (2023). Regensburg Pediatric Appendicitis
      Dataset (1.02). Zenodo. https://doi.org/10.5281/zenodo.7711412
    - Vickers, A. J., & Elkin, E. B. (2006). Decision curve analysis: a novel
      method for evaluating prediction models. *Medical Decision Making*,
      26(6), 565-574. https://doi.org/10.1177/0272989X06295361
"""

from __future__ import annotations

import gc
import hashlib
import inspect
import json
import logging
import math
import os
import re
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, override

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from torch import nn

from ..datasets import PatientSplit, SampleDataset, get_dataloader
from ..datasets.regensburg_pediatric_appendicitis import (
    RegensburgPediatricAppendicitisDataset,
)
from ..metrics.binary import binary_metrics_fn
from ..metrics.bootstrap import bootstrap_ci, paired_bootstrap_diff
from ..metrics.clinical import (
    MIN_CELL,
    alert_rate_metrics,
    calibration_bins,
    confusion_cells_too_small,
    net_benefit,
    subgroup_metrics,
)
from ..metrics.multiclass import multiclass_metrics_fn
from ..models.base_model import BaseModel
from ..processors import BinaryLabelProcessor, MultiClassLabelProcessor
from ..tasks.regensburg_pediatric_appendicitis import (
    APPENDICITIS_TARGETS,
    PediatricAppendicitisTask,
    _to_binary,
    _to_float,
)
from ..trainer import Trainer
from ..utils import set_seed
from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .leakage import check_patient_overlap
from .model import _write_json, summarize

logger = logging.getLogger(__name__)

APPENDICITIS_BENCHMARK_SEEDS: tuple[int, ...] = (42, 1337, 2024)
APPENDICITIS_SPLIT_RATIOS: tuple[float, float, float] = (0.7, 0.1, 0.2)
ALVARADO_PUBLISHED_CUTOFFS: tuple[int, ...] = (5, 7)
PAS_PUBLISHED_CUTOFFS: tuple[int, ...] = (4, 6, 8)
APPENDICITIS_ALERT_RATES: tuple[float, ...] = (0.40, 0.60, 0.80)
APPENDICITIS_NET_BENEFIT_THRESHOLDS: tuple[float, ...] = (
    0.20,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
)


def _lookup_item(items: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in items:
            return items[key]
    return None


def _has_neutrophil_shift(items: Mapping[str, Any]) -> tuple[bool, bool]:
    """Return ``(is_positive, was_observed)`` for neutrophils >= 75%."""
    flag = _to_binary(_lookup_item(items, "neutrophilia", "Neutrophilia"))
    pct = _to_float(
        _lookup_item(items, "neutrophil_percentage", "Neutrophil_Percentage")
    )
    if math.isnan(pct):
        pct = _to_float(
            _lookup_item(items, "segmented_neutrophils", "Segmented_Neutrophils")
        )
    if math.isnan(flag) and math.isnan(pct):
        return False, False
    pos = (not math.isnan(flag) and flag >= 0.5) or (
        not math.isnan(pct) and pct >= 75.0
    )
    return pos, True


def compute_alvarado_score(items: Mapping[str, Any]) -> float:
    """Compute the 10-point Alvarado MANTRELS score (Alvarado, 1986).

    Source:
        Alvarado, A. (1986). A practical score for the early diagnosis of
        acute appendicitis. *Annals of Emergency Medicine*, 15(5), 557-564.
        https://doi.org/10.1016/S0196-0644(86)80993-3

    Points: migration (+1), anorexia (+1), nausea/vomiting (+1), RLQ
    tenderness (+2), rebound pain (+1), temperature ``>= 37.3`` C (+1),
    WBC ``> 10.0`` x 10^3/uL (+2), and neutrophilia / shift ``>= 75%`` (+1).
    Returns ``NaN`` only when every criterion is missing.

    Examples:
        >>> from pyhealth.benchmarks import compute_alvarado_score
        >>> case = {
        ...     "migratory_pain": 1, "loss_of_appetite": 1, "nausea": 1,
        ...     "lower_right_abd_pain": 1, "contralateral_rebound_tenderness": 1,
        ...     "body_temperature": 37.8, "wbc_count": 14.2, "neutrophilia": 1,
        ... }
        >>> compute_alvarado_score(case)
        10.0
    """
    total = 0.0
    observed = False
    binary_weights = (
        (("migratory_pain", "Migratory_Pain"), 1.0),
        (("loss_of_appetite", "Loss_of_Appetite"), 1.0),
        (("nausea", "Nausea"), 1.0),
        (("lower_right_abd_pain", "Lower_Right_Abd_Pain"), 2.0),
        (
            ("contralateral_rebound_tenderness", "Contralateral_Rebound_Tenderness"),
            1.0,
        ),
    )
    for keys, pts in binary_weights:
        val = _to_binary(_lookup_item(items, *keys))
        if not math.isnan(val):
            observed = True
            if val >= 0.5:
                total += pts
    temp = _to_float(_lookup_item(items, "body_temperature", "Body_Temperature"))
    if not math.isnan(temp):
        observed = True
        if temp >= 37.3:
            total += 1.0
    wbc = _to_float(_lookup_item(items, "wbc_count", "WBC_Count"))
    if not math.isnan(wbc):
        observed = True
        if wbc > 10.0:
            total += 2.0
    shift_pos, shift_obs = _has_neutrophil_shift(items)
    if shift_obs:
        observed = True
        if shift_pos:
            total += 1.0
    return total if observed else float("nan")


def compute_pas_score(items: Mapping[str, Any]) -> float:
    """Compute the 10-point Pediatric Appendicitis Score (Samuel, 2002).

    Source:
        Samuel, M. (2002). Pediatric appendicitis score. *Journal of
        Pediatric Surgery*, 37(6), 877-881.
        https://doi.org/10.1053/jpsu.2002.32893

    Points: cough/percussion/hopping RLQ tenderness (+2), anorexia (+1),
    pyrexia ``>= 38.0`` C (+1; Samuel, 2002, Table 2, matching Regensburg's
    clinician-recorded ``Pediatric_Appendicitis_Score`` at ``38.0`` C),
    nausea/emesis (+1), RLQ tenderness (+2), WBC ``> 10.0`` x 10^3/uL (+1),
    polymorphonuclear neutrophilia ``>= 75%`` (+1), and migration of pain
    (+1). Returns ``NaN`` only when all criteria are missing.

    Examples:
        >>> from pyhealth.benchmarks import compute_pas_score
        >>> case = {
        ...     "coughing_pain": 1, "loss_of_appetite": 0, "nausea": 0,
        ...     "lower_right_abd_pain": 1, "migratory_pain": 1,
        ...     "body_temperature": 37.6, "wbc_count": 11.5, "neutrophilia": 0,
        ... }
        >>> compute_pas_score(case)
        6.0
    """
    total = 0.0
    observed = False
    binary_weights = (
        (("coughing_pain", "Coughing_Pain"), 2.0),
        (("loss_of_appetite", "Loss_of_Appetite"), 1.0),
        (("nausea", "Nausea"), 1.0),
        (("lower_right_abd_pain", "Lower_Right_Abd_Pain"), 2.0),
        (("migratory_pain", "Migratory_Pain"), 1.0),
    )
    for keys, pts in binary_weights:
        val = _to_binary(_lookup_item(items, *keys))
        if not math.isnan(val):
            observed = True
            if val >= 0.5:
                total += pts
    temp = _to_float(_lookup_item(items, "body_temperature", "Body_Temperature"))
    if not math.isnan(temp):
        observed = True
        if temp >= 38.0:
            total += 1.0
    wbc = _to_float(_lookup_item(items, "wbc_count", "WBC_Count"))
    if not math.isnan(wbc):
        observed = True
        if wbc > 10.0:
            total += 1.0
    shift_pos, shift_obs = _has_neutrophil_shift(items)
    if shift_obs:
        observed = True
        if shift_pos:
            total += 1.0
    return total if observed else float("nan")


class _BaseClinicalScoreModel(BaseModel):
    """Shared BaseModel wrapper for 10-point bedside appendicitis scores."""

    #: Existing Trainer.train guard (pyhealth/trainer.py:247; see XGBoostModel).
    fit_outside_trainer: bool = True
    score_field: str = ""
    published_cutoffs: tuple[int, ...] = ()

    def __init__(
        self,
        dataset: SampleDataset,
        score_source: Literal["recorded", "computed"] = "recorded",
        calibration: Literal["none", "platt"] = "none",
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1 or not isinstance(
            self.label_processor, BinaryLabelProcessor
        ):
            raise ValueError(
                f"{type(self).__name__} requires a single binary label."
            )
        if score_source not in ("recorded", "computed"):
            raise ValueError(
                "score_source must be 'recorded' or 'computed', "
                f"got {score_source!r}."
            )
        if calibration not in ("none", "platt"):
            raise ValueError(
                "calibration must be 'none' or 'platt', "
                f"got {calibration!r}."
            )
        self.label_key = self.label_keys[0]
        self.score_source = score_source
        self.calibration = calibration
        self.missing_score_: float = 5.0
        self._platt: SklearnLogisticRegression | None = None
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _rule_fn(self, items: Mapping[str, Any]) -> float:
        raise NotImplementedError

    def _extract_batch_scores(self, kwargs: Mapping[str, Any]) -> np.ndarray:
        raw_recorded = kwargs.get(self.score_field)
        raw_items = kwargs.get("score_items")
        if raw_recorded is not None and not isinstance(
            raw_recorded, (Sequence, np.ndarray, torch.Tensor)
        ):
            raw_recorded = [raw_recorded]
        if isinstance(raw_items, Mapping):
            raw_items = [raw_items]
        if raw_recorded is not None:
            n = len(raw_recorded)
        elif raw_items is not None:
            n = len(raw_items)
        else:
            first_feat = kwargs[self.feature_keys[0]]
            n = int(first_feat.shape[0])
        scores = np.full(n, np.nan, dtype=np.float64)
        for idx in range(n):
            if self.score_source == "recorded" and raw_recorded is not None:
                val = _to_float(raw_recorded[idx])
                if not math.isnan(val):
                    scores[idx] = float(np.clip(val, 0.0, 10.0))
                    continue
            if raw_items is not None and isinstance(raw_items[idx], Mapping):
                comp = self._rule_fn(raw_items[idx])
                if not math.isnan(comp):
                    scores[idx] = float(np.clip(comp, 0.0, 10.0))
        return scores

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
    ) -> _BaseClinicalScoreModel:
        """Fit missing-score fallback (and Platt recalibration if enabled)."""
        del val_loader
        self._platt = None
        all_scores: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        for batch in train_loader:
            all_scores.append(self._extract_batch_scores(batch))
            y_t = torch.as_tensor(batch[self.label_key]).detach().cpu().numpy().ravel()
            all_y.append(y_t.astype(np.int64))
        if not all_scores:
            return self
        s_vec = np.concatenate(all_scores)
        y_vec = np.concatenate(all_y)
        observed = s_vec[~np.isnan(s_vec)]
        if observed.size > 0:
            self.missing_score_ = float(np.median(observed))
        if self.calibration == "platt" and np.unique(y_vec).size >= 2:
            filled = np.where(np.isnan(s_vec), self.missing_score_, s_vec)
            clf = SklearnLogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            clf.fit(filled.reshape(-1, 1), y_vec)
            self._platt = clf
        return self

    def _predict_proba_np(self, kwargs: Mapping[str, Any]) -> np.ndarray:
        raw = self._extract_batch_scores(kwargs)
        filled = np.where(np.isnan(raw), self.missing_score_, raw)
        if self.calibration == "platt" and self._platt is not None:
            return np.asarray(
                self._platt.predict_proba(filled.reshape(-1, 1))[:, 1],
                dtype=np.float64,
            )
        return np.asarray(np.clip(filled / 10.0, 0.0, 1.0), dtype=np.float64)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Map clinical score totals to ``{loss, y_prob, y_true, logit}``."""
        probs_np = self._predict_proba_np(kwargs)
        clipped = np.clip(probs_np, 1e-6, 1.0 - 1e-6)
        logits_np = np.log(clipped / (1.0 - clipped))
        logits = torch.tensor(
            logits_np, dtype=torch.float32, device=self.device
        ).unsqueeze(-1)
        prob_dtype = (
            torch.float32 if self.device.type == "mps" else torch.float64
        )
        y_prob = torch.tensor(
            probs_np, dtype=prob_dtype, device=self.device
        ).unsqueeze(-1)
        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            if y_true.dim() == 1:
                y_true = y_true.unsqueeze(-1)
            out["loss"] = self.label_processor.loss(logits, y_true)
            out["y_true"] = y_true
        return out


def _cutoff_tag(cutoff: float) -> str:
    pct = round(float(cutoff) * 100.0, 4)
    return f"{int(pct)}" if pct.is_integer() else f"{pct:g}".replace(".", "p")


def cutoff_operating_metrics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    cutoffs: Sequence[float] = (0.5, 0.6, 0.7),
    min_count: int = MIN_CELL,
    groups: Sequence[Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Sensitivity, specificity, PPV, NPV and F1 at probability cutoffs.

    For 10-point scores scaled to ``s / 10.0``, probability cutoffs
    ``0.5, 0.6, 0.7`` correspond directly to integer cutoffs ``>= 5``, ``>= 6``
    and ``>= 7``. Raw confusion cell counts are never emitted, and a cutoff is
    suppressed whenever any of the four cells of its 2x2 table falls below
    ``min_count``. Checking the cells rather than the class totals matters at
    an extreme cutoff, where both classes can be large while only a handful of
    patients are flagged and a positive predictive value would disclose them.

    Examples:
        >>> from pyhealth.benchmarks.pediatric_appendicitis import (
        ...     cutoff_operating_metrics,
        ... )
        >>> res = cutoff_operating_metrics(
        ...     [1, 1, 0, 0], [0.8, 0.6, 0.7, 0.2], cutoffs=[0.7], min_count=0
        ... )
        >>> res["0.7"]["sensitivity"], res["0.7"]["specificity"]
        (0.5, 0.5)
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if len(yt) != len(yp):
        raise ValueError("y_true and y_prob must have identical length.")
    ids = None if groups is None else np.asarray(groups)
    if ids is not None and len(ids) != len(yt):
        raise ValueError("groups must match y_true length.")

    pos_mask = yt == 1
    neg_mask = ~pos_mask

    out: dict[str, dict[str, Any]] = {}
    for raw_c in cutoffs:
        c = float(raw_c)
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"cutoff must lie in [0, 1], got {c}.")
        key = f"{c:g}"
        act = yp >= c
        if confusion_cells_too_small(yt, act, min_count=min_count, groups=ids):
            out[key] = {"cutoff": c, "suppressed": True}
            continue
        tp = float((act & pos_mask).sum())
        fp = float((act & neg_mask).sum())
        tn = float((~act & neg_mask).sum())
        fn = float((~act & pos_mask).sum())
        sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
        spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
        ppv = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
        npv = tn / (tn + fn) if (tn + fn) > 0 else float("nan")
        f1_val = (
            2.0 * tp / (2.0 * tp + fp + fn)
            if (2.0 * tp + fp + fn) > 0
            else 0.0
        )
        out[key] = {
            "cutoff": c,
            "sensitivity": float(sens),
            "specificity": float(spec),
            "ppv": float(ppv),
            "npv": float(npv),
            "f1": float(f1_val),
            "flag_rate": float(act.mean()) if len(yt) else float("nan"),
        }
    return out


def compare_appendicitis_models(
    y_true: Sequence[float],
    y_prob_model: Sequence[float],
    y_prob_score: Sequence[float],
    groups: Sequence[Any] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired patient-bootstrap AUROC and AUPRC differences (model minus score).

    Examples:
        >>> from pyhealth.benchmarks.pediatric_appendicitis import (
        ...     compare_appendicitis_models,
        ... )
        >>> y = [0, 0, 1, 1, 0, 1, 0, 1]
        >>> diff = compare_appendicitis_models(
        ...     y, [0.1, 0.2, 0.9, 0.8, 0.2, 0.85, 0.15, 0.95],
        ...     [0.4, 0.5, 0.6, 0.5, 0.5, 0.55, 0.45, 0.65], n_boot=100
        ... )
        >>> diff["roc_auc"]["estimate"] > 0
        True
    """
    yt = np.asarray(y_true, dtype=float).ravel()
    if np.unique(yt).size < 2:
        empty = {
            "estimate": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "n_boot": 0,
            "n_skipped": int(n_boot),
            "n_nonfinite": 0,
        }
        return {"roc_auc": dict(empty), "pr_auc": dict(empty)}
    return {
        "roc_auc": paired_bootstrap_diff(
            y_true, y_prob_model, y_prob_score, "roc_auc",
            groups=groups, n_boot=n_boot, seed=seed,
        ),
        "pr_auc": paired_bootstrap_diff(
            y_true, y_prob_model, y_prob_score, "pr_auc",
            groups=groups, n_boot=n_boot, seed=seed + 1,
        ),
    }


def evaluate_appendicitis_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    is_multiclass: bool = False,
    patient_ids: Sequence[str] | None = None,
    age_groups: Sequence[str] | None = None,
    sexes: Sequence[str] | None = None,
    cutoffs: Sequence[float] = (0.4, 0.5, 0.6, 0.7, 0.8),
    alert_rates: Sequence[float] = APPENDICITIS_ALERT_RATES,
    nb_thresholds: Sequence[float] = APPENDICITIS_NET_BENEFIT_THRESHOLDS,
    n_boot: int = 1000,
    seed: int = 42,
    min_count: int = MIN_CELL,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute RQ6 scalar metrics and structured clinical evaluation summaries.

    Returns ``(scalar_metrics, clinical_details)`` containing only aggregate
    statistics (never per-patient IDs or predictions).

    Examples:
        >>> import numpy as np
        >>> from pyhealth.benchmarks.pediatric_appendicitis import (
        ...     evaluate_appendicitis_predictions,
        ... )
        >>> yt = np.array([0, 1] * 15, dtype=float)
        >>> yp = np.array([0.2, 0.8] * 15, dtype=float)
        >>> scalars, details = evaluate_appendicitis_predictions(
        ...     yt, yp, n_boot=50, min_count=5
        ... )
        >>> scalars["roc_auc"], "net_benefit" in details
        (1.0, True)
    """
    if is_multiclass:
        yt_mc = np.asarray(y_true, dtype=np.int64).ravel()
        yp_mc = np.asarray(y_prob, dtype=np.float64)
        mc = multiclass_metrics_fn(
            yt_mc,
            yp_mc,
            metrics=["accuracy", "f1_macro", "f1_weighted", "roc_auc_macro_ovr"],
        )
        scalars = {k: float(v) for k, v in mc.items()}
        return scalars, {"mode": "multiclass"}

    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    has_two_classes = np.unique(yt).size >= 2
    metric_names = (
        [
            "roc_auc",
            "pr_auc",
            "brier",
            "f1",
            "accuracy",
            "oe_ratio",
            "calibration_slope",
            "calibration_intercept",
        ]
        if has_two_classes
        else ["brier", "f1", "accuracy", "oe_ratio"]
    )
    base_metrics = binary_metrics_fn(yt, yp, metrics=metric_names)
    scalars = {k: float(v) for k, v in base_metrics.items()}
    if not has_two_classes:
        for m_key in (
            "roc_auc",
            "pr_auc",
            "calibration_slope",
            "calibration_intercept",
        ):
            scalars[m_key] = float("nan")
        empty_ci = {
            "estimate": float("nan"),
            "lower": float("nan"),
            "upper": float("nan"),
            "n_boot": 0,
            "n_skipped": int(n_boot),
            "n_nonfinite": 0,
        }
        boot = {"roc_auc": dict(empty_ci), "pr_auc": dict(empty_ci)}
    else:
        boot = {
            "roc_auc": bootstrap_ci(
                yt, yp, "roc_auc", groups=patient_ids, n_boot=n_boot, seed=seed
            ),
            "pr_auc": bootstrap_ci(
                yt,
                yp,
                "pr_auc",
                groups=patient_ids,
                n_boot=n_boot,
                seed=seed + 1,
            ),
        }
    cut_dict = cutoff_operating_metrics(
        yt, yp, cutoffs=cutoffs, min_count=min_count, groups=patient_ids
    )
    for c_row in cut_dict.values():
        if not c_row.get("suppressed"):
            tag = _cutoff_tag(c_row["cutoff"])
            scalars[f"cutoff_{tag}_sensitivity"] = float(c_row["sensitivity"])
            scalars[f"cutoff_{tag}_specificity"] = float(c_row["specificity"])
            scalars[f"cutoff_{tag}_f1"] = float(c_row["f1"])

    nb_list = net_benefit(
        yt, yp, thresholds=nb_thresholds, min_count=min_count, groups=patient_ids
    )
    for nb_row in nb_list:
        if "model" in nb_row:
            tag = _cutoff_tag(nb_row["threshold"])
            scalars[f"net_benefit_pt{tag}"] = float(nb_row["model"])

    alerts = alert_rate_metrics(
        yt, yp, rates=alert_rates, min_count=min_count, groups=patient_ids
    )
    cal_bins = calibration_bins(
        yt, yp, n_bins=5, min_count=min_count, groups=patient_ids
    )
    sub_inputs: dict[str, Sequence[Any]] = {}
    if age_groups is not None:
        sub_inputs["age_group"] = age_groups
    if sexes is not None:
        sub_inputs["sex"] = sexes
    subs = subgroup_metrics(
        yt, yp, subgroups=sub_inputs, min_count=min_count, groups=patient_ids
    )
    for attr_name, attr_res in subs.items():
        for m_name, gap_val in attr_res.get("max_gap", {}).items():
            scalars[f"subgroup_{attr_name}_max_gap_{m_name}"] = float(gap_val)

    details: dict[str, Any] = {
        "mode": "binary",
        "bootstrap_ci": boot,
        "cutoffs": cut_dict,
        "alerts": alerts,
        "net_benefit": nb_list,
        "calibration_bins": cal_bins,
        "subgroups": subs,
    }
    return scalars, details


DEFAULT_APPENDICITIS_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "alvarado_score",
        "target": "pyhealth.benchmarks.AlvaradoScoreModel",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "binary_only": True,
        "params": {"score_source": "recorded", "calibration": "none"},
    },
    {
        "id": "alvarado_platt",
        "target": "pyhealth.benchmarks.AlvaradoScoreModel",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "binary_only": True,
        "params": {"score_source": "recorded", "calibration": "platt"},
    },
    {
        "id": "pas_score",
        "target": "pyhealth.benchmarks.PediatricAppendicitisScoreModel",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "binary_only": True,
        "params": {"score_source": "recorded", "calibration": "none"},
    },
    {
        "id": "pas_platt",
        "target": "pyhealth.benchmarks.PediatricAppendicitisScoreModel",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "binary_only": True,
        "params": {"score_source": "recorded", "calibration": "platt"},
    },
    {
        "id": "logreg_score_inputs",
        "target": "pyhealth.models.LogisticRegression",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "params": {"embedding_dim": 16},
    },
    {
        "id": "hist_gbm_score_inputs",
        "target": "pyhealth.benchmarks.TabularHistGBM",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "params": {"max_iter": 150, "max_depth": 3, "min_samples_leaf": 15},
    },
    {
        "id": "mlp_score_inputs",
        "target": "pyhealth.models.MLP",
        "feature_set": "score_inputs",
        "include_ultrasound": False,
        "params": {"embedding_dim": 32, "hidden_dim": 32, "n_layers": 2},
    },
    {
        "id": "logreg_clinical_lab",
        "target": "pyhealth.models.LogisticRegression",
        "feature_set": "clinical_lab",
        "include_ultrasound": False,
        "params": {"embedding_dim": 24},
    },
    {
        "id": "hist_gbm_clinical_lab",
        "target": "pyhealth.benchmarks.TabularHistGBM",
        "feature_set": "clinical_lab",
        "include_ultrasound": False,
        "params": {"max_iter": 150, "max_depth": 4, "min_samples_leaf": 15},
    },
    {
        "id": "mlp_clinical_lab",
        "target": "pyhealth.models.MLP",
        "feature_set": "clinical_lab",
        "include_ultrasound": False,
        "params": {"embedding_dim": 32, "hidden_dim": 32, "n_layers": 2},
    },
    {
        "id": "logreg_all_tabular",
        "target": "pyhealth.models.LogisticRegression",
        "feature_set": "all_tabular",
        "include_ultrasound": False,
        "targets": ("management", "severity"),
        "params": {"embedding_dim": 32},
    },
    {
        "id": "hist_gbm_all_tabular",
        "target": "pyhealth.benchmarks.TabularHistGBM",
        "feature_set": "all_tabular",
        "include_ultrasound": False,
        "targets": ("management", "severity"),
        "params": {"max_iter": 150, "max_depth": 4, "min_samples_leaf": 15},
    },
    {
        "id": "mlp_all_tabular",
        "target": "pyhealth.models.MLP",
        "feature_set": "all_tabular",
        "include_ultrasound": False,
        "targets": ("management", "severity"),
        "params": {"embedding_dim": 48, "hidden_dim": 48, "n_layers": 2},
    },
    {
        "id": "ultrasound_cnn",
        "target": "pyhealth.benchmarks.TabularUltrasoundFusion",
        "feature_set": "clinical_lab",
        "include_ultrasound": True,
        "targets": ("management", "severity"),
        "params": {"modality": "ultrasound", "backbone": "cnn", "embedding_dim": 48},
    },
    {
        "id": "multimodal_fusion",
        "target": "pyhealth.benchmarks.TabularUltrasoundFusion",
        "feature_set": "clinical_lab",
        "include_ultrasound": True,
        "targets": ("management", "severity"),
        "params": {"modality": "multimodal", "backbone": "cnn", "embedding_dim": 48},
    },
)
"""Default RQ6 comparison suite across score, clinical/lab and US tiers."""


class TabularUltrasoundFusion(BaseModel):
    """Multi-view abdominal ultrasound CNN and gated tabular-ultrasound fusion.

    Encodes up to ``V`` B-mode / Doppler ultrasound views per admission
    (``(B, V, 3, H, W)``) using a 2D vision encoder, pools valid views via
    masked attention over ``ultrasound_mask`` (``(B, V)``), and either
    predicts from imaging alone (``modality='ultrasound'``) or combines
    imaging with ``features`` through an availability-aware residual gate
    (``modality='multimodal'``) that falls back cleanly to the tabular branch
    when an admission has zero archived ultrasound views.

    Examples:
        >>> import torch
        >>> from pyhealth.benchmarks import TabularUltrasoundFusion
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rows = [
        ...     {"patient_id": f"p{i}", "features": [0.5, -0.2],
        ...      "ultrasound": torch.zeros(2, 3, 16, 16),
        ...      "ultrasound_mask": [1.0, 0.0], "label": i % 2}
        ...     for i in range(4)
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows, {"features": "tensor", "ultrasound": "tensor",
        ...            "ultrasound_mask": "tensor"}, {"label": "binary"}
        ... )
        >>> net = TabularUltrasoundFusion(ds, embedding_dim=16)
        >>> net(**next(iter(get_dataloader(ds, batch_size=2))))["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        modality: Literal["multimodal", "ultrasound"] = "multimodal",
        backbone: Literal["cnn", "resnet18"] = "cnn",
        embedding_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError(
                "TabularUltrasoundFusion supports exactly one label key."
            )
        if modality not in ("multimodal", "ultrasound"):
            raise ValueError(
                "modality must be 'multimodal' or 'ultrasound', "
                f"got {modality!r}."
            )
        if backbone not in ("cnn", "resnet18"):
            raise ValueError(
                f"backbone must be 'cnn' or 'resnet18', got {backbone!r}."
            )
        if "ultrasound" not in dataset.input_schema:
            raise ValueError(
                "TabularUltrasoundFusion requires 'ultrasound' in input_schema."
            )
        self.label_key = self.label_keys[0]
        self.modality = modality
        self.backbone_name = backbone
        self.embedding_dim = int(embedding_dim)

        if backbone == "resnet18":
            from torchvision.models import resnet18

            enc = resnet18(weights=None)
            in_vis = enc.fc.in_features
            enc.fc = nn.Identity()
            self.vision_encoder: nn.Module = nn.Sequential(
                enc,
                nn.Linear(in_vis, self.embedding_dim),
                nn.LayerNorm(self.embedding_dim),
                nn.GELU(),
            )
        else:
            self.vision_encoder = nn.Sequential(
                nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(24),
                nn.GELU(),
                nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(48),
                nn.GELU(),
                nn.Conv2d(48, self.embedding_dim, kernel_size=3, stride=2, padding=1),
                nn.BatchNorm2d(self.embedding_dim),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.LayerNorm(self.embedding_dim),
            )
        self.view_attn = nn.Linear(self.embedding_dim, 1)
        self.tabular_encoder: nn.Module | None = None
        self.fusion_proj: nn.Module | None = None
        self.fusion_gate: nn.Module | None = None

        out_dim = self.label_processor.output_size()
        if modality == "multimodal":
            tab_width = None
            for sample in dataset:
                if "features" in sample:
                    tab_width = int(torch.as_tensor(sample["features"]).shape[-1])
                    break
            if tab_width is None:
                raise ValueError("Dataset lacks 'features' for multimodal fusion.")
            self.tabular_encoder = nn.Sequential(
                nn.Linear(tab_width, self.embedding_dim),
                nn.LayerNorm(self.embedding_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(self.embedding_dim, self.embedding_dim),
                nn.LayerNorm(self.embedding_dim),
                nn.GELU(),
            )
            self.fusion_proj = nn.Sequential(
                nn.Linear(self.embedding_dim * 2, self.embedding_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.fusion_gate = nn.Linear(self.embedding_dim * 2 + 1, self.embedding_dim)
            self.head = nn.Linear(self.embedding_dim, out_dim)
        else:
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(self.embedding_dim + 1, out_dim),
            )

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Encode ultrasound views (and tabular features) to logits/probs."""
        imgs = torch.as_tensor(kwargs["ultrasound"], dtype=torch.float32).to(
            self.device
        )
        if imgs.dim() == 4:
            imgs = imgs.unsqueeze(0)
        bsz, n_views, ch, height, width = imgs.shape
        raw_mask = kwargs.get("ultrasound_mask")
        if raw_mask is None:
            mask = (imgs.abs().amax(dim=(2, 3, 4)) > 0).float()
        else:
            mask = torch.as_tensor(raw_mask, dtype=torch.float32).to(self.device)
            if mask.dim() == 1:
                mask = mask.unsqueeze(0)
        flat_emb = self.vision_encoder(imgs.reshape(bsz * n_views, ch, height, width))
        view_emb = flat_emb.reshape(bsz, n_views, self.embedding_dim)
        has_us = (mask.sum(dim=1, keepdim=True) > 0).float()
        attn_scores = self.view_attn(view_emb).squeeze(-1)
        safe_mask = torch.where(has_us > 0, mask, torch.ones_like(mask))
        attn_scores = attn_scores.masked_fill(safe_mask <= 0, -1e9)
        weights = torch.softmax(attn_scores, dim=1).unsqueeze(-1)
        pooled_img = (view_emb * weights).sum(dim=1) * has_us

        if self.modality == "multimodal":
            assert self.tabular_encoder is not None
            assert self.fusion_proj is not None
            assert self.fusion_gate is not None
            feats = torch.as_tensor(kwargs["features"], dtype=torch.float32).to(
                self.device
            )
            if feats.dim() == 1:
                feats = feats.unsqueeze(0)
            tab_emb = self.tabular_encoder(feats)
            joint = self.fusion_proj(torch.cat([tab_emb, pooled_img], dim=-1))
            gate = torch.sigmoid(
                self.fusion_gate(torch.cat([tab_emb, pooled_img, has_us], dim=-1))
            )
            logits = self.head(tab_emb + gate * has_us * joint)
        else:
            logits = self.head(torch.cat([pooled_img, has_us], dim=-1))

        y_prob = self.label_processor.activation(logits)
        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            if (
                isinstance(self.label_processor, BinaryLabelProcessor)
                and y_true.dim() == 1
            ):
                y_true = y_true.unsqueeze(-1)
            elif (
                isinstance(self.label_processor, MultiClassLabelProcessor)
                and y_true.dim() == 0
            ):
                y_true = y_true.unsqueeze(0)
            out["loss"] = self.label_processor.loss(logits, y_true)
            out["y_true"] = y_true
        return out


class AlvaradoScoreModel(_BaseClinicalScoreModel):
    """Rule-based Alvarado score model (Alvarado, 1986).

    Citation:
        Alvarado, A. (1986). A practical score for the early diagnosis of
        acute appendicitis. *Annals of Emergency Medicine*, 15(5), 557-564.
        https://doi.org/10.1016/S0196-0644(86)80993-3

    With ``calibration='none'``, score ``s`` in ``[0, 10]`` maps to
    ``s / 10.0`` so published cutoffs ``>= 5`` and ``>= 7`` correspond
    exactly to probability thresholds ``0.5`` and ``0.7``.
    Sets ``fit_outside_trainer = True`` (:meth:`pyhealth.trainer.Trainer.train`
    raises ``TypeError`` so ``model.fit`` Platt calibration cannot be reset).

    Examples:
        >>> from pyhealth.benchmarks import AlvaradoScoreModel
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rows = [
        ...     {"patient_id": "p0", "features": [1.0], "label": 1,
        ...      "alvarado_score": 8.0, "score_items": {}},
        ...     {"patient_id": "p1", "features": [0.0], "label": 0,
        ...      "alvarado_score": 2.0, "score_items": {}},
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows,
        ...     input_schema={"features": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = AlvaradoScoreModel(ds)
        >>> round(float(model(**ds[0])["y_prob"].item()), 2)
        0.8
    """

    fit_outside_trainer: bool = True
    score_field = "alvarado_score"
    published_cutoffs = ALVARADO_PUBLISHED_CUTOFFS

    def _rule_fn(self, items: Mapping[str, Any]) -> float:
        return compute_alvarado_score(items)


class PediatricAppendicitisScoreModel(_BaseClinicalScoreModel):
    """Rule-based Pediatric Appendicitis Score model (Samuel, 2002).

    Citation:
        Samuel, M. (2002). Pediatric appendicitis score. *Journal of
        Pediatric Surgery*, 37(6), 877-881.
        https://doi.org/10.1053/jpsu.2002.32893

    With ``calibration='none'``, score ``s`` in ``[0, 10]`` maps to
    ``s / 10.0`` so Samuel's published cutoff ``>= 6`` corresponds to
    probability threshold ``0.6``.
    Sets ``fit_outside_trainer = True`` (:meth:`pyhealth.trainer.Trainer.train`
    raises ``TypeError`` so ``model.fit`` Platt calibration cannot be reset).

    Examples:
        >>> from pyhealth.benchmarks import PediatricAppendicitisScoreModel
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rows = [
        ...     {"patient_id": "p0", "features": [1.0], "label": 1,
        ...      "pas_score": 6.0, "score_items": {}},
        ...     {"patient_id": "p1", "features": [0.0], "label": 0,
        ...      "pas_score": 2.0, "score_items": {}},
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows,
        ...     input_schema={"features": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = PediatricAppendicitisScoreModel(ds)
        >>> round(float(model(**ds[0])["y_prob"].item()), 2)
        0.6
    """

    fit_outside_trainer: bool = True
    score_field = "pas_score"
    published_cutoffs = PAS_PUBLISHED_CUTOFFS

    def _rule_fn(self, items: Mapping[str, Any]) -> float:
        return compute_pas_score(items)


class TabularHistGBM(BaseModel):
    """Histogram gradient-boosted trees on ``features`` via scikit-learn.

    Wraps :class:`sklearn.ensemble.HistGradientBoostingClassifier` (a core
    PyHealth dependency) inside :mod:`pyhealth.benchmarks.pediatric_appendicitis`
    so histogram gradient boosting runs out of the box without optional
    third-party tree libraries. Defined as a standalone :class:`BaseModel`
    rather than subclassing :class:`~pyhealth.models.GradientBoostedTreeModel`
    because that base expects XGBoost/LightGBM booster byte serialization,
    native TreeSHAP hooks, and multi-field bag-of-codes layouts rather than a
    single tabular ``features`` tensor.

    Examples:
        >>> from pyhealth.benchmarks import TabularHistGBM
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> rows = [
        ...     {"patient_id": f"p{i}", "features": [float(i), float(i % 2)],
        ...      "label": int(i >= 10)}
        ...     for i in range(20)
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows, {"features": "tensor"}, {"label": "binary"}
        ... )
        >>> loader = get_dataloader(ds, batch_size=10)
        >>> gbm = TabularHistGBM(ds, max_iter=15, min_samples_leaf=2).fit(loader)
        >>> gbm(**next(iter(loader)))["y_prob"].shape
        torch.Size([10, 1])
    """

    #: Existing Trainer.train guard (pyhealth/trainer.py:247; see XGBoostModel).
    fit_outside_trainer: bool = True

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str = "features",
        max_iter: int = 150,
        max_depth: int | None = 4,
        learning_rate: float = 0.05,
        min_samples_leaf: int = 15,
        l2_regularization: float = 1.0,
        random_state: int = 42,
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1:
            raise ValueError("TabularHistGBM requires exactly one label key.")
        if not isinstance(
            self.label_processor,
            (BinaryLabelProcessor, MultiClassLabelProcessor),
        ):
            raise TypeError(
                "TabularHistGBM supports binary or multiclass labels only."
            )
        self.label_key = self.label_keys[0]
        self.feature_key = feature_key
        self.is_multiclass = isinstance(
            self.label_processor, MultiClassLabelProcessor
        )
        self.num_classes = self.label_processor.output_size()
        self.hparams = {
            "max_iter": int(max_iter),
            "max_depth": max_depth,
            "learning_rate": float(learning_rate),
            "min_samples_leaf": int(min_samples_leaf),
            "l2_regularization": float(l2_regularization),
            "early_stopping": False,
            "random_state": int(random_state),
        }
        self.estimator_: HistGradientBoostingClassifier | None = None
        self.best_n_iter_: int | None = None
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _batch_matrix(self, batch: Mapping[str, Any]) -> np.ndarray:
        feat = torch.as_tensor(batch[self.feature_key], dtype=torch.float32)
        if feat.dim() == 1:
            feat = feat.unsqueeze(0)
        return feat.detach().cpu().numpy().reshape(feat.shape[0], -1)

    def _collect_xy(
        self, loader: Iterable[dict[str, Any]]
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for batch in loader:
            xs.append(self._batch_matrix(batch))
            y_raw = torch.as_tensor(batch[self.label_key]).detach().cpu().numpy()
            ys.append(y_raw.reshape(-1).astype(np.int64))
        return np.concatenate(xs, axis=0), np.concatenate(ys, axis=0)

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
    ) -> TabularHistGBM:
        """Fit histogram gradient boosting on ``train_loader``."""
        x_tr, y_tr = self._collect_xy(train_loader)
        clf = HistGradientBoostingClassifier(**self.hparams)
        with threadpool_limits(limits=1, user_api="openmp"):
            clf.fit(x_tr, y_tr)
            self.estimator_ = clf
            self.best_n_iter_ = None
            if val_loader is not None:
                x_va, y_va = self._collect_xy(val_loader)
                seen_cls = set(clf.classes_.tolist())
                val_cls = set(np.unique(y_va).tolist())
                if (
                    x_va.shape[0] > 0
                    and len(seen_cls) >= 2
                    and val_cls <= seen_cls
                ):
                    classes = list(clf.classes_)
                    best_loss = float("inf")
                    best_step = 1
                    for step, proba in enumerate(
                        clf.staged_predict_proba(x_va), 1
                    ):
                        cur = float(log_loss(y_va, proba, labels=classes))
                        if cur < best_loss:
                            best_loss = cur
                            best_step = step
                    self.best_n_iter_ = best_step
        return self

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Predict ``{loss, y_prob, y_true, logit}`` for ``Trainer``."""
        if self.estimator_ is None:
            raise RuntimeError("Call TabularHistGBM.fit(...) before forward().")
        x_np = self._batch_matrix(kwargs)
        with threadpool_limits(limits=1, user_api="openmp"):
            if self.best_n_iter_ is not None:
                proba_full = None
                for step, cand in enumerate(
                    self.estimator_.staged_predict_proba(x_np), 1
                ):
                    proba_full = cand
                    if step >= self.best_n_iter_:
                        break
                assert proba_full is not None
            else:
                proba_full = self.estimator_.predict_proba(x_np)
        if self.is_multiclass:
            aligned = np.full(
                (x_np.shape[0], self.num_classes), 1e-6, dtype=np.float32
            )
            for idx, cls_id in enumerate(self.estimator_.classes_):
                aligned[:, int(cls_id)] = proba_full[:, idx]
            aligned /= aligned.sum(axis=1, keepdims=True)
            logits_np = np.log(np.clip(aligned, 1e-6, 1.0))
            y_prob = torch.tensor(aligned, dtype=torch.float32, device=self.device)
            logits = torch.tensor(
                logits_np, dtype=torch.float32, device=self.device
            )
        else:
            classes_list = [int(c) for c in self.estimator_.classes_]
            if 1 in classes_list:
                p1 = np.clip(
                    proba_full[:, classes_list.index(1)], 1e-6, 1.0 - 1e-6
                )
            else:
                p1 = np.full(x_np.shape[0], 1e-6, dtype=np.float64)
            logits_np = np.log(p1 / (1.0 - p1))
            y_prob = torch.tensor(
                p1, dtype=torch.float32, device=self.device
            ).unsqueeze(-1)
            logits = torch.tensor(
                logits_np, dtype=torch.float32, device=self.device
            ).unsqueeze(-1)
        out: dict[str, torch.Tensor] = {"logit": logits, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device)
            if not self.is_multiclass and y_true.dim() == 1:
                y_true = y_true.unsqueeze(-1)
            elif self.is_multiclass and y_true.dim() == 0:
                y_true = y_true.unsqueeze(0)
            out["loss"] = self.label_processor.loss(logits, y_true)
            out["y_true"] = y_true
        return out




def _json_sanitize(obj: Any) -> Any:
    """Convert non-finite floats to ``None`` and numpy scalars to Python."""
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, Mapping):
        return {str(k): _json_sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_sanitize(v) for v in obj]
    return obj


def _align_score_probs(
    pids: Sequence[str],
    ref_pids: Sequence[str],
    ref_probs: np.ndarray,
) -> np.ndarray:
    """Align reference score probabilities to ``pids`` occurrence order."""
    if list(pids) == list(ref_pids):
        return ref_probs
    buckets: dict[str, list[float]] = {}
    for pid, prob in zip(ref_pids, ref_probs.tolist()):
        buckets.setdefault(str(pid), []).append(float(prob))
    cursors: dict[str, int] = {}
    aligned = np.empty(len(pids), dtype=np.float64)
    for idx, pid in enumerate(pids):
        key = str(pid)
        pos = cursors.get(key, 0)
        if key not in buckets or pos >= len(buckets[key]):
            raise RuntimeError("Mismatched test patient split across models.")
        aligned[idx] = buckets[key][pos]
        cursors[key] = pos + 1
    return aligned


def _collect_loader_predictions(
    model: BaseModel,
    loader: Iterable[dict[str, Any]],
    *,
    is_multiclass: bool = False,
) -> tuple[np.ndarray, np.ndarray, float, list[str], list[str], list[str]]:
    """Run inference on ``loader`` without shuffling and collect metadata."""
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    losses: list[float] = []
    pids: list[str] = []
    ages: list[str] = []
    sexes: list[str] = []
    with torch.no_grad():
        for batch in loader:
            out = model(**batch)
            losses.append(float(out["loss"].item()))
            yt = out["y_true"].detach().cpu().numpy()
            yp = (
                model._predict_proba_np(batch)
                if isinstance(model, _BaseClinicalScoreModel)
                else out["y_prob"].detach().cpu().numpy()
            )
            if is_multiclass:
                ys.append(yt.reshape(-1).astype(np.int64))
                probs.append(yp.reshape(len(ys[-1]), -1).astype(np.float64))
            else:
                ys.append(yt.reshape(-1).astype(np.float64))
                probs.append(yp.reshape(-1).astype(np.float64))
            bsz = len(ys[-1])
            pids.extend(str(p) for p in batch["patient_id"])
            raw_age = batch.get("age_group")
            ages.extend(
                [str(a) for a in raw_age]
                if raw_age is not None
                else ["unknown"] * bsz
            )
            raw_sex = batch.get("sex")
            sexes.extend(
                [str(s) for s in raw_sex]
                if raw_sex is not None
                else ["unknown"] * bsz
            )
    y_all = np.concatenate(ys, axis=0)
    p_all = np.concatenate(probs, axis=0)
    mean_loss = float(sum(losses) / len(losses)) if losses else float("nan")
    return y_all, p_all, mean_loss, pids, ages, sexes


_COHORT_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _compute_data_fingerprint(
    root: Path,
    *,
    download: bool = False,
    download_ultrasound: bool = False,
) -> str:
    """Build a path-free SHA-256 cohort fingerprint for cache isolation."""
    resolved = root.expanduser().resolve()
    tab_sig = ""
    for fname in ("app_data.xlsx", "data.csv"):
        cand = resolved / fname
        if cand.is_file():
            digest = hashlib.sha256(cand.read_bytes()).hexdigest()[:16]
            tab_sig = f"{fname}:{digest}"
            break
    if not tab_sig:
        if download:
            tab_sig = "remote:uci938_csv"
        else:
            loc = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:16]
            tab_sig = f"missing:{loc}"
    us_dir = resolved / "US_Pictures"
    us_entries: list[str] = []
    if us_dir.is_dir():
        for dirpath, _, filenames in os.walk(us_dir):
            for fname in filenames:
                if fname.lower().endswith((".bmp", ".png", ".jpg", ".jpeg")):
                    fp = Path(dirpath) / fname
                    rel = fp.relative_to(us_dir).as_posix()
                    us_entries.append(f"{rel}:{fp.stat().st_size}")
    if us_entries:
        us_digest = hashlib.sha256(
            "\n".join(sorted(us_entries)).encode("utf-8")
        ).hexdigest()[:16]
        us_sig = f"{len(us_entries)}:{us_digest}"
    elif download and download_ultrasound:
        us_sig = "remote:zenodo_us"
    else:
        us_sig = "none"
    return f"tab={tab_sig}|us={us_sig}"


class PediatricAppendicitisBenchmark(Benchmark):
    """RQ6 benchmark comparing Alvarado and PAS against learned models.

    Evaluates each ``(target, model)`` pair across :class:`PatientSplit` seeds
    (default ``(42, 1337, 2024)``) on
    :class:`~pyhealth.datasets.RegensburgPediatricAppendicitisDataset`.
    Clinical scores and learned tabular/ultrasound/multimodal models are
    evaluated on identical patient splits with paired patient-bootstrap
    AUROC/AUPRC differences, published cutoff sensitivity/specificity,
    matched alert rates, decision-curve net benefit, calibration, and
    age/sex subgroup metrics. Aggregate-only ``result.json`` files (with zero
    patient IDs or host paths) are written to
    ``<output_dir>/regensburg_pediatric_appendicitis/<task>/<model>/``.

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import PediatricAppendicitisBenchmark
        >>> m = {"id": "alv", "target": "pyhealth.benchmarks.AlvaradoScoreModel"}
        >>> bench = PediatricAppendicitisBenchmark(
        ...     dataset_root="data/regensburg",
        ...     targets=["diagnosis"],
        ...     models=[m],
        ... )
        >>> bench.name, [ev.params["model_id"] for ev in bench.run_configs]
        ('pediatric_appendicitis', ['alv'])
        >>> ev0 = next(iter(bench.run_configs))
        >>> bench.run_output_dir(ev0, Path("out")).as_posix()
        'out/regensburg_pediatric_appendicitis/pediatric_appendicitis_diagnosis/alv'
    """

    def __init__(
        self,
        dataset_root: str | Path,
        targets: Sequence[str] = APPENDICITIS_TARGETS,
        models: Sequence[Mapping[str, Any]] = DEFAULT_APPENDICITIS_MODELS,
        seeds: Sequence[int] = APPENDICITIS_BENCHMARK_SEEDS,
        split_ratios: Sequence[float] = APPENDICITIS_SPLIT_RATIOS,
        management_scheme: Literal["binary", "multiclass"] = "binary",
        require_ultrasound: bool = False,
        require_scores: bool = False,
        max_views: int = 4,
        image_size: int = 64,
        batch_size: int = 32,
        epochs: int = 25,
        lr: float = 1e-3,
        weight_decay: float = 1e-3,
        n_boot: int = 1000,
        min_count: int = MIN_CELL,
        device: str = "cpu",
        download: bool = False,
        download_ultrasound: bool = False,
        cohort: str = "regensburg_pediatric_appendicitis",
        version: str = "v1",
    ) -> None:
        if not targets or any(t not in APPENDICITIS_TARGETS for t in targets):
            raise ValueError(
                f"targets must be a non-empty subset of {APPENDICITIS_TARGETS}."
            )
        if not seeds or any(
            isinstance(s, bool) or not isinstance(s, (int, np.integer))
            for s in seeds
        ):
            raise ValueError("seeds must be a non-empty sequence of integers.")
        ratios = tuple(float(r) for r in split_ratios)
        if (
            len(ratios) != 3
            or any(r <= 0.0 for r in ratios)
            or not math.isclose(math.fsum(ratios), 1.0, abs_tol=1e-6)
        ):
            raise ValueError(
                f"split_ratios must have 3 positive floats summing to 1, got {ratios}."
            )
        if management_scheme not in ("binary", "multiclass"):
            raise ValueError(
                "management_scheme must be 'binary' or 'multiclass', "
                f"got {management_scheme!r}."
            )
        if not cohort or not _COHORT_RE.fullmatch(cohort):
            raise ValueError(
                "cohort must match [A-Za-z0-9._-]+, "
                f"got {cohort!r}."
            )
        self.dataset_root = Path(dataset_root).expanduser()
        self.targets = tuple(str(t) for t in targets)
        self.models = tuple(dict(m) for m in models)
        self.seeds = tuple(int(s) for s in seeds)
        self.split_ratios = ratios
        self.management_scheme = management_scheme
        self.require_ultrasound = bool(require_ultrasound)
        self.require_scores = bool(require_scores)
        self.max_views = int(max_views)
        self.image_size = int(image_size)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.n_boot = int(n_boot)
        self.min_count = int(min_count)
        self.device = str(device)
        self.download = bool(download)
        self.download_ultrasound = bool(download_ultrasound)
        self.cohort = str(cohort)
        self.data_fingerprint = _compute_data_fingerprint(
            self.dataset_root,
            download=self.download,
            download_ultrasound=self.download_ultrasound,
        )
        self.version = str(version)
        self.run_configs = self._build_run_configs()

    def _build_run_configs(
        self,
    ) -> dict[Evaluation, tuple[str, dict[str, Any]]]:
        configs: dict[Evaluation, tuple[str, dict[str, Any]]] = {}
        for target in self.targets:
            is_mc = (
                target == "management" and self.management_scheme == "multiclass"
            )
            for model_cfg in self.models:
                if is_mc and bool(model_cfg.get("binary_only", False)):
                    continue
                allowed_targets = model_cfg.get("targets")
                if allowed_targets is not None and target not in allowed_targets:
                    continue
                feat_set = str(model_cfg.get("feature_set", "clinical_lab"))
                if target == "diagnosis" and feat_set == "all_tabular":
                    continue
                ev = Evaluation(
                    {
                        "dataset": self.cohort,
                        "data_fingerprint": self.data_fingerprint,
                        "target": target,
                        "management_scheme": (
                            self.management_scheme
                            if target == "management"
                            else "binary"
                        ),
                        "model_id": str(model_cfg["id"]),
                        "model_target": str(model_cfg["target"]),
                        "model_params": dict(model_cfg.get("params", {})),
                        "feature_set": feat_set,
                        "include_ultrasound": bool(
                            model_cfg.get("include_ultrasound", False)
                        ),
                        "require_ultrasound": self.require_ultrasound,
                        "require_scores": self.require_scores,
                        "seeds": list(self.seeds),
                        "split_ratios": list(self.split_ratios),
                        "epochs": int(model_cfg.get("epochs", self.epochs)),
                        "batch_size": self.batch_size,
                        "lr": float(model_cfg.get("lr", self.lr)),
                        "weight_decay": float(
                            model_cfg.get("weight_decay", self.weight_decay)
                        ),
                        "max_views": self.max_views,
                        "image_size": self.image_size,
                        "n_boot": self.n_boot,
                        "min_count": self.min_count,
                        "version": str(model_cfg.get("version", self.version)),
                    }
                )
                configs[ev] = (target, dict(model_cfg))
        return configs

    @property
    @override
    def name(self) -> str:
        return "pediatric_appendicitis"

    @override
    def validate_evaluations(self, evaluations: Sequence[Evaluation]) -> None:
        super().validate_evaluations(evaluations)
        unknown = [
            f"evaluations[{idx}]: unknown evaluation {ev.id}"
            for idx, ev in enumerate(evaluations)
            if ev not in self.run_configs
        ]
        if unknown:
            raise ValueError("\n".join(unknown))

    def run(
        self,
        cache_dir: str | Path | None = None,
        output_dir: str | Path | None = None,
    ) -> dict[Evaluation, Result]:
        """Run every configured ``(target, model)`` evaluation."""
        return self.evaluate(
            list(self.run_configs.keys()),
            Path(cache_dir) if cache_dir is not None else None,
            Path(output_dir) if output_dir is not None else None,
        )

    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """Directory holding ``result.json`` for ``ev``."""
        target = str(ev.params["target"])
        is_mc = (
            target == "management"
            and ev.params.get("management_scheme") == "multiclass"
        )
        task_dir = (
            "pediatric_appendicitis_management_multiclass"
            if is_mc
            else f"pediatric_appendicitis_{target}"
        )
        return (
            output_dir
            / str(ev.params["dataset"])
            / task_dir
            / str(ev.params["model_id"])
        )

    def saved(self, ev: Evaluation, output_dir: Path | None) -> Result | None:
        """Return cached ``Result`` when ``config_hash`` and ``version`` match."""
        if output_dir is None:
            return None
        path = self.run_output_dir(ev, output_dir) / "result.json"
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        if (
            data.get("status") != "success"
            or data.get("config_hash") != ev.id
            or data.get("version") != ev.params["version"]
        ):
            return None
        return Result("success", data["metrics"], data["metadata"])

    def _load_dataset(
        self, cache_dir: Path | None
    ) -> RegensburgPediatricAppendicitisDataset:
        c_str = str(cache_dir) if cache_dir is not None else None
        m_str = (
            str(Path(cache_dir) / "metadata")
            if cache_dir is not None
            else None
        )
        return RegensburgPediatricAppendicitisDataset(
            root=self.dataset_root,
            download=self.download,
            download_ultrasound=self.download_ultrasound,
            cache_dir=c_str,
            metadata_dir=m_str,
        )

    def _get_split(
        self,
        dataset: RegensburgPediatricAppendicitisDataset,
        target: str,
        feature_set: str,
        include_ultrasound: bool,
        seed: int,
        split_cache: dict[tuple[str, str, bool, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, int], tuple[list[str], list[str], list[str]]
        ],
    ) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
        key = (target, feature_set, include_ultrasound, seed)
        if key in split_cache:
            return split_cache[key]
        task_obj = PediatricAppendicitisTask(
            target=target,  # type: ignore[arg-type]
            feature_set=feature_set,  # type: ignore[arg-type]
            management_scheme=self.management_scheme,
            include_ultrasound=include_ultrasound,
            max_views=self.max_views,
            image_size=self.image_size,
            require_ultrasound=self.require_ultrasound,
            require_scores=self.require_scores,
        )
        split_obj = PatientSplit(ratios=self.split_ratios, seed=seed)
        # Re-fits train-only z-score normalizer independently per (target, tier, seed).
        train, val, test = dataset.set_task(task_obj, split=split_obj)
        overlap = check_patient_overlap(
            {
                "train": train.patient_to_index,
                "val": val.patient_to_index,
                "test": test.patient_to_index,
            }
        )
        if not overlap.passed:
            raise RuntimeError("Patient overlap detected across splits.")
        cur_pids = (
            sorted(str(p) for p in train.patient_to_index),
            sorted(str(p) for p in val.patient_to_index),
            sorted(str(p) for p in test.patient_to_index),
        )
        canon_key = (target, seed)
        if canon_key in canonical_patients:
            if canonical_patients[canon_key] != cur_pids:
                raise RuntimeError(
                    "Split patient sets diverged across feature tiers."
                )
        else:
            canonical_patients[canon_key] = cur_pids
        split_cache[key] = (train, val, test)
        return train, val, test

    def _get_reference_scores(
        self,
        dataset: RegensburgPediatricAppendicitisDataset,
        target: str,
        seed: int,
        split_cache: dict[tuple[str, str, bool, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, int], tuple[list[str], list[str], list[str]]
        ],
        ref_cache: dict[tuple[str, int], dict[str, Any]],
    ) -> dict[str, Any]:
        rkey = (target, seed)
        if rkey in ref_cache:
            return ref_cache[rkey]
        tr_s, _, te_s = self._get_split(
            dataset, target, "score_inputs", False, seed,
            split_cache, canonical_patients,
        )
        tr_loader = get_dataloader(tr_s, self.batch_size, shuffle=False)
        te_loader = get_dataloader(te_s, self.batch_size, shuffle=False)
        alv_m = AlvaradoScoreModel(tr_s).to(self.device).fit(tr_loader)
        pas_m = PediatricAppendicitisScoreModel(tr_s).to(self.device).fit(
            tr_loader
        )
        _, alv_p, _, pids, _, _ = _collect_loader_predictions(
            alv_m, te_loader, is_multiclass=False
        )
        _, pas_p, _, _, _, _ = _collect_loader_predictions(
            pas_m, te_loader, is_multiclass=False
        )
        entry = {"pids": pids, "alvarado": alv_p, "pas": pas_p}
        ref_cache[rkey] = entry
        return entry

    def _fit_model(
        self,
        model_cfg: Mapping[str, Any],
        train: SampleDataset,
        val: SampleDataset,
        seed: int,
        is_multiclass: bool,
    ) -> BaseModel:
        set_seed(seed)
        model_cls = _resolve(str(model_cfg["target"]))
        params = dict(model_cfg.get("params", {}))
        sig_params = inspect.signature(model_cls).parameters
        if "random_state" in sig_params and "random_state" not in params:
            params["random_state"] = seed
        model: BaseModel = model_cls(dataset=train, **params)
        train_loader = get_dataloader(
            train, self.batch_size, shuffle=True, seed=seed
        )
        val_loader = (
            get_dataloader(val, self.batch_size, shuffle=False)
            if len(val) > 0
            else None
        )
        if getattr(model, "fit_outside_trainer", False):
            model.to(self.device)
            model.fit(train_loader, val_loader)
            return model
        mon_metrics = (
            ["f1_macro", "accuracy"]
            if is_multiclass
            else ["roc_auc", "pr_auc"]
        )
        trainer = Trainer(
            model=model,
            metrics=mon_metrics,
            device=self.device,
            enable_logging=False,
            output_path=None,
        )
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=int(model_cfg.get("epochs", self.epochs)),
            optimizer_params={"lr": float(model_cfg.get("lr", self.lr))},
            weight_decay=float(
                model_cfg.get("weight_decay", self.weight_decay)
            ),
            monitor="loss" if val_loader is not None else None,
            monitor_criterion="min",
            load_best_model_at_last=val_loader is not None,
            keep_best_in_memory=True,
        )
        return model

    def _evaluate_one(
        self,
        ev: Evaluation,
        target: str,
        model_cfg: Mapping[str, Any],
        dataset: RegensburgPediatricAppendicitisDataset,
        split_cache: dict[tuple[str, str, bool, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, int], tuple[list[str], list[str], list[str]]
        ],
        ref_cache: dict[tuple[str, int], dict[str, Any]],
    ) -> Result:
        feat_set = str(model_cfg.get("feature_set", "clinical_lab"))
        inc_us = bool(model_cfg.get("include_ultrasound", False))
        is_mc = (
            target == "management" and self.management_scheme == "multiclass"
        )
        seed_scalars: dict[int, dict[str, float]] = {}
        seed_records: dict[str, dict[str, Any]] = {}
        for seed in self.seeds:
            train, val, test = self._get_split(
                dataset, target, feat_set, inc_us, seed,
                split_cache, canonical_patients,
            )
            model = self._fit_model(model_cfg, train, val, seed, is_mc)
            test_loader = get_dataloader(test, self.batch_size, shuffle=False)
            yt, yp, loss_val, pids, ages, sexes = _collect_loader_predictions(
                model, test_loader, is_multiclass=is_mc
            )
            scalars, details = evaluate_appendicitis_predictions(
                yt,
                yp,
                is_multiclass=is_mc,
                patient_ids=pids,
                age_groups=ages,
                sexes=sexes,
                n_boot=self.n_boot,
                seed=seed,
                min_count=self.min_count,
            )
            scalars["loss"] = float(loss_val)
            if not is_mc:
                ref = self._get_reference_scores(
                    dataset, target, seed, split_cache,
                    canonical_patients, ref_cache,
                )
                alv_ref = _align_score_probs(pids, ref["pids"], ref["alvarado"])
                pas_ref = _align_score_probs(pids, ref["pids"], ref["pas"])
                vs_alv = compare_appendicitis_models(
                    yt, yp, alv_ref, groups=pids, n_boot=self.n_boot, seed=seed
                )
                vs_pas = compare_appendicitis_models(
                    yt, yp, pas_ref, groups=pids,
                    n_boot=self.n_boot, seed=seed + 100,
                )
                scalars["roc_auc_gain_vs_alvarado"] = float(
                    vs_alv["roc_auc"]["estimate"]
                )
                scalars["pr_auc_gain_vs_alvarado"] = float(
                    vs_alv["pr_auc"]["estimate"]
                )
                scalars["roc_auc_gain_vs_pas"] = float(
                    vs_pas["roc_auc"]["estimate"]
                )
                scalars["pr_auc_gain_vs_pas"] = float(
                    vs_pas["pr_auc"]["estimate"]
                )
                details["paired_vs_scores"] = {
                    "alvarado_score": vs_alv,
                    "pas_score": vs_pas,
                }
            seed_scalars[seed] = scalars
            seed_records[str(seed)] = _json_sanitize(
                {
                    "metrics": scalars,
                    "details": details,
                    "n_train_patients": len(train.patient_to_index),
                    "n_val_patients": len(val.patient_to_index),
                    "n_test_patients": len(test.patient_to_index),
                    "n_train_samples": len(train),
                    "n_val_samples": len(val),
                    "n_test_samples": len(test),
                }
            )
            gc.collect()
        agg = summarize(list(seed_scalars.values()))
        valid_counts = {
            name: sum(
                1
                for run in seed_scalars.values()
                if math.isfinite(run.get(name, math.nan))
            )
            for name in sorted({k for run in seed_scalars.values() for k in run})
        }
        meta = _json_sanitize(
            {
                "dataset": str(ev.params["dataset"]),
                "target": target,
                "task_id": f"pediatric_appendicitis_{target}",
                "model_id": str(model_cfg["id"]),
                "config_hash": ev.id,
                "config": ev.to_dict(),
                "valid_seed_counts": valid_counts,
                "seeds": seed_records,
            }
        )
        return Result("success", agg, meta)

    @override
    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results: dict[Evaluation, Result] = {}
        dataset: RegensburgPediatricAppendicitisDataset | None = None
        split_cache: dict[tuple[str, str, bool, int], tuple[Any, Any, Any]] = {}
        canonical_patients: dict[
            tuple[str, int], tuple[list[str], list[str], list[str]]
        ] = {}
        ref_cache: dict[tuple[str, int], dict[str, Any]] = {}
        for ev in evaluations:
            target, model_cfg = self.run_configs[ev]
            if (hit := self.saved(ev, output_dir)) is not None:
                results[ev] = hit
                continue
            try:
                if dataset is None:
                    dataset = self._load_dataset(cache_dir)
                res = self._evaluate_one(
                    ev, target, model_cfg, dataset,
                    split_cache, canonical_patients, ref_cache,
                )
            except Exception as exc:
                logger.exception(
                    "[failed] %s / %s", target, model_cfg.get("id")
                )
                results[ev] = Result(
                    "failed",
                    {},
                    {"error": str(exc), "error_type": type(exc).__name__},
                )
                continue
            if output_dir is not None:
                run_dir = self.run_output_dir(ev, output_dir)
                shutil.rmtree(run_dir, ignore_errors=True)
                _write_json(
                    run_dir / "result.json",
                    _json_sanitize(
                        {
                            "status": "success",
                            "version": str(ev.params["version"]),
                            "config_hash": ev.id,
                            "metrics": res.metrics,
                            "metadata": res.metadata,
                        }
                    ),
                )
            results[ev] = res
        return results
