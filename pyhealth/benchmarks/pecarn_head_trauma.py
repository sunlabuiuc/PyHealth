"""RQ6 pediatric head trauma benchmark: decision rules vs. learned models.

Implements the RQ6 protocol (:doc:`/research/rq6_clinical_scores`) on pediatric
blunt head trauma cohorts following the PECARN TBI Public Use Dataset schema
(Kuppermann et al., *The Lancet* 2009). Compares age-stratified PECARN rules
(``<2`` years and ``>=2`` years), CATCH (Osmond et al., 2010), and CHALICE
(Dunning et al., 2006) against logistic regression, histogram gradient
boosting, and MLP models on identical :class:`~pyhealth.datasets.PatientSplit`
partitions and seeds.

All components are self-contained subclasses of
:class:`~pyhealth.benchmarks.Benchmark` and :class:`~pyhealth.models.BaseModel`
and do not modify any core framework base class.

Citations:
    - Kuppermann, N., et al. (2009). Identification of children at very low
      risk of clinically-important brain injuries after head trauma: a
      prospective cohort study. *The Lancet*, 374(9696), 1160-1170.
      https://doi.org/10.1016/S0140-6736(09)61558-0
    - Osmond, M. H., et al. (2010). CATCH: a clinical decision rule for the
      use of computed tomography in children with minor head injury.
      *CMAJ*, 182(4), 341-348. https://doi.org/10.1503/cmaj.091421
    - Dunning, J., et al. (2006). Derivation of the children's head injury
      algorithm for the prediction of important clinical events decision rule
      for head injury in children. *Archives of Disease in Childhood*,
      91(11), 885-891. https://doi.org/10.1136/adc.2005.083980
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
import shutil
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, override

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from torch import nn

from ..datasets import PatientSplit, SampleDataset, get_dataloader
from ..datasets.pecarn_head_trauma import PECARNHeadTraumaDataset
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
from ..processors import BinaryLabelProcessor
from ..tasks.pecarn_head_trauma import (
    HEAD_TRAUMA_AGE_STRATA,
    HEAD_TRAUMA_TARGETS,
    PECARN_NOT_APPLICABLE_CODE,
    PECARN_PREVERBAL_CODE,
    PECARNHeadTraumaTask,
    _decode_age_months,
    _decode_age_two_plus,
    _to_code,
    _to_float,
    _to_pecarn_binary,
)
from ..trainer import Trainer
from ..utils import set_seed
from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .leakage import check_patient_overlap
from .model import _write_json, summarize
from .pediatric_appendicitis import TabularHistGBM

logger = logging.getLogger(__name__)

HEAD_TRAUMA_BENCHMARK_SEEDS: tuple[int, ...] = (42, 1337, 2024)
HEAD_TRAUMA_SPLIT_RATIOS: tuple[float, float, float] = (0.7, 0.1, 0.2)
HEAD_TRAUMA_RISK_CUTOFFS: tuple[float, ...] = (0.005, 0.01, 0.02, 0.05)
HEAD_TRAUMA_ALERT_RATES: tuple[float, ...] = (0.10, 0.25, 0.45)
HEAD_TRAUMA_NET_BENEFIT_THRESHOLDS: tuple[float, ...] = (
    0.005,
    0.01,
    0.02,
    0.03,
    0.05,
    0.10,
)

#: Published ciTBI risk estimates per PECARN risk tier (Kuppermann et al., 2009, Fig. 3).
PECARN_PUBLISHED_PRIORS: dict[str, dict[int, float]] = {
    "under_2": {0: 0.0002, 1: 0.009, 2: 0.044},
    "two_plus": {0: 0.0005, 1: 0.009, 2: 0.043},
}


def _lookup(items: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in items:
            return items[key]
    return None


def _resolve_age_stratum(items: Mapping[str, Any]) -> tuple[str, float]:
    age_months = _decode_age_months(items)
    age_two_plus = _decode_age_two_plus(items, age_months)
    if age_two_plus == 0.0:
        return "under_2", age_months
    if age_two_plus == 1.0:
        return "two_plus", age_months
    return "unknown", age_months


def compute_pecarn_risk(
    items: Mapping[str, Any],
    *,
    include_unclear_sfx: bool = True,
) -> dict[str, Any]:
    """Evaluate the age-stratified PECARN pediatric head-trauma decision rules.

    Source:
        Kuppermann, N., et al. (2009). Identification of children at very low
        risk of clinically-important brain injuries after head trauma: a
        prospective cohort study. *The Lancet*, 374(9696), 1160-1170, Fig. 3.
        https://doi.org/10.1016/S0140-6736(09)61558-0

    For children ``< 2`` years:
        - High risk (tier 2, published ciTBI risk 4.4%): ``GCSTotal <= 14``,
          ``AMS == 1``, or palpable skull fracture (``SFxPalp == 1``, or also
          unclear ``SFxPalp == 2`` when ``include_unclear_sfx=True``).
        - Intermediate risk (tier 1, 0.9%): non-frontal scalp hematoma
          (``HemaLoc in {2, 3}``), LOC ``>= 5 s`` (``LocLen in {2, 3, 4}``),
          severe mechanism (``High_impact_InjSev == 3``), or not acting
          normally per parent (``ActNorm == 0``).
        - Very low risk (tier 0, <0.02%): none of the above.

    For children ``>= 2`` years:
        - High risk (tier 2, published ciTBI risk 4.3%): ``GCSTotal <= 14``,
          ``AMS == 1``, or signs of basilar skull fracture (``SFxBas == 1``).
        - Intermediate risk (tier 1, 0.9%): any history of LOC
          (``LOCSeparate in {1, 2}``), vomiting (``Vomit == 1``), severe
          mechanism (``High_impact_InjSev == 3``), or severe headache
          (``HASeverity == 3``).
        - Very low risk (tier 0, <0.05%): none of the above.

    Args:
        items: Mapping of unnormalized PECARN PUD clinical fields.
        include_unclear_sfx: Treat ``SFxPalp == 2`` (unclear palpable skull
            fracture) as high risk for ``< 2`` years (default ``True``,
            matching Kuppermann et al., 2009).

    Returns:
        Dictionary with keys ``age_stratum``, ``tier`` (``0``, ``1``, ``2``,
        or ``None``), ``risk_group``, ``published_risk``, ``high_risk_factors``,
        and ``intermediate_risk_factors``.

    Examples:
        >>> from pyhealth.benchmarks import compute_pecarn_risk
        >>> infant_low = {
        ...     "AgeInMonth": 10, "GCSTotal": 15, "AMS": 0, "SFxPalp": 0,
        ...     "Hema": 1, "HemaLoc": 1, "LOCSeparate": 0, "LocLen": 92,
        ...     "High_impact_InjSev": 1, "ActNorm": 1,
        ... }
        >>> res = compute_pecarn_risk(infant_low)
        >>> res["tier"], res["risk_group"]
        (0, 'very_low')
        >>> child_high = {
        ...     "AgeInMonth": 84, "GCSTotal": 15, "AMS": 0, "SFxBas": 1,
        ...     "LOCSeparate": 0, "Vomit": 0, "High_impact_InjSev": 1,
        ...     "HA_verb": 0, "HASeverity": 92,
        ... }
        >>> compute_pecarn_risk(child_high)["tier"]
        2
    """
    stratum, _ = _resolve_age_stratum(items)
    if stratum == "unknown":
        return {
            "age_stratum": "unknown",
            "tier": None,
            "risk_group": "unknown",
            "published_risk": float("nan"),
            "high_risk_factors": (),
            "intermediate_risk_factors": (),
        }

    observed = False
    high_factors: list[str] = []
    inter_factors: list[str] = []

    gcs = _to_float(_lookup(items, "GCSTotal", "gcs_total"))
    if math.isfinite(gcs) and 3.0 <= gcs <= 15.0:
        observed = True
        if gcs <= 14.0:
            high_factors.append("gcs_le_14")

    ams = _to_pecarn_binary(_lookup(items, "AMS", "ams"))
    if not math.isnan(ams):
        observed = True
        if ams >= 0.5:
            high_factors.append("ams")

    inj_code = _to_code(_lookup(items, "High_impact_InjSev", "high_impact_inj_sev"))
    if inj_code in (1, 2, 3):
        observed = True
        if inj_code == 3:
            inter_factors.append("severe_mechanism")

    loc_code = _to_code(_lookup(items, "LOCSeparate", "loc_separate"))
    loc_len_code = _to_code(_lookup(items, "LocLen", "loc_len"))

    if stratum == "under_2":
        sfx_palp_code = _to_code(_lookup(items, "SFxPalp", "sfx_palp"))
        if sfx_palp_code in (0, 1, 2):
            observed = True
            if sfx_palp_code == 1 or (include_unclear_sfx and sfx_palp_code == 2):
                high_factors.append("palpable_skull_fracture")

        hema = _to_pecarn_binary(_lookup(items, "Hema", "hema"))
        hema_loc = _to_code(_lookup(items, "HemaLoc", "hema_loc"))
        if not math.isnan(hema) or hema_loc in (1, 2, 3):
            observed = True
        if hema != 0.0 and hema_loc in (2, 3):
            inter_factors.append("non_frontal_hematoma")

        if loc_code in (0, 1, 2) or loc_len_code in (1, 2, 3, 4):
            observed = True
        if loc_code != 0 and loc_len_code in (2, 3, 4):
            inter_factors.append("loc_ge_5s")

        act_norm = _to_pecarn_binary(_lookup(items, "ActNorm", "act_norm"))
        if not math.isnan(act_norm):
            observed = True
            if act_norm < 0.5:
                inter_factors.append("not_acting_normally")
    else:
        sfx_bas = _to_pecarn_binary(_lookup(items, "SFxBas", "sfx_bas"))
        if not math.isnan(sfx_bas):
            observed = True
            if sfx_bas >= 0.5:
                high_factors.append("basilar_skull_fracture")

        if loc_code in (0, 1, 2):
            observed = True
            if loc_code in (1, 2):
                inter_factors.append("any_loc")

        vomit = _to_pecarn_binary(_lookup(items, "Vomit", "vomit"))
        if not math.isnan(vomit):
            observed = True
            if vomit >= 0.5:
                inter_factors.append("vomiting")

        ha_code = _to_code(_lookup(items, "HA_verb", "ha_verb"))
        ha_sev = _to_code(_lookup(items, "HASeverity", "ha_severity"))
        if ha_code in (0, 1, PECARN_PREVERBAL_CODE) or ha_sev in (1, 2, 3):
            observed = True
        if ha_code not in (0, PECARN_PREVERBAL_CODE) and ha_sev == 3:
            inter_factors.append("severe_headache")

    if not observed:
        return {
            "age_stratum": stratum,
            "tier": None,
            "risk_group": "unknown",
            "published_risk": float("nan"),
            "high_risk_factors": (),
            "intermediate_risk_factors": (),
        }

    if high_factors:
        tier = 2
        risk_group = "high"
    elif inter_factors:
        tier = 1
        risk_group = "intermediate"
    else:
        tier = 0
        risk_group = "very_low"

    return {
        "age_stratum": stratum,
        "tier": tier,
        "risk_group": risk_group,
        "published_risk": PECARN_PUBLISHED_PRIORS[stratum][tier],
        "high_risk_factors": tuple(high_factors),
        "intermediate_risk_factors": tuple(inter_factors),
    }


def compute_pecarn_tier(
    items: Mapping[str, Any],
    *,
    include_unclear_sfx: bool = True,
) -> float:
    """Return numeric PECARN risk tier (``0.0`` very low, ``1.0`` intermediate, ``2.0`` high).

    Returns ``NaN`` when age stratum or all rule inputs are missing.

    Examples:
        >>> from pyhealth.benchmarks import compute_pecarn_tier
        >>> compute_pecarn_tier({
        ...     "AgeInMonth": 18, "GCSTotal": 15, "AMS": 0, "SFxPalp": 0,
        ...     "Hema": 1, "HemaLoc": 2, "LOCSeparate": 0, "ActNorm": 1,
        ...     "High_impact_InjSev": 1,
        ... })
        1.0
    """
    tier = compute_pecarn_risk(items, include_unclear_sfx=include_unclear_sfx)["tier"]
    return float(tier) if tier is not None else float("nan")


def compute_catch_tier(items: Mapping[str, Any]) -> float:
    """Compute the CATCH risk tier (Osmond et al., 2010) from PECARN PUD fields.

    Source:
        Osmond, M. H., et al. (2010). CATCH: a clinical decision rule for the
        use of computed tomography in children with minor head injury.
        *CMAJ*, 182(4), 341-348. https://doi.org/10.1503/cmaj.091421

    Note:
        CATCH was derived on children aged 0 to 16 years with GCS 13 to 15 who
        presented within 24 hours with specific minor-injury inclusion criteria.
        In this benchmark, ``compute_catch_tier`` and :class:`CATCHRuleModel`
        score all PECARN encounters (under 18 years) without an age or clinical
        entry gate so all rules are evaluated on the exact same cohort.

    Variable mapping on PECARN PUD fields (documented proxies):
        - High-risk factors (tier ``2.0``, need for neurological intervention):
          1. ``GCSTotal < 15`` (ED arrival GCS proxy for GCS < 15 at 2 hours)
          2. ``SFxPalp == 1`` or ``SFxPalpDep == 1`` (suspected open/depressed skull fracture)
          3. ``HASeverity == 3`` (severe headache proxy for history of worsening headache)
          4. ``AMSAgitated == 1`` (agitation proxy for irritability on examination)
        - Medium-risk factors (tier ``1.0``, brain injury on CT):
          5. ``SFxBas == 1`` (any sign of basal skull fracture)
          6. ``Hema == 1`` and ``HemaSize == 3`` (large scalp hematoma proxy for large, boggy hematoma)
          7. ``High_impact_InjSev == 3`` (dangerous mechanism of injury)
        - Low risk (tier ``0.0``): none present when at least one input is observed.

    Examples:
        >>> from pyhealth.benchmarks import compute_catch_tier
        >>> compute_catch_tier({
        ...     "GCSTotal": 15, "SFxPalp": 0, "SFxBas": 1,
        ...     "Hema": 0, "High_impact_InjSev": 1, "AMSAgitated": 0,
        ...     "HA_verb": 0, "HASeverity": 92,
        ... })
        1.0
    """
    observed = False
    high = False
    medium = False

    gcs = _to_float(_lookup(items, "GCSTotal", "gcs_total"))
    if math.isfinite(gcs) and 3.0 <= gcs <= 15.0:
        observed = True
        if gcs < 15.0:
            high = True

    sfx_palp = _to_code(_lookup(items, "SFxPalp", "sfx_palp"))
    sfx_dep = _to_pecarn_binary(
        _lookup(items, "SFxPalpDep", "sfx_palp_dep"),
        not_applicable_value=0.0,
    )
    if sfx_palp in (0, 1, 2) or not math.isnan(sfx_dep):
        observed = True
        if sfx_palp == 1 or sfx_dep >= 0.5:
            high = True

    ha_code = _to_code(_lookup(items, "HA_verb", "ha_verb"))
    ha_sev = _to_code(_lookup(items, "HASeverity", "ha_severity"))
    if ha_code in (0, 1, PECARN_PREVERBAL_CODE) or ha_sev in (1, 2, 3):
        observed = True
        if ha_code not in (0, PECARN_PREVERBAL_CODE) and ha_sev == 3:
            high = True

    ams_ag = _to_pecarn_binary(
        _lookup(items, "AMSAgitated", "ams_agitated"),
        not_applicable_value=0.0,
    )
    if not math.isnan(ams_ag):
        observed = True
        if ams_ag >= 0.5:
            high = True

    sfx_bas = _to_pecarn_binary(_lookup(items, "SFxBas", "sfx_bas"))
    if not math.isnan(sfx_bas):
        observed = True
        if sfx_bas >= 0.5:
            medium = True

    hema = _to_pecarn_binary(_lookup(items, "Hema", "hema"))
    hema_size = _to_code(_lookup(items, "HemaSize", "hema_size"))
    if not math.isnan(hema) or hema_size in (1, 2, 3):
        observed = True
        if hema != 0.0 and hema_size == 3:
            medium = True

    inj_code = _to_code(_lookup(items, "High_impact_InjSev", "high_impact_inj_sev"))
    if inj_code in (1, 2, 3):
        observed = True
        if inj_code == 3:
            medium = True

    if not observed:
        return float("nan")
    if high:
        return 2.0
    if medium:
        return 1.0
    return 0.0


def compute_chalice_flag(items: Mapping[str, Any]) -> float:
    """Compute the CHALICE binary CT-indication flag (Dunning et al., 2006).

    Source:
        Dunning, J., et al. (2006). Derivation of the children's head injury
        algorithm for the prediction of important clinical events decision rule
        for head injury in children. *Archives of Disease in Childhood*,
        91(11), 885-891. https://doi.org/10.1136/adc.2005.083980

    Variable mapping on PECARN PUD fields (documented proxies/omissions):
        - Positive (``1.0``, CT indicated) when any mapped criterion holds:
          1. Witnessed LOC ``> 5`` min (``LocLen == 4`` with ``LOCSeparate != 0``)
          2. History of amnesia (``Amnesia_verb == 1`` proxy for amnesia ``> 5`` min)
          3. Abnormal drowsiness (``AMSSleep == 1``)
          4. ``>= 3`` vomiting episodes (``Vomit != 0`` and ``VomitNbr == 3``)
          5. Post-traumatic seizure (``Seiz == 1``)
          6. ``GCSTotal < 14``, or ``GCSTotal < 15`` if age ``< 1`` year
          7. Suspected penetrating/depressed skull injury or tense fontanelle
             (``SFxPalp == 1``, ``SFxPalpDep == 1``, or ``FontBulg == 1``)
          8. Signs of basal skull fracture (``SFxBas == 1``)
          9. Focal neurological deficit (``NeuroD == 1``)
          10. Large scalp hematoma (``HemaSize == 3``) in infant ``< 1`` year
              (proxy for bruise/swelling/laceration ``> 5`` cm)
          11. High-impact mechanism (``High_impact_InjSev == 3`` proxy for
              high-speed RTA, fall ``> 3`` m, or high-speed projectile)
        - Suspicion of non-accidental injury is not recorded in the PECARN PUD
          and is therefore omitted.

    Examples:
        >>> from pyhealth.benchmarks import compute_chalice_flag
        >>> compute_chalice_flag({
        ...     "AgeInMonth": 8, "GCSTotal": 14, "Vomit": 0, "Seiz": 0,
        ... })
        1.0
        >>> compute_chalice_flag({
        ...     "AgeInMonth": 60, "GCSTotal": 15, "Vomit": 1, "VomitNbr": 1,
        ...     "Seiz": 0, "SFxBas": 0, "SFxPalp": 0, "NeuroD": 0,
        ...     "High_impact_InjSev": 1, "LOCSeparate": 0, "LocLen": 92,
        ...     "AMSSleep": 0, "Amnesia_verb": 0, "FontBulg": 0,
        ... })
        0.0
    """
    observed = False
    positive = False

    age_months = _decode_age_months(items)
    under_1y = math.isfinite(age_months) and age_months < 12.0

    gcs = _to_float(_lookup(items, "GCSTotal", "gcs_total"))
    if math.isfinite(gcs) and 3.0 <= gcs <= 15.0:
        observed = True
        if gcs < 14.0 or (under_1y and gcs < 15.0):
            positive = True

    loc_code = _to_code(_lookup(items, "LOCSeparate", "loc_separate"))
    loc_len = _to_code(_lookup(items, "LocLen", "loc_len"))
    if loc_code in (0, 1, 2) or loc_len in (1, 2, 3, 4):
        observed = True
        if loc_code != 0 and loc_len == 4:
            positive = True

    amnesia = _to_pecarn_binary(
        _lookup(items, "Amnesia_verb", "amnesia_verb"),
        preverbal_value=0.0,
    )
    if not math.isnan(amnesia):
        observed = True
        if amnesia >= 0.5:
            positive = True

    ams_sleep = _to_pecarn_binary(
        _lookup(items, "AMSSleep", "ams_sleep"),
        not_applicable_value=0.0,
    )
    if not math.isnan(ams_sleep):
        observed = True
        if ams_sleep >= 0.5:
            positive = True

    vomit = _to_pecarn_binary(_lookup(items, "Vomit", "vomit"))
    vomit_nbr = _to_code(_lookup(items, "VomitNbr", "vomit_nbr"))
    if not math.isnan(vomit) or vomit_nbr in (1, 2, 3, PECARN_NOT_APPLICABLE_CODE):
        observed = True
        if vomit != 0.0 and vomit_nbr == 3:
            positive = True

    seiz = _to_pecarn_binary(_lookup(items, "Seiz", "seiz"))
    if not math.isnan(seiz):
        observed = True
        if seiz >= 0.5:
            positive = True

    sfx_palp = _to_code(_lookup(items, "SFxPalp", "sfx_palp"))
    sfx_dep = _to_pecarn_binary(
        _lookup(items, "SFxPalpDep", "sfx_palp_dep"),
        not_applicable_value=0.0,
    )
    font_bulg = _to_pecarn_binary(_lookup(items, "FontBulg", "font_bulg"))
    if sfx_palp in (0, 1, 2) or not math.isnan(sfx_dep) or not math.isnan(font_bulg):
        observed = True
        if sfx_palp == 1 or sfx_dep >= 0.5 or font_bulg >= 0.5:
            positive = True

    sfx_bas = _to_pecarn_binary(_lookup(items, "SFxBas", "sfx_bas"))
    if not math.isnan(sfx_bas):
        observed = True
        if sfx_bas >= 0.5:
            positive = True

    neuro_d = _to_pecarn_binary(_lookup(items, "NeuroD", "neuro_d"))
    if not math.isnan(neuro_d):
        observed = True
        if neuro_d >= 0.5:
            positive = True

    hema = _to_pecarn_binary(_lookup(items, "Hema", "hema"))
    hema_size = _to_code(_lookup(items, "HemaSize", "hema_size"))
    if not math.isnan(hema) or hema_size in (1, 2, 3):
        observed = True
        if under_1y and hema != 0.0 and hema_size == 3:
            positive = True

    inj_code = _to_code(_lookup(items, "High_impact_InjSev", "high_impact_inj_sev"))
    if inj_code in (1, 2, 3):
        observed = True
        if inj_code == 3:
            positive = True

    if not observed:
        return float("nan")
    return 1.0 if positive else 0.0


def _prob_to_logit(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class _BaseHeadTraumaRuleModel(BaseModel):
    """Shared BaseModel wrapper for pediatric head-trauma clinical rules."""

    #: Existing Trainer.train guard (pyhealth/trainer.py; see XGBoostModel).
    fit_outside_trainer: bool = True
    default_missing_prob: float = 0.009

    def __init__(
        self,
        dataset: SampleDataset,
        calibration: Literal["none", "platt"] = "none",
    ) -> None:
        super().__init__(dataset)
        if len(self.label_keys) != 1 or not isinstance(
            self.label_processor, BinaryLabelProcessor
        ):
            raise ValueError(
                f"{type(self).__name__} requires a single binary label."
            )
        if calibration not in ("none", "platt"):
            raise ValueError(
                f"calibration must be 'none' or 'platt', got {calibration!r}."
            )
        self.label_key = self.label_keys[0]
        self.calibration = calibration
        self.missing_prob_: float = float(self.default_missing_prob)
        self.missing_tier_: float = 0.0
        self._platt: SklearnLogisticRegression | None = None
        self._dummy = nn.Parameter(torch.zeros(1), requires_grad=False)

    def _score_row(self, items: Mapping[str, Any]) -> tuple[float, float]:
        """Return ``(tier, published_prior_prob)`` for one raw clinical row."""
        raise NotImplementedError

    def _extract_batch(
        self, kwargs: Mapping[str, Any]
    ) -> tuple[np.ndarray, np.ndarray]:
        raw_items = kwargs.get("rule_items")
        if isinstance(raw_items, Mapping):
            raw_items = [raw_items]
        if raw_items is not None:
            n = len(raw_items)
        else:
            first_feat = kwargs[self.feature_keys[0]]
            n = int(first_feat.shape[0])
        tiers = np.full(n, np.nan, dtype=np.float64)
        priors = np.full(n, np.nan, dtype=np.float64)
        if raw_items is not None:
            for idx in range(n):
                if isinstance(raw_items[idx], Mapping):
                    tier, prob = self._score_row(raw_items[idx])
                    tiers[idx] = tier
                    priors[idx] = prob
        return tiers, priors

    def _calibration_feature(
        self, tiers: np.ndarray, priors: np.ndarray
    ) -> np.ndarray:
        """Build 1D feature vector for train-only Platt recalibration."""
        del priors
        filled = np.where(np.isnan(tiers), self.missing_tier_, tiers)
        return filled.reshape(-1, 1)

    def fit(
        self,
        train_loader: Iterable[dict[str, Any]],
        val_loader: Iterable[dict[str, Any]] | None = None,
    ) -> _BaseHeadTraumaRuleModel:
        """Fit missing-row fallback and optional train-only Platt calibration."""
        del val_loader
        self._platt = None
        all_tiers: list[np.ndarray] = []
        all_priors: list[np.ndarray] = []
        all_y: list[np.ndarray] = []
        for batch in train_loader:
            tiers, priors = self._extract_batch(batch)
            all_tiers.append(tiers)
            all_priors.append(priors)
            y_t = torch.as_tensor(batch[self.label_key]).detach().cpu().numpy().ravel()
            all_y.append(y_t.astype(np.int64))
        if not all_priors:
            return self
        t_vec = np.concatenate(all_tiers)
        p_vec = np.concatenate(all_priors)
        y_vec = np.concatenate(all_y)
        obs_t = t_vec[~np.isnan(t_vec)]
        if obs_t.size > 0:
            self.missing_tier_ = float(np.median(obs_t))
        obs_p = p_vec[~np.isnan(p_vec)]
        if obs_p.size > 0:
            self.missing_prob_ = float(np.median(obs_p))
        if self.calibration == "platt" and np.unique(y_vec).size >= 2:
            x_cal = self._calibration_feature(t_vec, p_vec)
            clf = SklearnLogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
            clf.fit(x_cal, y_vec)
            self._platt = clf
        return self

    def _predict_proba_np(self, kwargs: Mapping[str, Any]) -> np.ndarray:
        tiers, priors = self._extract_batch(kwargs)
        filled = np.where(np.isnan(priors), self.missing_prob_, priors)
        if self.calibration == "platt" and self._platt is not None:
            x_cal = self._calibration_feature(tiers, priors)
            return np.asarray(
                self._platt.predict_proba(x_cal)[:, 1], dtype=np.float64
            )
        return np.asarray(np.clip(filled, 0.0, 1.0), dtype=np.float64)

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Map rule predictions to ``{loss, y_prob, y_true, logit}``."""
        probs_np = self._predict_proba_np(kwargs)
        logits_np = _prob_to_logit(probs_np)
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


class PECARNRuleModel(_BaseHeadTraumaRuleModel):
    """Rule-based PECARN age-stratified pediatric head-trauma model.

    Citation:
        Kuppermann, N., et al. (2009). *The Lancet*, 374(9696), 1160-1170.
        https://doi.org/10.1016/S0140-6736(09)61558-0

    With ``calibration='none'``, each encounter maps to its published Kuppermann
    et al. (2009) Figure 3 ciTBI risk tier (``0.0002 / 0.009 / 0.044`` for
    ``<2`` years; ``0.0005 / 0.009 / 0.043`` for ``>=2`` years). Under this
    calibration, probability thresholds ``0.005`` and ``0.02`` isolate exact
    PECARN rule-positive (non-very-low-risk, tier ``>= 1``) and high-risk
    (CT recommended, tier ``2``) operating points, respectively.

    Args:
        dataset: SampleDataset with binary labels and raw ``rule_items``.
        calibration: ``'none'`` (published Kuppermann priors) or ``'platt'``
            (train-only logistic recalibration on log-odds).
        include_unclear_sfx: Treat unclear palpable skull fracture
            (``SFxPalp == 2``) as high risk for ``< 2`` years (default ``True``).

    Examples:
        >>> from pyhealth.benchmarks import PECARNRuleModel
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rows = [
        ...     {
        ...         "patient_id": "p0", "features": [0.0], "label": 0,
        ...         "rule_items": {
        ...             "AgeInMonth": 12, "GCSTotal": 15, "AMS": 0,
        ...             "SFxPalp": 0, "Hema": 0, "HemaLoc": 92,
        ...             "LOCSeparate": 0, "LocLen": 92,
        ...             "High_impact_InjSev": 1, "ActNorm": 1,
        ...         },
        ...     },
        ...     {
        ...         "patient_id": "p1", "features": [1.0], "label": 1,
        ...         "rule_items": {
        ...             "AgeInMonth": 12, "GCSTotal": 14, "AMS": 1,
        ...             "SFxPalp": 0, "Hema": 0, "HemaLoc": 92,
        ...             "LOCSeparate": 0, "LocLen": 92,
        ...             "High_impact_InjSev": 1, "ActNorm": 0,
        ...         },
        ...     },
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows, input_schema={"features": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = PECARNRuleModel(ds)
        >>> probs = model(rule_items=[r["rule_items"] for r in rows])["y_prob"]
        >>> [round(float(x), 4) for x in probs.ravel()]
        [0.0002, 0.044]
    """

    def __init__(
        self,
        dataset: SampleDataset,
        calibration: Literal["none", "platt"] = "none",
        include_unclear_sfx: bool = True,
    ) -> None:
        super().__init__(dataset=dataset, calibration=calibration)
        self.include_unclear_sfx = bool(include_unclear_sfx)

    def _calibration_feature(
        self, tiers: np.ndarray, priors: np.ndarray
    ) -> np.ndarray:
        del tiers
        filled = np.where(np.isnan(priors), self.missing_prob_, priors)
        return _prob_to_logit(filled).reshape(-1, 1)

    def _score_row(self, items: Mapping[str, Any]) -> tuple[float, float]:
        res = compute_pecarn_risk(
            items, include_unclear_sfx=self.include_unclear_sfx
        )
        tier = float(res["tier"]) if res["tier"] is not None else float("nan")
        return tier, float(res["published_risk"])


class CATCHRuleModel(_BaseHeadTraumaRuleModel):
    """Rule-based CATCH pediatric head-trauma model (Osmond et al., 2010).

    Citation:
        Osmond, M. H., et al. (2010). *CMAJ*, 182(4), 341-348.
        https://doi.org/10.1503/cmaj.091421

    With ``calibration='none'``, outputs normalized rule tier ``tier / 2.0``
    (``0.0`` low, ``0.5`` medium, ``1.0`` high). Pass ``calibration='platt'``
    for train-only logistic recalibration onto the cohort's risk scale.

    Examples:
        >>> from pyhealth.benchmarks import CATCHRuleModel
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rows = [
        ...     {
        ...         "patient_id": "p0", "features": [0.0], "label": 0,
        ...         "rule_items": {"GCSTotal": 15, "SFxPalp": 0, "SFxBas": 0},
        ...     },
        ...     {
        ...         "patient_id": "p1", "features": [1.0], "label": 1,
        ...         "rule_items": {"GCSTotal": 14, "SFxPalp": 0, "SFxBas": 0},
        ...     },
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows, input_schema={"features": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = CATCHRuleModel(ds)
        >>> [round(float(x), 1) for x in model(
        ...     rule_items=[r["rule_items"] for r in rows]
        ... )["y_prob"].ravel()]
        [0.0, 1.0]
    """

    default_missing_prob: float = 0.0

    def _score_row(self, items: Mapping[str, Any]) -> tuple[float, float]:
        tier = compute_catch_tier(items)
        if math.isnan(tier):
            return float("nan"), float("nan")
        return tier, tier / 2.0


class CHALICERuleModel(_BaseHeadTraumaRuleModel):
    """Rule-based CHALICE pediatric head-trauma model (Dunning et al., 2006).

    Citation:
        Dunning, J., et al. (2006). *Arch Dis Child*, 91(11), 885-891.
        https://doi.org/10.1136/adc.2005.083980

    With ``calibration='none'``, outputs the exact binary CT-indication flag
    (``0.0`` or ``1.0``). Pass ``calibration='platt'`` for train-only logistic
    recalibration onto the cohort's risk scale.

    Examples:
        >>> from pyhealth.benchmarks import CHALICERuleModel
        >>> from pyhealth.datasets import create_sample_dataset
        >>> rows = [
        ...     {
        ...         "patient_id": "p0", "features": [0.0], "label": 0,
        ...         "rule_items": {"AgeInMonth": 48, "GCSTotal": 15, "Seiz": 0},
        ...     },
        ...     {
        ...         "patient_id": "p1", "features": [1.0], "label": 1,
        ...         "rule_items": {"AgeInMonth": 48, "GCSTotal": 15, "Seiz": 1},
        ...     },
        ... ]
        >>> ds = create_sample_dataset(
        ...     rows, input_schema={"features": "tensor"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> model = CHALICERuleModel(ds)
        >>> [round(float(x), 1) for x in model(
        ...     rule_items=[r["rule_items"] for r in rows]
        ... )["y_prob"].ravel()]
        [0.0, 1.0]
    """

    default_missing_prob: float = 0.0

    def _score_row(self, items: Mapping[str, Any]) -> tuple[float, float]:
        flag = compute_chalice_flag(items)
        if math.isnan(flag):
            return float("nan"), float("nan")
        return flag, flag


def _json_sanitize(obj: Any) -> Any:
    """Convert non-finite floats to ``None`` and numpy scalars to Python types."""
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


def _align_rule_probs(
    pids: Sequence[str],
    ref_pids: Sequence[str],
    ref_probs: np.ndarray,
) -> np.ndarray:
    """Align reference rule probabilities to ``pids`` occurrence order."""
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


def _cutoff_operating_metrics(
    y_true: Sequence[float],
    y_prob: Sequence[float],
    cutoffs: Sequence[float] = HEAD_TRAUMA_RISK_CUTOFFS,
    min_count: int = MIN_CELL,
    groups: Sequence[Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute sensitivity, specificity, PPV, NPV, F1 and flag rate at risk cutoffs."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_prob, dtype=float).ravel()
    if len(yt) != len(yp):
        raise ValueError("y_true and y_prob must have identical length.")
    ids = None if groups is None else np.asarray(groups)
    if ids is not None and len(ids) != len(yt):
        raise ValueError("groups must match y_true length.")

    pos_mask = yt == 1
    neg_mask = ~pos_mask
    n_pos = int(pos_mask.sum()) if ids is None else len(set(ids[pos_mask].tolist()))
    n_neg = int(neg_mask.sum()) if ids is None else len(set(ids[neg_mask].tolist()))
    enough = min(n_pos, n_neg) >= int(min_count)

    out: dict[str, dict[str, Any]] = {}
    for raw_c in cutoffs:
        c = float(raw_c)
        if not 0.0 <= c <= 1.0:
            raise ValueError(f"cutoff must lie in [0, 1], got {c}.")
        key = f"{c:g}"
        if not enough:
            out[key] = {"cutoff": c, "suppressed": True}
            continue
        act = yp >= c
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


def compare_head_trauma_models(
    y_true: Sequence[float],
    y_prob_model: Sequence[float],
    y_prob_rule: Sequence[float],
    groups: Sequence[Any] | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Paired patient-bootstrap AUROC and AUPRC deltas (model minus rule).

    Examples:
        >>> from pyhealth.benchmarks.pecarn_head_trauma import (
        ...     compare_head_trauma_models,
        ... )
        >>> y = [0, 0, 1, 1, 0, 1, 0, 1]
        >>> diff = compare_head_trauma_models(
        ...     y, [0.01, 0.02, 0.40, 0.35, 0.01, 0.50, 0.02, 0.60],
        ...     [0.009, 0.009, 0.009, 0.044, 0.009, 0.009, 0.009, 0.044],
        ...     n_boot=100,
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
            y_true,
            y_prob_model,
            y_prob_rule,
            "roc_auc",
            groups=groups,
            n_boot=n_boot,
            seed=seed,
        ),
        "pr_auc": paired_bootstrap_diff(
            y_true,
            y_prob_model,
            y_prob_rule,
            "pr_auc",
            groups=groups,
            n_boot=n_boot,
            seed=seed + 1,
        ),
    }


def evaluate_head_trauma_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    patient_ids: Sequence[str] | None = None,
    age_groups: Sequence[str] | None = None,
    age_strata: Sequence[str] | None = None,
    sexes: Sequence[str] | None = None,
    cutoffs: Sequence[float] = HEAD_TRAUMA_RISK_CUTOFFS,
    alert_rates: Sequence[float] = HEAD_TRAUMA_ALERT_RATES,
    nb_thresholds: Sequence[float] = HEAD_TRAUMA_NET_BENEFIT_THRESHOLDS,
    n_boot: int = 1000,
    seed: int = 42,
    min_count: int = MIN_CELL,
) -> tuple[dict[str, float], dict[str, Any]]:
    """Compute RQ6 scalar metrics and structured clinical summaries.

    Reports AUROC/AUPRC with patient-bootstrap CIs, Brier score, sensitivity,
    specificity, PPV, NPV and flag rate at published risk cutoffs, matched
    alert-rate operating metrics, decision-curve net benefit, calibration bins,
    and age-group / age-stratum / sex subgroup metrics with small-cell
    suppression (``min_count``). Never emits patient IDs; small cells below
    ``min_count`` are suppressed, while aggregate counts (such as ``n_flagged``
    and bin ``n``) are reported only for cells at or above ``min_count``. When
    interpreting Brier score and calibration bins, note that uncalibrated
    :class:`CATCHRuleModel` and :class:`CHALICERuleModel`
    (``calibration="none"``) emit tier-based scores rather than calibrated
    probabilities.

    Examples:
        >>> import numpy as np
        >>> from pyhealth.benchmarks.pecarn_head_trauma import (
        ...     evaluate_head_trauma_predictions,
        ... )
        >>> y = np.array([0, 0, 0, 1, 0, 1, 0, 1])
        >>> p = np.array([0.0002, 0.0005, 0.009, 0.044, 0.009, 0.043, 0.0002, 0.044])
        >>> scalars, details = evaluate_head_trauma_predictions(
        ...     y, p, n_boot=50, min_count=0
        ... )
        >>> scalars["roc_auc"] > 0.9
        True
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_prob, dtype=np.float64).ravel()
    brier = float(np.mean((yp - yt) ** 2)) if len(yt) else float("nan")
    scalars: dict[str, float] = {"brier": brier}

    if np.unique(yt).size >= 2:
        raw = binary_metrics_fn(
            yt, yp, metrics=["roc_auc", "pr_auc", "f1", "accuracy"]
        )
        for key, val in raw.items():
            scalars[key] = float(val)
        boot = {
            "roc_auc": bootstrap_ci(
                yt, yp, "roc_auc", groups=patient_ids, n_boot=n_boot, seed=seed
            ),
            "pr_auc": bootstrap_ci(
                yt, yp, "pr_auc", groups=patient_ids, n_boot=n_boot, seed=seed + 1
            ),
        }
    else:
        for key in ("roc_auc", "pr_auc", "f1", "accuracy"):
            scalars[key] = float("nan")
        boot = {}

    cut_dict = _cutoff_operating_metrics(
        yt, yp, cutoffs=cutoffs, min_count=min_count, groups=patient_ids
    )
    for c_key, c_val in cut_dict.items():
        if not c_val.get("suppressed"):
            tag = c_key.replace(".", "p")
            scalars[f"sensitivity_at_{tag}"] = float(c_val["sensitivity"])
            scalars[f"specificity_at_{tag}"] = float(c_val["specificity"])
            scalars[f"npv_at_{tag}"] = float(c_val["npv"])
            scalars[f"flag_rate_at_{tag}"] = float(c_val["flag_rate"])

    alerts = alert_rate_metrics(
        yt, yp, rates=alert_rates, min_count=min_count, groups=patient_ids
    )
    nb_list = net_benefit(
        yt, yp, thresholds=nb_thresholds, min_count=min_count, groups=patient_ids
    )
    cal_bins = calibration_bins(
        yt, yp, min_count=min_count, groups=patient_ids
    )

    sub_inputs: dict[str, Sequence[Any]] = {}
    if age_groups is not None:
        sub_inputs["age_group"] = age_groups
    if age_strata is not None:
        sub_inputs["age_stratum"] = age_strata
    if sexes is not None:
        sub_inputs["sex"] = sexes
    subs = (
        subgroup_metrics(
            yt, yp, subgroups=sub_inputs, min_count=min_count, groups=patient_ids
        )
        if sub_inputs
        else {}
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


DEFAULT_HEAD_TRAUMA_MODELS: tuple[dict[str, Any], ...] = (
    {
        "id": "pecarn_rule",
        "target": "pyhealth.benchmarks.PECARNRuleModel",
        "feature_set": "rule_inputs",
        "params": {"calibration": "none", "include_unclear_sfx": True},
    },
    {
        "id": "pecarn_rule_platt",
        "target": "pyhealth.benchmarks.PECARNRuleModel",
        "feature_set": "rule_inputs",
        "params": {"calibration": "platt", "include_unclear_sfx": True},
    },
    {
        "id": "catch_rule",
        "target": "pyhealth.benchmarks.CATCHRuleModel",
        "feature_set": "all_clinical",
        "params": {"calibration": "none"},
    },
    {
        "id": "chalice_rule",
        "target": "pyhealth.benchmarks.CHALICERuleModel",
        "feature_set": "all_clinical",
        "params": {"calibration": "none"},
    },
    {
        "id": "logreg_rule_inputs",
        "target": "pyhealth.models.LogisticRegression",
        "feature_set": "rule_inputs",
        "params": {"embedding_dim": 16},
    },
    {
        "id": "hist_gbm_rule_inputs",
        "target": "pyhealth.benchmarks.TabularHistGBM",
        "feature_set": "rule_inputs",
        "params": {"max_iter": 150, "max_depth": 3, "min_samples_leaf": 20},
    },
    {
        "id": "mlp_rule_inputs",
        "target": "pyhealth.models.MLP",
        "feature_set": "rule_inputs",
        "params": {"embedding_dim": 32, "hidden_dim": 32, "n_layers": 2},
    },
    {
        "id": "logreg_all_clinical",
        "target": "pyhealth.models.LogisticRegression",
        "feature_set": "all_clinical",
        "params": {"embedding_dim": 24},
    },
    {
        "id": "hist_gbm_all_clinical",
        "target": "pyhealth.benchmarks.TabularHistGBM",
        "feature_set": "all_clinical",
        "params": {"max_iter": 150, "max_depth": 4, "min_samples_leaf": 20},
    },
    {
        "id": "mlp_all_clinical",
        "target": "pyhealth.models.MLP",
        "feature_set": "all_clinical",
        "params": {"embedding_dim": 48, "hidden_dim": 48, "n_layers": 2},
    },
)
"""Default RQ6 comparison suite across PECARN/CATCH/CHALICE rules and learned models."""


def _collect_head_trauma_predictions(
    model: BaseModel,
    loader: Iterable[dict[str, Any]],
) -> tuple[
    np.ndarray, np.ndarray, float, list[str], list[str], list[str], list[str]
]:
    """Run deterministic inference on ``loader`` and collect subgroup metadata."""
    model.eval()
    ys: list[np.ndarray] = []
    probs: list[np.ndarray] = []
    losses: list[float] = []
    pids: list[str] = []
    ages: list[str] = []
    strata: list[str] = []
    sexes: list[str] = []
    with torch.no_grad():
        for batch in loader:
            out = model(**batch)
            losses.append(float(out["loss"].item()))
            yt = out["y_true"].detach().cpu().numpy().reshape(-1).astype(np.float64)
            yp = (
                model._predict_proba_np(batch)
                if isinstance(model, _BaseHeadTraumaRuleModel)
                else out["y_prob"].detach().cpu().numpy().reshape(-1).astype(np.float64)
            )
            ys.append(yt)
            probs.append(yp)
            bsz = len(yt)
            pids.extend(
                str(p) for p in batch.get("patient_id", [f"row_{i}" for i in range(bsz)])
            )
            ages.extend(str(a) for a in batch.get("age_group", ["unknown"] * bsz))
            strata.extend(str(s) for s in batch.get("age_stratum", ["unknown"] * bsz))
            sexes.extend(str(s) for s in batch.get("sex", ["unknown"] * bsz))
    return (
        np.concatenate(ys, axis=0),
        np.concatenate(probs, axis=0),
        float(np.mean(losses)) if losses else float("nan"),
        pids,
        ages,
        strata,
        sexes,
    )


def _compute_data_fingerprint(
    dataset_root: Path, csv_filename: str | None = None
) -> str:
    """Hash source CSV size and mtime without leaking host paths."""
    cand: Path | None = None
    if csv_filename is not None:
        explicit = Path(csv_filename).expanduser()
        p = explicit if explicit.is_absolute() else dataset_root / explicit
        if p.is_file():
            cand = p
    elif dataset_root.is_file() and dataset_root.suffix.lower() == ".csv":
        cand = dataset_root
    elif dataset_root.is_dir():
        from ..datasets.pecarn_head_trauma import DEFAULT_PECARN_FILENAMES

        for fname in DEFAULT_PECARN_FILENAMES:
            p = dataset_root / fname
            if p.is_file():
                cand = p
                break
        if cand is None:
            csvs = sorted(
                p for p in dataset_root.iterdir()
                if p.is_file() and p.suffix.lower() == ".csv"
            )
            if len(csvs) == 1:
                cand = csvs[0]
    if cand is None:
        return "uninitialized"
    st = cand.stat()
    raw = f"{cand.name}:{st.st_size}:{st.st_mtime_ns}".encode()
    return hashlib.sha256(raw).hexdigest()[:16]


class PECARNHeadTraumaBenchmark(Benchmark):
    """RQ6 benchmark comparing pediatric head-trauma rules against learned models.

    Runs clinical decision rules (:class:`PECARNRuleModel`,
    :class:`CATCHRuleModel`, :class:`CHALICERuleModel`) alongside learned
    tabular models (``LogisticRegression``, :class:`TabularHistGBM`, ``MLP``)
    on identical ``(0.7, 0.1, 0.2)`` :class:`~pyhealth.datasets.PatientSplit`
    partitions across seeds ``(42, 1337, 2024)``. Verifies zero patient overlap
    via :func:`~pyhealth.benchmarks.check_patient_overlap`, fits feature
    processors and Platt calibration strictly on training patients, and saves
    aggregate privacy-checked ``result.json`` artifacts under
    ``<output_dir>/<dataset>/<task_id>/<model_id>/result.json``.

    Args:
        dataset_root: Local directory containing the user's PECARN TBI PUD CSV
            (or a synthetic test CSV following the PECARN data dictionary).
        csv_filename: Optional CSV filename inside ``dataset_root``.
        targets: Outcomes to benchmark (default ``("citbi",)``).
        age_strata: Cohort age strata to evaluate (default ``("all",)``; pass
            ``("all", "under_2", "two_plus")`` to also score `<2y` and `>=2y`
            subcohorts separately).
        models: Sequence of model specifications (defaults to
            :data:`DEFAULT_HEAD_TRAUMA_MODELS`).
        seeds: Patient-split seeds (default ``(42, 1337, 2024)``).
        split_ratios: ``(train, val, test)`` fractions summing to 1.0.
        gcs_14_15_only: Restrict to minor head trauma (GCS 14-15, default ``True``).
        device: Torch device for neural models (default ``"cpu"``).
        epochs: Maximum training epochs for PyTorch models.
        batch_size: Mini-batch size for dataloaders.
        lr: Learning rate for PyTorch models.
        weight_decay: Weight decay for PyTorch models.
        n_boot: Patient-bootstrap resamples for CIs and paired deltas.
        min_count: Small-cell suppression floor (default :data:`MIN_CELL` = 11).
        version: Version tag stored in ``result.json`` for cache reuse.

    Examples:
        >>> from pyhealth.benchmarks import PECARNHeadTraumaBenchmark
        >>> bm = PECARNHeadTraumaBenchmark(
        ...     dataset_root="/tmp/pecarn_tbi",
        ...     targets=("citbi",),
        ...     seeds=(42,),
        ... )
        >>> bm.name, len(bm.run_configs) > 0
        ('pecarn_head_trauma', True)
    """

    def __init__(
        self,
        dataset_root: str | Path,
        *,
        csv_filename: str | None = None,
        targets: Sequence[str] = ("citbi",),
        age_strata: Sequence[str] = ("all",),
        models: Sequence[Mapping[str, Any]] | None = None,
        seeds: Sequence[int] = HEAD_TRAUMA_BENCHMARK_SEEDS,
        split_ratios: Sequence[float] = HEAD_TRAUMA_SPLIT_RATIOS,
        gcs_14_15_only: bool = True,
        device: str = "cpu",
        epochs: int = 30,
        batch_size: int = 64,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        n_boot: int = 1000,
        min_count: int = MIN_CELL,
        version: str = "rq6-v1",
    ) -> None:
        self.dataset_root = Path(dataset_root).expanduser().resolve()
        self.csv_filename = csv_filename
        self.targets = tuple(targets)
        for target in self.targets:
            if target not in HEAD_TRAUMA_TARGETS:
                raise ValueError(
                    f"Unsupported target {target!r}; expected {HEAD_TRAUMA_TARGETS}."
                )
        self.age_strata = tuple(age_strata)
        for stratum in self.age_strata:
            if stratum not in HEAD_TRAUMA_AGE_STRATA:
                raise ValueError(
                    f"Unsupported age_stratum {stratum!r}; "
                    f"expected {HEAD_TRAUMA_AGE_STRATA}."
                )
        self.seeds = tuple(int(s) for s in seeds)
        if not self.seeds:
            raise ValueError("seeds must be non-empty.")
        self.split_ratios = tuple(float(r) for r in split_ratios)
        PatientSplit(ratios=list(self.split_ratios))
        self.gcs_14_15_only = bool(gcs_14_15_only)
        self.device = device
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.n_boot = int(n_boot)
        self.min_count = int(min_count)
        self.version = str(version)
        self.data_fingerprint = _compute_data_fingerprint(
            self.dataset_root, self.csv_filename
        )

        specs = (
            list(DEFAULT_HEAD_TRAUMA_MODELS)
            if models is None
            else [dict(m) for m in models]
        )
        self.run_configs: dict[Evaluation, tuple[str, str, dict[str, Any]]] = {}
        for target in self.targets:
            for stratum in self.age_strata:
                suffix = "" if stratum == "all" else f"_{stratum}"
                task_id = f"pecarn_head_trauma_{target}{suffix}"
                for cfg in specs:
                    ev = Evaluation(
                        {
                            "dataset": "pecarn_head_trauma",
                            "data_fingerprint": self.data_fingerprint,
                            "target": target,
                            "age_stratum": stratum,
                            "task_id": task_id,
                            "model_id": str(cfg["id"]),
                            "target_cls": str(cfg["target"]),
                            "feature_set": str(cfg.get("feature_set", "all_clinical")),
                            "gcs_14_15_only": self.gcs_14_15_only,
                            "params": dict(cfg.get("params", {})),
                            "seeds": list(self.seeds),
                            "split_ratios": list(self.split_ratios),
                            "epochs": self.epochs,
                            "batch_size": self.batch_size,
                            "lr": self.lr,
                            "weight_decay": self.weight_decay,
                            "n_boot": self.n_boot,
                            "min_count": self.min_count,
                            "version": self.version,
                        }
                    )
                    self.run_configs[ev] = (target, stratum, dict(cfg))

    @property
    @override
    def name(self) -> str:
        """Lowercase identifier for this benchmark."""
        return "pecarn_head_trauma"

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
        """Run every configured ``(target, age_stratum, model)`` evaluation."""
        return self.evaluate(
            list(self.run_configs.keys()),
            Path(cache_dir) if cache_dir is not None else None,
            Path(output_dir) if output_dir is not None else None,
        )

    def run_output_dir(self, ev: Evaluation, output_dir: Path) -> Path:
        """Return directory holding ``result.json`` for ``ev``."""
        return (
            output_dir
            / str(ev.params["dataset"])
            / str(ev.params["task_id"])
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

    def _load_dataset(self, cache_dir: Path | None) -> PECARNHeadTraumaDataset:
        c_str = str(cache_dir) if cache_dir is not None else None
        m_str = str(Path(cache_dir) / "metadata") if cache_dir is not None else None
        return PECARNHeadTraumaDataset(
            root=self.dataset_root,
            csv_filename=self.csv_filename,
            cache_dir=c_str,
            metadata_dir=m_str,
        )

    def _get_split(
        self,
        dataset: PECARNHeadTraumaDataset,
        target: str,
        age_stratum: str,
        feature_set: str,
        seed: int,
        split_cache: dict[tuple[str, str, str, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, str, int], tuple[list[str], list[str], list[str]]
        ],
    ) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
        key = (target, age_stratum, feature_set, seed)
        if key in split_cache:
            return split_cache[key]
        task_obj = PECARNHeadTraumaTask(
            target=target,  # type: ignore[arg-type]
            feature_set=feature_set,  # type: ignore[arg-type]
            age_stratum=age_stratum,  # type: ignore[arg-type]
            gcs_14_15_only=self.gcs_14_15_only,
        )
        split_obj = PatientSplit(ratios=list(self.split_ratios), seed=seed)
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
        canon_key = (target, age_stratum, seed)
        if canon_key in canonical_patients:
            if canonical_patients[canon_key] != cur_pids:
                raise RuntimeError("Split patient sets diverged across feature tiers.")
        else:
            canonical_patients[canon_key] = cur_pids
        split_cache[key] = (train, val, test)
        return train, val, test

    def _fit_model(
        self,
        model_cfg: Mapping[str, Any],
        train: SampleDataset,
        val: SampleDataset,
        seed: int,
    ) -> BaseModel:
        set_seed(seed)
        cls = _resolve(str(model_cfg["target"]))
        params = dict(model_cfg.get("params", {}))
        if cls is TabularHistGBM and "random_state" not in params:
            params["random_state"] = seed
        sig = inspect.signature(cls.__init__)
        if "dataset" in sig.parameters:
            model = cls(dataset=train, **params)
        else:
            model = cls(train, **params)

        train_loader = get_dataloader(train, self.batch_size, shuffle=True)
        val_loader = (
            get_dataloader(val, self.batch_size, shuffle=False)
            if len(val) > 0
            else None
        )
        if getattr(model, "fit_outside_trainer", False):
            fit_loader = get_dataloader(train, self.batch_size, shuffle=False)
            model.fit(fit_loader, val_loader=val_loader)
            return model

        trainer = Trainer(
            model=model,
            metrics=["roc_auc", "pr_auc"],
            device=self.device,
            enable_logging=False,
        )
        trainer.train(
            train_dataloader=train_loader,
            val_dataloader=val_loader,
            epochs=self.epochs,
            optimizer_params={
                "lr": self.lr,
                "weight_decay": self.weight_decay,
            },
            monitor="loss",
            monitor_criterion="min",
            load_best_model_at_last=val_loader is not None,
        )
        return model

    def _get_reference_rule(
        self,
        dataset: PECARNHeadTraumaDataset,
        target: str,
        age_stratum: str,
        seed: int,
        split_cache: dict[tuple[str, str, str, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, str, int], tuple[list[str], list[str], list[str]]
        ],
        ref_cache: dict[tuple[str, str, int], dict[str, Any]],
    ) -> dict[str, Any]:
        rkey = (target, age_stratum, seed)
        if rkey in ref_cache:
            return ref_cache[rkey]
        tr_s, _, te_s = self._get_split(
            dataset, target, age_stratum, "rule_inputs", seed,
            split_cache, canonical_patients,
        )
        tr_loader = get_dataloader(tr_s, self.batch_size, shuffle=False)
        te_loader = get_dataloader(te_s, self.batch_size, shuffle=False)
        pecarn = PECARNRuleModel(dataset=tr_s, calibration="none")
        pecarn.fit(tr_loader)
        _, yp, _, pids, _, _, _ = _collect_head_trauma_predictions(pecarn, te_loader)
        ref = {"pids": pids, "pecarn_rule": yp}
        ref_cache[rkey] = ref
        return ref

    def _evaluate_one(
        self,
        ev: Evaluation,
        target: str,
        age_stratum: str,
        model_cfg: Mapping[str, Any],
        dataset: PECARNHeadTraumaDataset,
        split_cache: dict[tuple[str, str, str, int], tuple[Any, Any, Any]],
        canonical_patients: dict[
            tuple[str, str, int], tuple[list[str], list[str], list[str]]
        ],
        ref_cache: dict[tuple[str, str, int], dict[str, Any]],
    ) -> Result:
        feat_set = str(model_cfg.get("feature_set", "all_clinical"))
        seed_scalars: dict[int, dict[str, float]] = {}
        seed_records: dict[str, dict[str, Any]] = {}
        for seed in self.seeds:
            train, val, test = self._get_split(
                dataset, target, age_stratum, feat_set, seed,
                split_cache, canonical_patients,
            )
            model = self._fit_model(model_cfg, train, val, seed)
            test_loader = get_dataloader(test, self.batch_size, shuffle=False)
            yt, yp, loss_val, pids, ages, strata, sexes = (
                _collect_head_trauma_predictions(model, test_loader)
            )
            scalars, details = evaluate_head_trauma_predictions(
                yt,
                yp,
                patient_ids=pids,
                age_groups=ages,
                age_strata=strata,
                sexes=sexes,
                n_boot=self.n_boot,
                seed=seed,
                min_count=self.min_count,
            )
            scalars["loss"] = float(loss_val)

            ref = self._get_reference_rule(
                dataset, target, age_stratum, seed,
                split_cache, canonical_patients, ref_cache,
            )
            ref_probs = _align_rule_probs(pids, ref["pids"], ref["pecarn_rule"])
            vs_pecarn = compare_head_trauma_models(
                yt, yp, ref_probs, groups=pids, n_boot=self.n_boot, seed=seed
            )
            scalars["roc_auc_gain_vs_pecarn"] = float(vs_pecarn["roc_auc"]["estimate"])
            scalars["pr_auc_gain_vs_pecarn"] = float(vs_pecarn["pr_auc"]["estimate"])
            details["paired_vs_rules"] = {"pecarn_rule": vs_pecarn}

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
                "age_stratum": age_stratum,
                "task_id": str(ev.params["task_id"]),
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
        dataset: PECARNHeadTraumaDataset | None = None
        split_cache: dict[tuple[str, str, str, int], tuple[Any, Any, Any]] = {}
        canonical_patients: dict[
            tuple[str, str, int], tuple[list[str], list[str], list[str]]
        ] = {}
        ref_cache: dict[tuple[str, str, int], dict[str, Any]] = {}

        for ev in evaluations:
            target, stratum, model_cfg = self.run_configs[ev]
            if (hit := self.saved(ev, output_dir)) is not None:
                results[ev] = hit
                continue
            try:
                if dataset is None:
                    dataset = self._load_dataset(cache_dir)
                res = self._evaluate_one(
                    ev, target, stratum, model_cfg, dataset,
                    split_cache, canonical_patients, ref_cache,
                )
            except Exception as exc:
                logger.exception(
                    "[failed] %s / %s / %s", target, stratum, model_cfg.get("id")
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
