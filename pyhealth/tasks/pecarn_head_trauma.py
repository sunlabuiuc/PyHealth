"""Prediction tasks for pediatric blunt head trauma (PECARN TBI PUD schema)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

import numpy as np

from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

HEAD_TRAUMA_TARGETS: tuple[str, ...] = ("citbi", "tbi_on_ct")
HEAD_TRAUMA_FEATURE_SETS: tuple[str, ...] = ("rule_inputs", "all_clinical")
HEAD_TRAUMA_AGE_STRATA: tuple[str, ...] = ("all", "under_2", "two_plus")

#: Official PECARN PUD special codes: 91 = pre-verbal/non-verbal,
#: 92 = not applicable (conditional skip logic), 99 = unknown.
PECARN_PREVERBAL_CODE: int = 91
PECARN_NOT_APPLICABLE_CODE: int = 92
PECARN_UNKNOWN_CODES: frozenset[int] = frozenset({99})

PECARN_RULE_INPUT_FEATURES: tuple[str, ...] = (
    "AgeInMonth",
    "AgeTwoPlus",
    "GCSTotal",
    "AMS",
    "SFxPalp",
    "SFxPalp_Unclear",
    "SFxBas",
    "Hema",
    "Hema_NonFrontal",
    "LOCSeparate",
    "LOC_Suspected",
    "LOC_Ge5Sec",
    "High_impact_InjSev",
    "ActNorm",
    "Vomit",
    "HA_verb",
    "HA_Severe",
)
"""Pre-CT clinical variables required by the <2y and >=2y PECARN decision rules."""

PECARN_ALL_CLINICAL_FEATURES: tuple[str, ...] = PECARN_RULE_INPUT_FEATURES + (
    "Sex",
    "GCSEye",
    "GCSVerbal",
    "GCSMotor",
    "AMSAgitated",
    "AMSSleep",
    "AMSSlow",
    "AMSRepeat",
    "AMSOth",
    "SFxPalpDep",
    "SFxBasHem",
    "SFxBasOto",
    "SFxBasPer",
    "SFxBasRet",
    "SFxBasRhi",
    "HemaSize",
    "LocLen_Ordinal",
    "VomitNbr",
    "HASeverity_Ordinal",
    "Amnesia_verb",
    "Seiz",
    "Dizzy",
    "FontBulg",
    "Clav",
    "NeuroD",
    "OSI",
    "Drugs",
)
"""Full leakage-screened pre-CT emergency department history and exam vector."""

PECARN_EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "PatNum",
    "EmplType",
    "Certification",
    "PosIntFinal",
    "PosCT",
    "HospHead",
    "HospHeadPosCT",
    "Intub24Head",
    "Neurosurgery",
    "DeathTBI",
    "CTDone",
    "EDCT",
    "CTForm1",
    "CTSed",
    "CTSedAgitate",
    "CTSedAge",
    "CTSedRqst",
    "CTSedOth",
    "EDDisposition",
    "Observed",
    "IndAge",
    "IndAmnesia",
    "IndAMS",
    "IndClinSFx",
    "IndHA",
    "IndHema",
    "IndLOC",
    "IndMech",
    "IndNeuroD",
    "IndRqstMD",
    "IndRqstParent",
    "IndRqstTrauma",
    "IndSeiz",
    "IndVomit",
    "IndXraySFx",
    "IndOth",
    "Finding1",
    "Finding2",
    "Finding3",
    "Finding4",
    "Finding5",
    "Finding6",
    "Finding7",
    "Finding8",
    "Finding9",
    "Finding10",
    "Finding11",
    "Finding12",
    "Finding13",
    "Finding14",
    "Finding20",
    "Finding21",
    "Finding22",
    "Finding23",
)
"""Outcome, CT-order/indication/finding, disposition, and admin ID exclusions."""

_BINARY_TRUE = frozenset({"yes", "true", "1", "1.0", "positive"})
_BINARY_FALSE = frozenset({"no", "false", "0", "0.0", "negative"})


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return bool(
        isinstance(val, str)
        and val.strip().lower() in ("", "na", "nan", "none", "null")
    )


def _to_float(val: Any) -> float:
    if _is_missing(val):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _to_code(val: Any) -> int | None:
    """Parse an integer PECARN code or return ``None`` if blank/NaN/non-numeric."""
    num = _to_float(val)
    if math.isnan(num) or not num.is_integer():
        return None
    return int(num)


def _to_pecarn_binary(
    val: Any,
    *,
    not_applicable_value: float = float("nan"),
    preverbal_value: float = float("nan"),
) -> float:
    """Decode a PECARN binary field (``0``/``1``) while respecting ``91``/``92``/``99``."""
    if _is_missing(val):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    code = _to_code(val)
    if code is not None:
        if code == 0:
            return 0.0
        if code == 1:
            return 1.0
        if code == PECARN_NOT_APPLICABLE_CODE:
            return not_applicable_value
        if code == PECARN_PREVERBAL_CODE:
            return preverbal_value
        if code in PECARN_UNKNOWN_CODES:
            return float("nan")
        return float("nan")
    norm = str(val).strip().lower()
    if norm in _BINARY_TRUE:
        return 1.0
    if norm in _BINARY_FALSE:
        return 0.0
    return float("nan")


def _decode_age_months(event: Mapping[str, Any]) -> float:
    """Return age in months from ``AgeInMonth`` (fallback ``AgeinYears * 12``)."""
    months = _to_float(event.get("AgeInMonth"))
    if math.isfinite(months) and 0.0 <= months <= 240.0:
        return months
    years = _to_float(event.get("AgeinYears"))
    if math.isfinite(years) and 0.0 <= years <= 20.0:
        return years * 12.0
    return float("nan")


def _decode_age_two_plus(event: Mapping[str, Any], age_months: float) -> float:
    """Return ``0.0`` for ``< 2`` years, ``1.0`` for ``>= 2`` years, else ``NaN``."""
    raw = event.get("AgeTwoPlus")
    code = _to_code(raw)
    if code == 1:
        return 0.0
    if code == 2:
        return 1.0
    if not _is_missing(raw):
        norm = str(raw).strip().lower()
        if norm in ("< 2 years", "<2 years", "<2", "under_2"):
            return 0.0
        if norm in (">= 2 years", ">=2 years", ">=2", "two_plus"):
            return 1.0
    if math.isfinite(age_months):
        return 1.0 if age_months >= 24.0 else 0.0
    return float("nan")


def _decode_sex(val: Any) -> tuple[float, str]:
    """Decode PECARN ``Gender`` (``1`` = Male, ``2`` = Female) or text labels."""
    if _is_missing(val):
        return float("nan"), "unknown"
    code = _to_code(val)
    if code == 1:
        return 0.0, "M"
    if code == 2:
        return 1.0, "F"
    norm = str(val).strip().lower()
    if norm in ("male", "m"):
        return 0.0, "M"
    if norm in ("female", "f"):
        return 1.0, "F"
    return float("nan"), "unknown"


def _format_age_group(age_months: float, age_two_plus: float) -> str:
    """Bucket pediatric age into standard RQ6 clinical strata."""
    if math.isfinite(age_months):
        if age_months < 24.0:
            return "<2y"
        if age_months < 72.0:
            return "2-5y"
        if age_months < 144.0:
            return "6-11y"
        return "12-17y"
    if math.isfinite(age_two_plus):
        return "<2y" if age_two_plus < 0.5 else ">=2y"
    return "unknown"


def _decode_conditional_subitem(
    parent_val: float,
    raw_sub: Any,
    *,
    positive_codes: tuple[int, ...] = (1,),
    valid_codes: tuple[int, ...] = (0, 1),
) -> float:
    """Decode a sub-item gated by a parent symptom (resolving skip code ``92``)."""
    code = _to_code(raw_sub)
    if code is not None:
        if code in positive_codes:
            return 1.0
        if code in valid_codes:
            return 0.0
        if code == PECARN_NOT_APPLICABLE_CODE:
            return 0.0 if parent_val == 0.0 else float("nan")
        return float("nan")
    if parent_val == 0.0 and _is_missing(raw_sub):
        return 0.0
    return float("nan")


def _decode_ordinal_subitem(
    parent_val: float,
    raw_sub: Any,
    *,
    valid_codes: tuple[int, ...],
) -> float:
    """Decode an ordinal sub-item (returns ``0.0`` when parent symptom is absent)."""
    code = _to_code(raw_sub)
    if code is not None:
        if code in valid_codes:
            return float(code)
        if code == PECARN_NOT_APPLICABLE_CODE:
            return 0.0 if parent_val == 0.0 else float("nan")
        return float("nan")
    if parent_val == 0.0 and _is_missing(raw_sub):
        return 0.0
    return float("nan")


def _encode_head_trauma_row(
    event: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, Any], str, float, str]:
    """Encode leakage-free pre-CT features plus raw unnormalized rule items."""
    age_months = _decode_age_months(event)
    age_two_plus = _decode_age_two_plus(event, age_months)
    sex_num, sex_code = _decode_sex(event.get("Gender"))

    gcs_total = _to_float(event.get("GCSTotal"))
    if not (3.0 <= gcs_total <= 15.0):
        gcs_total = float("nan")
    gcs_eye = _to_float(event.get("GCSEye"))
    if not (1.0 <= gcs_eye <= 4.0):
        gcs_eye = float("nan")
    gcs_verbal = _to_float(event.get("GCSVerbal"))
    if not (1.0 <= gcs_verbal <= 5.0):
        gcs_verbal = float("nan")
    gcs_motor = _to_float(event.get("GCSMotor"))
    if not (1.0 <= gcs_motor <= 6.0):
        gcs_motor = float("nan")

    ams = _to_pecarn_binary(event.get("AMS"))

    # SFxPalp: 0 = No, 1 = Yes, 2 = Unclear
    sfx_palp_code = _to_code(event.get("SFxPalp"))
    if sfx_palp_code == 0:
        sfx_palp = 0.0
        sfx_palp_unclear = 0.0
    elif sfx_palp_code == 1:
        sfx_palp = 1.0
        sfx_palp_unclear = 0.0
    elif sfx_palp_code == 2:
        sfx_palp = 0.0
        sfx_palp_unclear = 1.0
    else:
        sfx_palp = float("nan")
        sfx_palp_unclear = float("nan")
    sfx_palp_any = (
        1.0
        if sfx_palp_code in (1, 2)
        else (0.0 if sfx_palp_code == 0 else float("nan"))
    )

    sfx_bas = _to_pecarn_binary(event.get("SFxBas"))
    hema = _to_pecarn_binary(event.get("Hema"))
    hema_loc_code = _to_code(event.get("HemaLoc"))
    if hema == 0.0:
        hema_non_frontal = 0.0
    elif hema_loc_code in (2, 3):
        hema_non_frontal = 1.0
    elif hema_loc_code == 1:
        hema_non_frontal = 0.0
    elif hema_loc_code == PECARN_NOT_APPLICABLE_CODE:
        hema_non_frontal = 0.0 if hema == 0.0 else float("nan")
    else:
        hema_non_frontal = float("nan")

    # LOCSeparate: 0 = No, 1 = Yes, 2 = Suspected
    loc_code = _to_code(event.get("LOCSeparate"))
    if loc_code == 0:
        loc_yes = 0.0
        loc_suspected = 0.0
        loc_any = 0.0
    elif loc_code == 1:
        loc_yes = 1.0
        loc_suspected = 0.0
        loc_any = 1.0
    elif loc_code == 2:
        loc_yes = 0.0
        loc_suspected = 1.0
        loc_any = 1.0
    else:
        loc_yes = float("nan")
        loc_suspected = float("nan")
        loc_any = float("nan")

    # LocLen: 1 = <5s, 2 = 5s-<1m, 3 = 1-5m, 4 = >5m, 92 = N/A
    loc_len_code = _to_code(event.get("LocLen"))
    if loc_any == 0.0:
        loc_ge_5s = 0.0
        loc_len_ord = 0.0
    elif loc_len_code in (2, 3, 4):
        loc_ge_5s = 1.0
        loc_len_ord = float(loc_len_code)
    elif loc_len_code == 1:
        loc_ge_5s = 0.0
        loc_len_ord = 1.0
    elif loc_len_code == PECARN_NOT_APPLICABLE_CODE:
        loc_ge_5s = 0.0 if loc_any == 0.0 else float("nan")
        loc_len_ord = 0.0 if loc_any == 0.0 else float("nan")
    else:
        loc_ge_5s = float("nan")
        loc_len_ord = float("nan")

    # High_impact_InjSev: 1 = Low, 2 = Moderate, 3 = High
    inj_code = _to_code(event.get("High_impact_InjSev"))
    inj_sev = float(inj_code) if inj_code in (1, 2, 3) else float("nan")

    act_norm = _to_pecarn_binary(event.get("ActNorm"))
    vomit = _to_pecarn_binary(event.get("Vomit"))

    # HA_verb: 0 = No, 1 = Yes, 91 = Pre-verbal/non-verbal
    ha_code = _to_code(event.get("HA_verb"))
    ha_verb = _to_pecarn_binary(event.get("HA_verb"), preverbal_value=0.0)
    ha_sev_code = _to_code(event.get("HASeverity"))
    if ha_code in (0, PECARN_PREVERBAL_CODE):
        ha_severe = 0.0
        ha_sev_ord = 0.0
    elif ha_sev_code == 3:
        ha_severe = 1.0
        ha_sev_ord = 3.0
    elif ha_sev_code in (1, 2):
        ha_severe = 0.0
        ha_sev_ord = float(ha_sev_code)
    elif ha_sev_code == PECARN_NOT_APPLICABLE_CODE:
        ha_severe = 0.0 if ha_verb == 0.0 else float("nan")
        ha_sev_ord = 0.0 if ha_verb == 0.0 else float("nan")
    else:
        ha_severe = float("nan")
        ha_sev_ord = float("nan")

    ams_agitated = _decode_conditional_subitem(ams, event.get("AMSAgitated"))
    ams_sleep = _decode_conditional_subitem(ams, event.get("AMSSleep"))
    ams_slow = _decode_conditional_subitem(ams, event.get("AMSSlow"))
    ams_repeat = _decode_conditional_subitem(ams, event.get("AMSRepeat"))
    ams_oth = _decode_conditional_subitem(ams, event.get("AMSOth"))
    sfx_palp_dep = _decode_conditional_subitem(
        sfx_palp_any, event.get("SFxPalpDep")
    )
    sfx_bas_hem = _decode_conditional_subitem(sfx_bas, event.get("SFxBasHem"))
    sfx_bas_oto = _decode_conditional_subitem(sfx_bas, event.get("SFxBasOto"))
    sfx_bas_per = _decode_conditional_subitem(sfx_bas, event.get("SFxBasPer"))
    sfx_bas_ret = _decode_conditional_subitem(sfx_bas, event.get("SFxBasRet"))
    sfx_bas_rhi = _decode_conditional_subitem(sfx_bas, event.get("SFxBasRhi"))
    hema_size = _decode_ordinal_subitem(
        hema, event.get("HemaSize"), valid_codes=(1, 2, 3)
    )
    vomit_nbr = _decode_ordinal_subitem(
        vomit, event.get("VomitNbr"), valid_codes=(1, 2, 3)
    )

    amnesia_verb = _to_pecarn_binary(
        event.get("Amnesia_verb"), preverbal_value=0.0
    )
    seiz = _to_pecarn_binary(event.get("Seiz"))
    dizzy = _to_pecarn_binary(event.get("Dizzy"))
    font_bulg = _to_pecarn_binary(event.get("FontBulg"))
    clav = _to_pecarn_binary(event.get("Clav"))
    neuro_d = _to_pecarn_binary(event.get("NeuroD"))
    osi = _to_pecarn_binary(event.get("OSI"))
    drugs = _to_pecarn_binary(event.get("Drugs"))

    values: dict[str, float] = {
        "AgeInMonth": age_months,
        "AgeTwoPlus": age_two_plus,
        "GCSTotal": gcs_total,
        "AMS": ams,
        "SFxPalp": sfx_palp,
        "SFxPalp_Unclear": sfx_palp_unclear,
        "SFxBas": sfx_bas,
        "Hema": hema,
        "Hema_NonFrontal": hema_non_frontal,
        "LOCSeparate": loc_yes,
        "LOC_Suspected": loc_suspected,
        "LOC_Ge5Sec": loc_ge_5s,
        "High_impact_InjSev": inj_sev,
        "ActNorm": act_norm,
        "Vomit": vomit,
        "HA_verb": ha_verb,
        "HA_Severe": ha_severe,
        "Sex": sex_num,
        "GCSEye": gcs_eye,
        "GCSVerbal": gcs_verbal,
        "GCSMotor": gcs_motor,
        "AMSAgitated": ams_agitated,
        "AMSSleep": ams_sleep,
        "AMSSlow": ams_slow,
        "AMSRepeat": ams_repeat,
        "AMSOth": ams_oth,
        "SFxPalpDep": sfx_palp_dep,
        "SFxBasHem": sfx_bas_hem,
        "SFxBasOto": sfx_bas_oto,
        "SFxBasPer": sfx_bas_per,
        "SFxBasRet": sfx_bas_ret,
        "SFxBasRhi": sfx_bas_rhi,
        "HemaSize": hema_size,
        "LocLen_Ordinal": loc_len_ord,
        "VomitNbr": vomit_nbr,
        "HASeverity_Ordinal": ha_sev_ord,
        "Amnesia_verb": amnesia_verb,
        "Seiz": seiz,
        "Dizzy": dizzy,
        "FontBulg": font_bulg,
        "Clav": clav,
        "NeuroD": neuro_d,
        "OSI": osi,
        "Drugs": drugs,
    }

    # Raw unnormalized dictionary using canonical PECARN PUD field names so
    # clinical decision rules (PECARN, CATCH, CHALICE) run verbatim on raw
    # exam values without ever touching normalized model tensors.
    rule_items: dict[str, Any] = {
        "AgeInMonth": age_months,
        "AgeTwoPlus": 1 if age_two_plus == 0.0 else (2 if age_two_plus == 1.0 else np.nan),
        "GCSTotal": gcs_total,
        "AMS": ams,
        "AMSAgitated": ams_agitated,
        "AMSSleep": ams_sleep,
        "SFxPalp": sfx_palp_code if sfx_palp_code in (0, 1, 2) else np.nan,
        "SFxPalpDep": sfx_palp_dep,
        "SFxBas": sfx_bas,
        "Hema": hema,
        "HemaLoc": hema_loc_code if hema_loc_code in (1, 2, 3, 92) else np.nan,
        "HemaSize": hema_size,
        "LOCSeparate": loc_code if loc_code in (0, 1, 2) else np.nan,
        "LocLen": loc_len_code if loc_len_code in (1, 2, 3, 4, 92) else np.nan,
        "High_impact_InjSev": inj_code if inj_code in (1, 2, 3) else np.nan,
        "ActNorm": act_norm,
        "Vomit": vomit,
        "VomitNbr": vomit_nbr,
        "HA_verb": ha_code if ha_code in (0, 1, 91) else np.nan,
        "HASeverity": ha_sev_code if ha_sev_code in (1, 2, 3, 92) else np.nan,
        "Amnesia_verb": amnesia_verb,
        "Seiz": seiz,
        "FontBulg": font_bulg,
        "NeuroD": neuro_d,
    }

    age_stratum = (
        "under_2"
        if age_two_plus == 0.0
        else ("two_plus" if age_two_plus == 1.0 else "unknown")
    )
    return values, rule_items, sex_code, age_months, age_stratum


_FEATURE_CATALOG: dict[str, tuple[str, str, str, str]] = {
    "AgeInMonth": ("age at ED arrival", "demographics", "", "months"),
    "AgeTwoPlus": ("age >= 2 years indicator", "demographics", "", ""),
    "Sex": ("sex (1=female, 0=male)", "demographics", "", ""),
    "GCSTotal": ("Glasgow Coma Scale total (3-15)", "neurologic", "-", ""),
    "GCSEye": ("GCS eye subscore (1-4)", "neurologic", "-", ""),
    "GCSVerbal": ("GCS verbal subscore (1-5)", "neurologic", "-", ""),
    "GCSMotor": ("GCS motor subscore (1-6)", "neurologic", "-", ""),
    "AMS": ("altered mental status", "neurologic", "+", ""),
    "AMSAgitated": ("agitation on exam", "neurologic", "+", ""),
    "AMSSleep": ("somnolence on exam", "neurologic", "+", ""),
    "AMSSlow": ("slow response to verbal questioning", "neurologic", "+", ""),
    "AMSRepeat": ("repetitive questioning", "neurologic", "+", ""),
    "AMSOth": ("other altered mental status sign", "neurologic", "+", ""),
    "SFxPalp": ("palpable skull fracture (definite)", "exam", "+", ""),
    "SFxPalp_Unclear": ("palpable skull fracture (unclear)", "exam", "+", ""),
    "SFxPalpDep": ("depressed skull fracture", "exam", "+", ""),
    "SFxBas": ("signs of basilar skull fracture", "exam", "+", ""),
    "SFxBasHem": ("hemotympanum", "exam", "+", ""),
    "SFxBasOto": ("CSF otorrhea", "exam", "+", ""),
    "SFxBasPer": ("periorbital ecchymosis (raccoon eyes)", "exam", "+", ""),
    "SFxBasRet": ("retroauricular ecchymosis (Battle sign)", "exam", "+", ""),
    "SFxBasRhi": ("CSF rhinorrhea", "exam", "+", ""),
    "Hema": ("scalp hematoma present", "exam", "+", ""),
    "Hema_NonFrontal": ("occipital/parietal/temporal hematoma", "exam", "+", ""),
    "HemaSize": ("scalp hematoma size (0=none, 1-3)", "exam", "+", ""),
    "LOCSeparate": ("confirmed loss of consciousness", "history", "+", ""),
    "LOC_Suspected": ("suspected loss of consciousness", "history", "+", ""),
    "LOC_Ge5Sec": ("loss of consciousness >= 5 seconds", "history", "+", ""),
    "LocLen_Ordinal": ("LOC duration category (0=none, 1-4)", "history", "+", ""),
    "High_impact_InjSev": ("injury mechanism severity (1-3)", "history", "+", ""),
    "ActNorm": ("acting normally per parent", "history", "-", ""),
    "Vomit": ("history of vomiting", "history", "+", ""),
    "VomitNbr": ("vomiting episode count category (0-3)", "history", "+", ""),
    "HA_verb": ("headache reported (0 if pre-verbal)", "history", "+", ""),
    "HA_Severe": ("severe headache reported", "history", "+", ""),
    "HASeverity_Ordinal": ("headache severity (0=none, 1-3)", "history", "+", ""),
    "Amnesia_verb": ("amnesia reported (0 if pre-verbal)", "history", "+", ""),
    "Seiz": ("post-traumatic seizure", "history", "+", ""),
    "Dizzy": ("dizziness reported", "history", "+", ""),
    "FontBulg": ("bulging anterior fontanelle", "exam", "+", ""),
    "Clav": ("trauma above the clavicles", "exam", "+", ""),
    "NeuroD": ("focal neurological deficit", "neurologic", "+", ""),
    "OSI": ("other substantial non-head injury", "exam", "+", ""),
    "Drugs": ("suspected alcohol or drug intoxication", "history", "+", ""),
}


class PECARNHeadTraumaTask(BaseTask):
    """Clinically important TBI prediction task on pediatric head trauma data.

    Works with :class:`~pyhealth.datasets.PECARNHeadTraumaDataset`. By default
    targets clinically important traumatic brain injury (``target="citbi"``,
    column ``PosIntFinal``: death from TBI, neurosurgery, intubation > 24 h,
    or hospital admission >= 2 nights associated with TBI on CT) among
    children presenting with minor blunt head trauma (``gcs_14_15_only=True``,
    matching Kuppermann et al., *The Lancet* 2009).

    All post-CT, CT-indication, imaging-finding, and disposition columns
    (:data:`PECARN_EXCLUDED_LEAKAGE_COLUMNS`) are excluded from ``features``.
    Unnormalized pre-CT clinical rule predictors are attached outside
    ``input_schema`` under ``rule_items`` so rule-based decision-rule models
    evaluate exact clinical criteria on identical patient splits while learned
    models consume only train-only normalized ``features``.

    Citations:
        - Kuppermann et al. (2009), *The Lancet*, 374(9696), 1160-1170.
          https://doi.org/10.1016/S0140-6736(09)61558-0
        - Osmond et al. (2010), *CMAJ*, 182(4), 341-348.
          https://doi.org/10.1503/cmaj.091421
        - Dunning et al. (2006), *Arch Dis Child*, 91(11), 885-891.
          https://doi.org/10.1136/adc.2005.083980

    Args:
        target: Binary outcome to predict: ``"citbi"`` (``PosIntFinal``,
            default) or ``"tbi_on_ct"`` (``PosCT`` among encounters with a
            recorded CT result).
        feature_set: Pre-CT tabular input tier: ``"rule_inputs"`` (17 features
            covering the PECARN ``<2y`` and ``>=2y`` predictors) or
            ``"all_clinical"`` (44 leakage-screened pre-CT demographic,
            history, neurologic and physical-exam variables, default).
        age_stratum: Optional cohort age filter: ``"all"`` (default),
            ``"under_2"`` (``< 2`` years), or ``"two_plus"`` (``>= 2`` years).
        gcs_14_15_only: Keep only encounters with ``GCSTotal`` in ``{14, 15}``
            (default ``True``, matching Kuppermann et al., 2009 eligibility).
        normalize_features: When ``True`` (default), fit train-only z-score
            normalization on ``features``, append missingness indicators, and
            impute missing values with ``0.0`` (training mean).

    Examples:
        >>> from pyhealth.tasks import PECARNHeadTraumaTask
        >>> task = PECARNHeadTraumaTask(target="citbi", feature_set="rule_inputs")
        >>> task.task_name, len(task.feature_names)
        ('pecarn_head_trauma_citbi', 17)
    """

    def __init__(
        self,
        target: Literal["citbi", "tbi_on_ct"] = "citbi",
        feature_set: Literal["rule_inputs", "all_clinical"] = "all_clinical",
        age_stratum: Literal["all", "under_2", "two_plus"] = "all",
        gcs_14_15_only: bool = True,
        normalize_features: bool = True,
    ) -> None:
        if target not in HEAD_TRAUMA_TARGETS:
            raise ValueError(
                f"target must be one of {HEAD_TRAUMA_TARGETS}, got {target!r}."
            )
        if feature_set not in HEAD_TRAUMA_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {HEAD_TRAUMA_FEATURE_SETS}, "
                f"got {feature_set!r}."
            )
        if age_stratum not in HEAD_TRAUMA_AGE_STRATA:
            raise ValueError(
                f"age_stratum must be one of {HEAD_TRAUMA_AGE_STRATA}, "
                f"got {age_stratum!r}."
            )

        self.target = target
        self.feature_set = feature_set
        self.age_stratum = age_stratum
        self.gcs_14_15_only = bool(gcs_14_15_only)
        self.normalize_features = bool(normalize_features)

        suffix = "" if age_stratum == "all" else f"_{age_stratum}"
        self.task_name = f"pecarn_head_trauma_{target}{suffix}"
        self.feature_names = (
            PECARN_RULE_INPUT_FEATURES
            if feature_set == "rule_inputs"
            else PECARN_ALL_CLINICAL_FEATURES
        )

        feat_spec: Any = (
            (
                "tensor",
                {
                    "normalization": "zscore",
                    "missing_indicators": True,
                    "impute_strategy": "zero",
                },
            )
            if self.normalize_features
            else "tensor"
        )
        self.input_schema: dict[str, Any] = {"features": feat_spec}
        self.output_schema: dict[str, Any] = {"label": "binary"}

    def _encode_label(self, event: Mapping[str, Any]) -> int | None:
        col = "PosIntFinal" if self.target == "citbi" else "PosCT"
        val = _to_pecarn_binary(event.get(col))
        if math.isnan(val):
            return None
        return int(val >= 0.5)

    def task_card(self) -> TaskCard:
        """Describe cohort, index time, outcome, exclusions and feature map."""
        feat_infos = {
            name: FeatureInfo(
                meaning=_FEATURE_CATALOG[name][0],
                group=_FEATURE_CATALOG[name][1],
                direction=_FEATURE_CATALOG[name][2],
                unit=_FEATURE_CATALOG[name][3],
            )
            for name in self.feature_names
        }
        stratum_desc = {
            "all": "ages 0-18 years",
            "under_2": "age < 2 years",
            "two_plus": "age >= 2 years",
        }[self.age_stratum]
        gcs_desc = " with GCS 14-15" if self.gcs_14_15_only else ""
        return TaskCard(
            population=(
                (
                    f"Pediatric ED encounters ({stratum_desc}{gcs_desc}) evaluated "
                    "for blunt head trauma"
                ),
                "PECARN TBI Public Use Dataset schema (Kuppermann et al., 2009)",
            ),
            prediction_time=(
                "Initial ED clinical evaluation prior to head CT decision",
                "Matches bedside decision point for PECARN, CATCH and CHALICE rules",
            ),
            outcome=(
                "Clinically important traumatic brain injury (PosIntFinal)"
                if self.target == "citbi"
                else "Traumatic brain injury on head CT (PosCT)"
            ),
            horizon="Index ED visit and hospital follow-up",
            exclusions=[
                (
                    "Missing outcome label",
                    "Encounters without recorded PosIntFinal (or PosCT) cannot be scored",
                ),
                (
                    "GCS < 14 when gcs_14_15_only=True",
                    "Matches Kuppermann et al. (2009) minor head-trauma eligibility",
                ),
                (
                    (
                        "Post-CT imaging findings (Finding1-23), CT ordering/indication "
                        "flags (CTDone, EDCT, Ind*), disposition, component outcome "
                        "columns and PatNum"
                    ),
                    (
                        "Excluded from model features to prevent post-decision and "
                        "target leakage"
                    ),
                ),
            ],
            features=feat_infos,
            columns={"features": list(self.feature_names)},
            notes=(
                "Official PECARN skip-logic code 92 (Not Applicable) is resolved "
                "using the gating parent symptom rather than treated as missing, "
                "and code 91 (Pre-verbal/non-verbal) on HA_verb/Amnesia_verb is "
                "decoded distinctly from true missingness. Raw unnormalized "
                "rule_items are attached outside input_schema for bedside rules."
            ),
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Convert one patient's ``head_trauma`` events into task samples."""
        events = patient.get_events(event_type="head_trauma")
        samples: list[dict[str, Any]] = []
        for event in events:
            event_dict = event if isinstance(event, Mapping) else event.attr_dict
            label = self._encode_label(event_dict)
            if label is None:
                continue

            values, rule_items, sex_code, age_months, stratum = (
                _encode_head_trauma_row(event_dict)
            )
            if self.gcs_14_15_only:
                gcs = values["GCSTotal"]
                if not math.isfinite(gcs) or gcs < 14.0:
                    continue
            if self.age_stratum != "all" and stratum != self.age_stratum:
                continue

            age_group = _format_age_group(age_months, values["AgeTwoPlus"])
            samples.append(
                {
                    "patient_id": str(patient.patient_id),
                    "features": [values[col] for col in self.feature_names],
                    "label": label,
                    "sex": sex_code,
                    "age_months": age_months,
                    "age_group": age_group,
                    "age_stratum": stratum,
                    "rule_items": rule_items,
                }
            )
        return samples
