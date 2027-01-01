"""Antibiotic susceptibility prediction from MIMIC-IV respiratory cultures (RQ7 / BTY-122).

Predicts, at specimen collection time (strictly before culture and susceptibility
results return), whether the cultured respiratory organism will be susceptible
(``S`` -> 1) versus non-susceptible (``R`` or ``I`` -> 0) to each common empirical
antibiotic, using prior microbiology susceptibility history, prior antibiotic
exposures, prior hospital diagnoses, recent pre-culture laboratory values, and
patient/encounter context.

Designed on the RQ7 prediction-window pattern with selectable model-family views
(``"all"``, ``"sequence"``, ``"tabular"``) so one task definition serves logistic
regression/MLP, sequential neural models (RNN/Transformer), and multimodal
architectures with strict anti-leakage guarantees.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from datetime import datetime, timedelta
from typing import (
    Any,
    ClassVar,
    Literal,
)

from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

TaskView = Literal["all", "sequence", "tabular"]

EMPIRICAL_ANTIBIOTICS: tuple[str, ...] = (
    "VANCOMYCIN",
    "PIPERACILLIN/TAZO",
    "CEFEPIME",
    "MEROPENEM",
    "LEVOFLOXACIN",
    "CEFTRIAXONE",
    "CIPROFLOXACIN",
    "TOBRAMYCIN",
    "GENTAMICIN",
    "AMPICILLIN/SULBACTAM",
)
"""Default panel of common empirical respiratory antibiotics in MIMIC-IV."""

RESPIRATORY_SPECIMEN_KEYWORDS: tuple[str, ...] = (
    "SPUTUM",
    "BRONCHOALVEOLAR",
    "BRONCHIAL",
    "TRACHEAL",
    "ENDOTRACHEAL",
    "MINI-BAL",
    "PROTECTED SPECIMEN",
    "RESPIRATORY",
    "PLEURAL",
    "LUNG",
)
"""Substrings matching respiratory specimens in ``microbiologyevents.spec_type_desc``."""

_ANTIBIOTIC_ALIASES: dict[str, str] = {
    "PIPERACILLIN/TAZOBACTAM": "PIPERACILLIN/TAZO",
    "PIPERACILLIN-TAZOBACTAM": "PIPERACILLIN/TAZO",
    "ZOSYN": "PIPERACILLIN/TAZO",
    "AMPICILLIN-SULBACTAM": "AMPICILLIN/SULBACTAM",
    "UNASYN": "AMPICILLIN/SULBACTAM",
}

_ANTIBIOTIC_DRUG_PATTERNS: tuple[tuple[str, str], ...] = (
    ("vancomycin", "VANCOMYCIN"),
    ("piperacillin", "PIPERACILLIN/TAZO"),
    ("zosyn", "PIPERACILLIN/TAZO"),
    ("cefepime", "CEFEPIME"),
    ("meropenem", "MEROPENEM"),
    ("imipenem", "CARBAPENEM"),
    ("ertapenem", "CARBAPENEM"),
    ("levofloxacin", "LEVOFLOXACIN"),
    ("ciprofloxacin", "CIPROFLOXACIN"),
    ("moxifloxacin", "FLUOROQUINOLONE"),
    ("ceftriaxone", "CEFTRIAXONE"),
    ("ceftazidime", "CEPHALOSPORIN"),
    ("cefazolin", "CEPHALOSPORIN"),
    ("tobramycin", "TOBRAMYCIN"),
    ("gentamicin", "GENTAMICIN"),
    ("amikacin", "AMINOGLYCOSIDE"),
    ("ampicillin", "AMPICILLIN/SULBACTAM"),
    ("azithromycin", "MACROLIDE"),
    ("doxycycline", "TETRACYCLINE"),
    ("linezolid", "LINEZOLID"),
    ("metronidazole", "METRONIDAZOLE"),
    ("clindamycin", "CLINDAMYCIN"),
    ("trimethoprim", "TMP_SMX"),
    ("sulfamethoxazole", "TMP_SMX"),
)

# MIMIC-IV d_labitems itemids for core pre-culture clinical labs.
LAB_CATEGORIES: dict[str, tuple[str, ...]] = {
    "wbc": ("51300", "51301", "51755"),
    "hemoglobin": ("50811", "51222"),
    "platelets": ("51265",),
    "creatinine": ("50912", "52546"),
    "bun": ("51006", "52647"),
    "lactate": ("50813", "52442"),
    "bilirubin": ("50885",),
    "sodium": ("50824", "50983", "52455", "52623"),
    "potassium": ("50822", "50971", "52452", "52610"),
    "bicarbonate": ("50803", "50804", "50882"),
    "glucose": ("50809", "50931", "52027", "52569"),
    "crp": ("50889",),
}
LAB_ORDER: tuple[str, ...] = tuple(LAB_CATEGORIES.keys())
_ITEMID_TO_LAB: dict[str, str] = {
    itemid: name for name, ids in LAB_CATEGORIES.items() for itemid in ids
}

_DATETIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
)


def parse_mimic_datetime(value: Any) -> datetime | None:
    """Parse a MIMIC-IV timestamp string or datetime; return ``None`` if absent.

    Examples:
        >>> parse_mimic_datetime("2021-05-10 12:30:00").year
        2021
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text.lower() in {"na", "nan", "none", "null"}:
        return None
    for fmt in _DATETIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def normalize_antibiotic_name(name: Any) -> str | None:
    """Normalize a MIMIC-IV ``ab_name`` string to canonical uppercase form.

    Examples:
        >>> normalize_antibiotic_name("Piperacillin/Tazobactam")
        'PIPERACILLIN/TAZO'
    """
    if name is None:
        return None
    cleaned = " ".join(str(name).strip().upper().split())
    if not cleaned or cleaned in {"NA", "NAN", "NONE", "NULL"}:
        return None
    return _ANTIBIOTIC_ALIASES.get(cleaned, cleaned)


def is_respiratory_specimen(spec_type_desc: Any) -> bool:
    """Return True iff ``spec_type_desc`` describes a respiratory specimen.

    Examples:
        >>> is_respiratory_specimen("BRONCHOALVEOLAR LAVAGE")
        True
        >>> is_respiratory_specimen("URINE")
        False
    """
    if spec_type_desc is None:
        return False
    upper = str(spec_type_desc).strip().upper()
    if not upper:
        return False
    return any(kw in upper for kw in RESPIRATORY_SPECIMEN_KEYWORDS)


def match_antibiotic_prescription(drug_name: Any) -> str | None:
    """Map a prescription drug string to a canonical antibiotic token, or None.

    Examples:
        >>> match_antibiotic_prescription("Cefepime 2g IV")
        'CEFEPIME'
    """
    if drug_name is None:
        return None
    low = str(drug_name).strip().lower()
    if not low:
        return None
    for pattern, token in _ANTIBIOTIC_DRUG_PATTERNS:
        if pattern in low:
            return token
    return None


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _event_attr(event: Any, name: str) -> Any:
    return getattr(event, name, None)


class AntibioticSusceptibilityMIMIC4(BaseTask):
    """Predict respiratory culture antibiotic susceptibility before results return.

    Works with :class:`~pyhealth.datasets.MIMIC4EHRDataset` loaded with at least
    ``tables=["microbiologyevents", "prescriptions", "diagnoses_icd", "labevents"]``
    (plus the default ``patients``, ``admissions``, and ``icustays`` tables).

    **Prediction-window & anti-leakage contract:**
        - **Index time**: specimen collection time (``charttime``, or
          ``chartdate`` at 00:00 if ``charttime`` is absent).
        - **Outcome**: ``1`` if the tested organism is interpreted as
          susceptible (``S``), ``0`` if resistant (``R``) or intermediate
          (``I``, grouped with non-susceptible per empirical adequacy practice).
          When multiple rows exist for the same ``(micro_specimen_id, ab_name)``,
          any non-susceptible result dominates (conservative clinical rule).
        - **Strict temporal separation**:
            * Prior microbiology results are included **only** when their
              finalization timestamp (``storetime``, or ``storedate``; if both
              are absent, ``charttime + fallback_result_delay_hours``) is
              strictly earlier than ``index_time``, ensuring concurrent cultures
              whose results have not yet returned never leak.
            * Prior antibiotic prescriptions require ``starttime < index_time``.
            * Prior ICD diagnoses require the admission's ``dischtime < index_time``
              (same-admission discharge diagnoses are excluded because they are
              coded post-discharge).
            * Pre-culture lab values require ``charttime < index_time`` (and
              ``storetime < index_time`` whenever ``storetime`` is recorded)
              within ``lab_window_hours`` before ``index_time``.

    Args:
        antibiotic: Single empirical antibiotic name (e.g. ``"CEFEPIME"``) to
            build a per-antibiotic binary task, or ``None`` to emit samples for
            every antibiotic in ``antibiotics`` (including an ``antibiotic``
            metadata field on each sample).
        antibiotics: Panel of canonical antibiotic names considered when
            ``antibiotic`` is ``None``. Defaults to :data:`EMPIRICAL_ANTIBIOTICS`.
        view: Model-family feature view:
            - ``"all"``: emits ``prior_antibiotics``, ``prior_cultures``,
              ``prior_diagnoses`` (sequence processors) and ``tabular`` (dense
              float vector).
            - ``"sequence"``: emits ``prior_antibiotics``, ``prior_cultures``,
              ``prior_diagnoses`` and ``patient_context`` (age, sex, hours since
              admission, ICU flag and prior admission count).
            - ``"tabular"``: emits ``tabular`` (dense numeric vector suitable
              for logistic regression, gradient boosting, or MLP).
        observation_window_days: Lookback window (days) for prior cultures,
            antibiotic prescriptions, and hospital admissions. Default: ``90``.
        lab_window_hours: Lookback window (hours) for pre-culture laboratory
            measurements. Default: ``72``.
        fallback_result_delay_hours: Conservative delay added to ``charttime``
            when a prior culture lacks ``storetime``/``storedate``. Default: ``48``.
        treat_intermediate_as_resistant: If ``True`` (default), ``"I"`` maps to
            ``0`` (non-susceptible); if ``False``, ``"I"`` rows are excluded.

    Examples:
        >>> task = AntibioticSusceptibilityMIMIC4(antibiotic="CEFEPIME", view="tabular")
        >>> task.task_name
        'AntibioticSusceptibilityMIMIC4_cefepime'
    """

    task_name: str = "AntibioticSusceptibilityMIMIC4"

    TABULAR_COLUMNS: ClassVar[tuple[str, ...]] = (
        "age_years",
        "sex_female",
        "hours_since_admission",
        "in_icu_at_index",
        "prior_admissions_90d",
        "prior_abx_exposures_90d",
        "prior_target_abx_exposure_90d",
        "prior_cultures_90d",
        "prior_target_resistant_90d",
        "prior_target_susceptible_90d",
        "prior_any_resistant_90d",
        *tuple(f"lab_{name}" for name in LAB_ORDER),
        *tuple(f"lab_{name}_missing" for name in LAB_ORDER),
    )

    def __init__(
        self,
        antibiotic: str | None = None,
        antibiotics: Sequence[str] = EMPIRICAL_ANTIBIOTICS,
        view: TaskView = "all",
        observation_window_days: int = 90,
        lab_window_hours: int = 72,
        fallback_result_delay_hours: int = 48,
        treat_intermediate_as_resistant: bool = True,
    ) -> None:
        if view not in ("all", "sequence", "tabular"):
            raise ValueError(
                f"view must be one of ('all', 'sequence', 'tabular'), got {view!r}"
            )
        if observation_window_days <= 0:
            raise ValueError("observation_window_days must be positive")
        if lab_window_hours <= 0:
            raise ValueError("lab_window_hours must be positive")
        if fallback_result_delay_hours < 0:
            raise ValueError("fallback_result_delay_hours must be non-negative")

        self.antibiotic = (
            normalize_antibiotic_name(antibiotic) if antibiotic is not None else None
        )
        if antibiotic is not None and self.antibiotic is None:
            raise ValueError(f"Invalid antibiotic name: {antibiotic!r}")

        panel = tuple(
            norm
            for ab in antibiotics
            if (norm := normalize_antibiotic_name(ab)) is not None
        )
        if not panel:
            raise ValueError("antibiotics panel must contain at least one valid name")
        self.antibiotics: tuple[str, ...] = (
            (self.antibiotic,) if self.antibiotic is not None else panel
        )
        self.view: TaskView = view
        self.observation_window_days = int(observation_window_days)
        self.lab_window_hours = int(lab_window_hours)
        self.fallback_result_delay_hours = int(fallback_result_delay_hours)
        self.treat_intermediate_as_resistant = bool(treat_intermediate_as_resistant)

        if self.antibiotic is not None:
            slug = self.antibiotic.lower().replace("/", "_").replace(" ", "_")
            self.task_name = f"AntibioticSusceptibilityMIMIC4_{slug}"
        else:
            self.task_name = "AntibioticSusceptibilityMIMIC4"

        if view == "tabular":
            self.input_schema = {"tabular": "tensor"}
        elif view == "sequence":
            self.input_schema = {
                "prior_antibiotics": "sequence",
                "prior_cultures": "sequence",
                "prior_diagnoses": "sequence",
                "patient_context": "tensor",
            }
        else:
            self.input_schema = {
                "prior_antibiotics": "sequence",
                "prior_cultures": "sequence",
                "prior_diagnoses": "sequence",
                "tabular": "tensor",
            }
        self.output_schema = {"susceptible": "binary"}

    def task_card(self) -> TaskCard:
        """Describe cohort, index time, outcome, exclusions, and clinical features."""
        ab_desc = (
            self.antibiotic
            if self.antibiotic is not None
            else ", ".join(self.antibiotics)
        )
        features: dict[str, FeatureInfo] = {
            "age_years": FeatureInfo(
                "Patient age in years at index encounter",
                group="demographics",
                direction="-",
                unit="years",
                rationale="Older patients have higher healthcare exposure and antimicrobial resistance risk.",
            ),
            "sex_female": FeatureInfo(
                "Indicator for female sex (1=F, 0=M)",
                group="demographics",
                direction="",
            ),
            "hours_since_admission": FeatureInfo(
                "Hours elapsed from hospital admission to respiratory specimen collection",
                group="encounter",
                direction="-",
                unit="hours",
                rationale="Hospital-acquired (>48h) respiratory pathogens have higher resistance rates.",
            ),
            "in_icu_at_index": FeatureInfo(
                "Indicator that patient is in an ICU at specimen collection time",
                group="encounter",
                direction="-",
                rationale="ICU stay strongly increases MDR respiratory pathogen prevalence.",
            ),
            "prior_admissions_90d": FeatureInfo(
                "Number of completed hospital admissions in the preceding observation window",
                group="history",
                direction="-",
            ),
            "prior_abx_exposures_90d": FeatureInfo(
                "Count of prior systemic antibiotic prescriptions before index time",
                group="medication",
                direction="-",
                rationale="Prior antibiotic exposure selects for resistant organisms.",
            ),
            "prior_target_abx_exposure_90d": FeatureInfo(
                "Count of prior prescriptions of the target antibiotic before index time",
                group="medication",
                direction="-",
            ),
            "prior_cultures_90d": FeatureInfo(
                "Count of finalized microbiology susceptibility tests prior to index time",
                group="microbiology",
                direction="-",
            ),
            "prior_target_resistant_90d": FeatureInfo(
                "Prior finalized cultures resistant/intermediate to the target antibiotic",
                group="microbiology",
                direction="-",
                rationale="Prior colonization or infection with resistant isolates strongly predicts repeat resistance.",
            ),
            "prior_target_susceptible_90d": FeatureInfo(
                "Prior finalized cultures susceptible to the target antibiotic",
                group="microbiology",
                direction="+",
            ),
            "prior_any_resistant_90d": FeatureInfo(
                "Prior finalized cultures resistant/intermediate to any empirical antibiotic",
                group="microbiology",
                direction="-",
            ),
        }
        for lab in LAB_ORDER:
            features[f"lab_{lab}"] = FeatureInfo(
                f"Most recent {lab} value within {self.lab_window_hours}h before specimen collection",
                group="labs",
                direction="",
            )
            features[f"lab_{lab}_missing"] = FeatureInfo(
                f"Missingness indicator (1 if no {lab} recorded in pre-culture window)",
                group="labs",
                direction="",
            )

        return TaskCard(
            population=(
                "MIMIC-IV patients with a respiratory microbiology culture tested for empirical antibiotic susceptibility",
                "Respiratory infections are a leading indication for empirical broad-spectrum therapy where culture turnaround takes 24-72h.",
            ),
            prediction_time=(
                "Specimen collection time (charttime, or chartdate 00:00 if charttime absent)",
                "Matches the bedside empirical prescribing decision before culture growth or AST results return.",
            ),
            outcome=(
                f"Susceptible (S=1) vs non-susceptible (R/I=0) for empirical antibiotic(s): {ab_desc}",
                "Intermediate (I) is grouped with Resistant (R) by default because empirical therapy targets reliably susceptible agents.",
            ),
            horizon=(
                "Finalized susceptibility readout for the index respiratory specimen",
                "Observed at microbiologyevents.storetime after specimen collection.",
            ),
            exclusions=[
                (
                    "Non-respiratory specimens",
                    "Task specifically evaluates respiratory culture empirical coverage.",
                ),
                (
                    "Pending/uninterpreted susceptibility rows (interpretation not in S/I/R)",
                    "No definitive ground-truth susceptibility label exists.",
                ),
                (
                    "Same-admission discharge ICD codes and unfinalized concurrent cultures",
                    "Recorded after index time; excluding them prevents post-hoc label leakage.",
                ),
            ],
            features=features,
            columns={"tabular": list(self.TABULAR_COLUMNS)}
            if self.view in ("all", "tabular")
            else {},
            notes=(
                "Proxy vs clinical surveillance difference: MIMIC-IV microbiologyevents "
                "captures tested isolates rather than all clinically suspected pneumonias "
                "(negative cultures and untested antibiotics are absent). Specimen collection "
                "time proxies empirical antibiotic order time, and Intermediate (I) is treated "
                "as non-susceptible under standard empirical adequacy conventions."
            ),
        )

    def _result_available_time(
        self, event: Any, collection_time: datetime
    ) -> datetime:
        """Timestamp when a prior microbiology susceptibility result is known."""
        store = parse_mimic_datetime(_event_attr(event, "storetime"))
        if store is not None:
            return store
        store_date = parse_mimic_datetime(_event_attr(event, "storedate"))
        if store_date is not None:
            return store_date + timedelta(days=1)
        return collection_time + timedelta(hours=self.fallback_result_delay_hours)

    def _specimen_collection_time(self, event: Any) -> datetime | None:
        ct = parse_mimic_datetime(_event_attr(event, "charttime"))
        if ct is not None:
            return ct
        return parse_mimic_datetime(getattr(event, "timestamp", None))

    def _interpretation_to_label(self, interp: Any) -> int | None:
        if interp is None:
            return None
        code = str(interp).strip().upper()
        if code == "S":
            return 1
        if code == "R":
            return 0
        if code == "I":
            return 0 if self.treat_intermediate_as_resistant else None
        return None

    def _extract_patient_records(
        self, patient: Any
    ) -> tuple[list[dict[str, Any]], list[tuple[datetime, dict[str, Any]]]]:
        """Core extractor returning (samples, [(index_time, inputs_only), ...])."""
        micro_events = list(patient.get_events(event_type="microbiologyevents") or [])
        if not micro_events:
            return [], []

        # Parse all microbiology rows once.
        parsed_micro: list[dict[str, Any]] = []
        for ev in micro_events:
            ctime = self._specimen_collection_time(ev)
            if ctime is None:
                continue
            ab = normalize_antibiotic_name(_event_attr(ev, "ab_name"))
            label = self._interpretation_to_label(_event_attr(ev, "interpretation"))
            spec_id = _event_attr(ev, "micro_specimen_id")
            spec_key = (
                str(spec_id)
                if spec_id is not None and str(spec_id).strip() != ""
                else f"anon_{ctime.isoformat()}_{_event_attr(ev, 'hadm_id')}"
            )
            org = str(_event_attr(ev, "org_name") or "").strip().upper()
            spec_desc = _event_attr(ev, "spec_type_desc")
            avail_time = self._result_available_time(ev, ctime)
            parsed_micro.append(
                {
                    "spec_key": spec_key,
                    "hadm_id": _event_attr(ev, "hadm_id"),
                    "charttime": ctime,
                    "avail_time": avail_time,
                    "spec_type_desc": spec_desc,
                    "is_resp": is_respiratory_specimen(spec_desc),
                    "org_name": org,
                    "ab_name": ab,
                    "label": label,
                }
            )

        # Group target respiratory (specimen, antibiotic) labels.
        target_set = set(self.antibiotics)
        grouped_targets: dict[tuple[str, str], dict[str, Any]] = {}
        for row in parsed_micro:
            if not row["is_resp"]:
                continue
            ab = row["ab_name"]
            if ab is None or ab not in target_set or row["label"] is None:
                continue
            key = (row["spec_key"], ab)
            if key not in grouped_targets:
                grouped_targets[key] = {
                    "spec_key": row["spec_key"],
                    "antibiotic": ab,
                    "hadm_id": row["hadm_id"],
                    "index_time": row["charttime"],
                    "label": row["label"],
                }
            else:
                # Conservative aggregation: any non-susceptible row sets label=0.
                existing = grouped_targets[key]
                existing["label"] = min(existing["label"], row["label"])
                existing["index_time"] = min(existing["index_time"], row["charttime"])

        if not grouped_targets:
            return [], []

        # Patient static demographics.
        patient_events = list(patient.get_events(event_type="patients") or [])
        anchor_age = 60.0
        anchor_year = None
        sex_female = 0.0
        if patient_events:
            pe = patient_events[0]
            age_val = _safe_float(_event_attr(pe, "anchor_age"))
            if age_val is not None:
                anchor_age = age_val
            ay_val = _safe_float(_event_attr(pe, "anchor_year"))
            if ay_val is not None:
                anchor_year = ay_val
            gender = str(_event_attr(pe, "gender") or "").strip().upper()
            sex_female = 1.0 if gender == "F" else 0.0

        # Admissions and ICU stays.
        admissions = list(patient.get_events(event_type="admissions") or [])
        parsed_adm: list[dict[str, Any]] = []
        for adm in admissions:
            atime = parse_mimic_datetime(getattr(adm, "timestamp", None))
            dtime = parse_mimic_datetime(_event_attr(adm, "dischtime"))
            if atime is not None:
                parsed_adm.append(
                    {
                        "hadm_id": str(_event_attr(adm, "hadm_id") or ""),
                        "admittime": atime,
                        "dischtime": dtime,
                    }
                )

        icustays = list(patient.get_events(event_type="icustays") or [])
        parsed_icu: list[tuple[datetime, datetime | None]] = []
        for stay in icustays:
            intime = parse_mimic_datetime(getattr(stay, "timestamp", None))
            outtime = parse_mimic_datetime(_event_attr(stay, "outtime"))
            if intime is not None:
                parsed_icu.append((intime, outtime))

        # Prescriptions (antibiotic exposures).
        prescriptions = list(patient.get_events(event_type="prescriptions") or [])
        parsed_rx: list[tuple[datetime, str]] = []
        for rx in prescriptions:
            stime = parse_mimic_datetime(getattr(rx, "timestamp", None))
            if stime is None:
                continue
            ab_tok = match_antibiotic_prescription(_event_attr(rx, "drug"))
            if ab_tok is not None:
                parsed_rx.append((stime, ab_tok))
        parsed_rx.sort(key=lambda item: item[0])

        # Diagnoses (timestamped at admission dischtime in mimic4_ehr.yaml).
        diagnoses = list(patient.get_events(event_type="diagnoses_icd") or [])
        parsed_diag: list[tuple[datetime, str]] = []
        for diag in diagnoses:
            dtime = parse_mimic_datetime(getattr(diag, "timestamp", None))
            code = _event_attr(diag, "icd_code")
            if dtime is None or not code:
                continue
            ver = str(_event_attr(diag, "icd_version") or "").strip()
            norm_code = f"ICD{ver}_{str(code).replace('.', '').strip().upper()}"
            parsed_diag.append((dtime, norm_code))
        parsed_diag.sort(key=lambda item: item[0])

        # Lab events.
        lab_events = list(patient.get_events(event_type="labevents") or [])
        parsed_labs: list[tuple[datetime, datetime | None, str, float]] = []
        for lab in lab_events:
            itemid = str(_event_attr(lab, "itemid") or "").strip()
            lab_name = _ITEMID_TO_LAB.get(itemid)
            if lab_name is None:
                continue
            val = _safe_float(_event_attr(lab, "valuenum"))
            if val is None:
                continue
            ctime = parse_mimic_datetime(getattr(lab, "timestamp", None))
            if ctime is None:
                continue
            stime = parse_mimic_datetime(_event_attr(lab, "storetime"))
            parsed_labs.append((ctime, stime, lab_name, val))
        parsed_labs.sort(key=lambda item: item[0])

        samples: list[dict[str, Any]] = []
        leakage_records: list[tuple[datetime, dict[str, Any]]] = []

        obs_delta = timedelta(days=self.observation_window_days)
        lab_delta = timedelta(hours=self.lab_window_hours)

        # Deterministic ordering by (index_time, spec_key, antibiotic).
        ordered_targets = sorted(
            grouped_targets.values(),
            key=lambda x: (x["index_time"], x["spec_key"], x["antibiotic"]),
        )

        for target in ordered_targets:
            index_time: datetime = target["index_time"]
            target_ab: str = target["antibiotic"]
            spec_key: str = target["spec_key"]
            window_start = index_time - obs_delta
            lab_start = index_time - lab_delta

            # Age adjusted by index year if anchor_year is recorded.
            age_years = anchor_age
            if anchor_year is not None:
                age_years = max(0.0, anchor_age + (index_time.year - anchor_year))

            # Current encounter duration (strictly using admittime <= index_time).
            hours_since_adm = 0.0
            active_adms = [
                a
                for a in parsed_adm
                if a["admittime"] <= index_time
                and (a["dischtime"] is None or a["dischtime"] >= index_time)
            ]
            if active_adms:
                latest_adm = max(active_adms, key=lambda a: a["admittime"])
                hours_since_adm = max(
                    0.0, (index_time - latest_adm["admittime"]).total_seconds() / 3600.0
                )

            in_icu = 0.0
            for intime, outtime in parsed_icu:
                if intime <= index_time and (outtime is None or outtime >= index_time):
                    in_icu = 1.0
                    break

            prior_adms_90d = sum(
                1
                for a in parsed_adm
                if a["dischtime"] is not None
                and window_start <= a["dischtime"] < index_time
            )

            # Prior antibiotic exposures strictly before index_time.
            prior_abx_tokens = [
                tok
                for stime, tok in parsed_rx
                if window_start <= stime < index_time
            ]
            prior_target_abx_cnt = sum(1 for tok in prior_abx_tokens if tok == target_ab)

            # Prior finalized microbiology susceptibility history strictly before index_time.
            prior_culture_tokens: list[str] = []
            prior_target_res = 0
            prior_target_sus = 0
            prior_any_res = 0
            for row in parsed_micro:
                if row["spec_key"] == spec_key:
                    continue
                if row["label"] is None or row["ab_name"] is None:
                    continue
                if not (window_start <= row["charttime"] < index_time):
                    continue
                if not (row["avail_time"] < index_time):
                    continue
                res_code = "S" if row["label"] == 1 else "R"
                org_tok = row["org_name"].replace(" ", "_") if row["org_name"] else "UNK"
                prior_culture_tokens.append(f"{org_tok}|{row['ab_name']}|{res_code}")
                if row["label"] == 0:
                    prior_any_res += 1
                    if row["ab_name"] == target_ab:
                        prior_target_res += 1
                elif row["ab_name"] == target_ab:
                    prior_target_sus += 1

            # Prior discharge diagnoses strictly before index_time.
            prior_diag_tokens: list[str] = []
            seen_diag: set[str] = set()
            for dtime, code in parsed_diag:
                if window_start <= dtime < index_time and code not in seen_diag:
                    seen_diag.add(code)
                    prior_diag_tokens.append(code)

            # Most recent pre-culture lab value per category strictly before index_time.
            latest_lab: dict[str, float] = {}
            for ctime, stime, lab_name, val in parsed_labs:
                if not (lab_start <= ctime < index_time):
                    continue
                if stime is not None and not (stime < index_time):
                    continue
                latest_lab[lab_name] = val

            lab_values: list[float] = []
            lab_missing: list[float] = []
            for lab_name in LAB_ORDER:
                if lab_name in latest_lab:
                    lab_values.append(float(latest_lab[lab_name]))
                    lab_missing.append(0.0)
                else:
                    lab_values.append(0.0)
                    lab_missing.append(1.0)

            patient_context = [
                float(age_years),
                float(sex_female),
                float(hours_since_adm),
                float(in_icu),
                float(prior_adms_90d),
            ]
            tabular_vec: list[float] = [
                *patient_context,
                float(len(prior_abx_tokens)),
                float(prior_target_abx_cnt),
                float(len(prior_culture_tokens)),
                float(prior_target_res),
                float(prior_target_sus),
                float(prior_any_res),
                *lab_values,
                *lab_missing,
            ]

            seq_abx = prior_abx_tokens if prior_abx_tokens else ["NONE"]
            seq_cult = prior_culture_tokens if prior_culture_tokens else ["NONE"]
            seq_diag = prior_diag_tokens if prior_diag_tokens else ["NONE"]

            inputs: dict[str, Any] = {}
            if self.view in ("all", "sequence"):
                inputs["prior_antibiotics"] = seq_abx
                inputs["prior_cultures"] = seq_cult
                inputs["prior_diagnoses"] = seq_diag
            if self.view == "sequence":
                inputs["patient_context"] = patient_context
            if self.view in ("all", "tabular"):
                inputs["tabular"] = tabular_vec

            sample: dict[str, Any] = {
                "patient_id": patient.patient_id,
                "specimen_id": spec_key,
                "antibiotic": target_ab,
                "index_time": index_time.isoformat(),
                **inputs,
                "susceptible": int(target["label"]),
            }
            samples.append(sample)
            leakage_records.append((index_time, inputs))

        return samples, leakage_records

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples, _ = self._extract_patient_records(patient)
        return samples

    def prediction_extractor(self):
        """Return a ``pyhealth.benchmarks.leakage.Predictions`` callable for this task."""
        from ..benchmarks.leakage import Prediction

        input_keys = tuple(self.input_schema.keys())

        def _extract(_patient: Any, sample: dict[str, Any]) -> Iterable[Prediction]:
            idx_time = parse_mimic_datetime(sample.get("index_time"))
            if idx_time is None:
                return
            inputs = {k: sample[k] for k in input_keys if k in sample}
            yield Prediction(
                key=(sample["specimen_id"], sample["antibiotic"]),
                time=idx_time,
                inputs=inputs,
            )

        return _extract


def make_antibiotic_tasks(
    antibiotics: Sequence[str] = EMPIRICAL_ANTIBIOTICS,
    view: TaskView = "all",
    **kwargs: Any,
) -> dict[str, AntibioticSusceptibilityMIMIC4]:
    """Create a mapping of canonical antibiotic name -> per-antibiotic task.

    Examples:
        >>> tasks = make_antibiotic_tasks(("CEFEPIME", "MEROPENEM"), view="tabular")
        >>> sorted(tasks)
        ['CEFEPIME', 'MEROPENEM']
    """
    return {
        ab: AntibioticSusceptibilityMIMIC4(antibiotic=ab, view=view, **kwargs)
        for ab in antibiotics
    }
