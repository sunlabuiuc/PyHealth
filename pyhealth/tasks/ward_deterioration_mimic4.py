"""General-ward clinical deterioration task on MIMIC-IV (RQ6, BTY-114).

Predicts any ward-to-ICU transfer or in-hospital death within a configurable
horizon (default 24 hours) during general-ward care using vital signs, mental
status, oxygen support, and routine laboratory values available strictly at or
before each prediction time ``t``.

Designed for the RQ6 benchmark comparing validated early warning scores
(NEWS2, Royal College of Physicians 2017; MEWS, Subbe et al. 2001) against
learned models on identical patient-level splits.

Citations:
    - Royal College of Physicians. (2017). *National Early Warning Score
      (NEWS) 2: Standardising the assessment of acute-illness severity in the
      NHS*. London: RCP.
    - Subbe, C. P., Kruger, M., Rutherford, P., & Gemmel, L. (2001).
      Validation of a modified Early Warning Score in medical admissions.
      *QJM*, 94(10), 521-526. https://doi.org/10.1093/qjmed/94.10.521
"""

from __future__ import annotations

import logging
import math
import re
from bisect import bisect_left
from collections.abc import Mapping
from datetime import datetime, timedelta
from typing import Any, ClassVar, Literal

from .base_task import BaseTask
from .ehr_text_serialization import mimic4_age_at

logger = logging.getLogger(__name__)

#: Valid feature-set modes for :class:`WardDeteriorationMIMIC4`.
WARD_DETERIORATION_FEATURE_SETS: tuple[str, ...] = ("score_inputs", "vitals_labs")

#: Core bedside inputs required by NEWS2 and MEWS.
SCORE_INPUT_FEATURES: tuple[str, ...] = (
    "respiratory_rate",
    "spo2",
    "supplemental_o2",
    "sbp",
    "heart_rate",
    "temperature_c",
    "avpu_level",
    "hypercapnic_scale2",
)

#: Routine ward laboratory and supplementary vital features.
LAB_AND_EXTRA_FEATURES: tuple[str, ...] = (
    "dbp",
    "age",
    "sex_male",
    "wbc",
    "hemoglobin",
    "platelets",
    "sodium",
    "potassium",
    "bicarbonate",
    "bun",
    "creatinine",
    "glucose",
    "bilirubin",
    "lactate",
    "albumin",
    "anion_gap",
    "inr",
    "hours_on_ward",
)

#: All tabular features exposed when ``feature_set="vitals_labs"``.
ALL_DETERIORATION_FEATURES: tuple[str, ...] = (
    SCORE_INPUT_FEATURES + LAB_AND_EXTRA_FEATURES
)

#: AVPU / ACVPU integer encoding used across tasks and scores.
#: ``0`` = Alert, ``1`` = New confusion (NEWS2 C), ``2`` = Voice, ``3`` = Pain, ``4`` = Unresponsive.
AVPU_CODE_MAP: dict[str, int] = {
    "a": 0,
    "alert": 0,
    "0": 0,
    "c": 1,
    "confusion": 1,
    "confused": 1,
    "cvpu": 1,
    "1": 1,
    "v": 2,
    "voice": 2,
    "verbal": 2,
    "2": 2,
    "p": 3,
    "pain": 3,
    "3": 3,
    "u": 4,
    "unresponsive": 4,
    "4": 4,
}

# MIMIC-IV MetaVision chartevents itemids aligned with YAIB (yaib_mimic4.py).
_CHART_VITAL_ITEMIDS: dict[str, tuple[int, ...]] = {
    "heart_rate": (220045,),
    "respiratory_rate": (220210, 224688, 224689, 224690),
    "sbp": (220050, 220179),
    "dbp": (220051, 220180),
    "spo2": (220277, 226253, 220227),
    "temp_c": (223762,),
    "temp_f": (223761, 224027),
    "fio2": (223835,),
    "o2_device": (226732,),
    "gcs_eye": (220739,),
    "gcs_verbal": (223900,),
    "gcs_motor": (223901,),
    "gcs_total": (198, 226755),
}

# MIMIC-IV hosp/labevents itemids aligned with YAIB (yaib_mimic4.py).
_LAB_ITEMIDS: dict[str, tuple[int, ...]] = {
    "wbc": (51300, 51301, 51755),
    "hemoglobin": (51222,),
    "platelets": (51265,),
    "sodium": (50983,),
    "potassium": (50971,),
    "bicarbonate": (50882,),
    "bun": (51006,),
    "creatinine": (50912,),
    "glucose": (50809, 50931),
    "bilirubin": (50885, 53089),
    "lactate": (50813,),
    "albumin": (50862, 53085),
    "anion_gap": (50868,),
    "inr": (51237,),
    "spo2_lab": (50817,),
    "fio2_lab": (50816,),
    "pco2": (50818,),
    "ph": (50820,),
}

#: Plausibility bounds (min, max) for vital signs and laboratory values.
PLAUSIBILITY_BOUNDS: dict[str, tuple[float | None, float | None]] = {
    "respiratory_rate": (1.0, 120.0),
    "spo2": (50.0, 100.0),
    "sbp": (30.0, 300.0),
    "dbp": (10.0, 200.0),
    "heart_rate": (15.0, 300.0),
    "temperature_c": (30.0, 44.0),
    "wbc": (0.1, 200.0),
    "hemoglobin": (3.0, 22.0),
    "platelets": (5.0, 1500.0),
    "sodium": (105.0, 175.0),
    "potassium": (1.5, 10.5),
    "bicarbonate": (5.0, 55.0),
    "bun": (1.0, 250.0),
    "creatinine": (0.1, 25.0),
    "glucose": (15.0, 1200.0),
    "bilirubin": (0.0, 100.0),
    "lactate": (0.1, 40.0),
    "albumin": (0.5, 7.0),
    "anion_gap": (0.0, 60.0),
    "inr": (0.5, 20.0),
    "pco2": (10.0, 150.0),
    "ph": (6.8, 7.8),
}

_ICU_CAREUNIT_TOKENS: tuple[str, ...] = (
    "intensive care",
    "icu",
    "ccu",
    "micu",
    "sicu",
    "cvicu",
    "tsicu",
    "neuro intermediate",
    "coronary care",
)

_NON_WARD_CAREUNIT_TOKENS: tuple[str, ...] = (
    "emergency",
    "ed ",
    "pacu",
    "post anesthesia",
    "operating room",
    "labor & delivery",
    "nursery",
    "unknown",
)

_ROOM_AIR_EXACT_TOKENS: frozenset[str] = frozenset({"none", "room air", "ra"})
_ROOM_AIR_WORD_RE = re.compile(r"\b(?:room\s+air|ra)\b")

_TIME_FORMATS: tuple[str, ...] = (
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%d %H:%M:%S.%f",
    "%Y-%m-%d",
)


def _parse_time(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text.lower() in ("none", "nan", "nat"):
        return None
    for fmt in _TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def _to_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        val = float(value)
        return None if math.isnan(val) or math.isinf(val) else val
    text = str(value).strip()
    if not text or text.lower() in ("none", "nan", "nat", "null", ""):
        return None
    try:
        val = float(text)
        return None if math.isnan(val) or math.isinf(val) else val
    except ValueError:
        return None


def _to_int(value: Any) -> int | None:
    fval = _to_float(value)
    if fval is None:
        return None
    return round(fval)


def _in_bounds(name: str, value: float | None) -> float | None:
    if value is None:
        return None
    lo, hi = PLAUSIBILITY_BOUNDS.get(name, (None, None))
    if lo is not None and value < lo:
        return None
    if hi is not None and value > hi:
        return None
    return value


def _temperature_to_celsius(value: float | None, unit: str | None = None) -> float | None:
    """Convert Fahrenheit temperatures (> 45 or unit containing 'f') to Celsius."""
    if value is None:
        return None
    unit_low = (unit or "").strip().lower()
    if "f" in unit_low or value > 45.0:
        value = (value - 32.0) * 5.0 / 9.0
    return _in_bounds("temperature_c", value)


def is_icu_careunit(careunit: Any) -> bool:
    """Return True when a MIMIC-IV ``transfers.careunit`` string denotes an ICU.

    Examples:
        >>> is_icu_careunit("Medical Intensive Care Unit (MICU)")
        True
        >>> is_icu_careunit("Medicine")
        False
    """
    text = str(careunit or "").strip().lower()
    if not text:
        return False
    return any(tok in text for tok in _ICU_CAREUNIT_TOKENS)


def is_general_ward_careunit(careunit: Any) -> bool:
    """Return True when ``careunit`` represents an adult general inpatient ward.

    Examples:
        >>> is_general_ward_careunit("Medicine")
        True
        >>> is_general_ward_careunit("Emergency Department")
        False
    """
    text = str(careunit or "").strip().lower()
    if not text or is_icu_careunit(text):
        return False
    return not any(tok in text for tok in _NON_WARD_CAREUNIT_TOKENS)


def _gcs_to_avpu(gcs_total: float | None) -> int | None:
    """Map Glasgow Coma Scale total (3-15) to AVPU/ACVPU integer code.

    Standard clinical mapping (Kelly et al., 2004; RCP NEWS2):
    GCS 15 -> Alert (0); GCS 13-14 -> New confusion (1); GCS 9-12 -> Voice (2);
    GCS 4-8 -> Pain (3); GCS 3 -> Unresponsive (4).
    """
    if gcs_total is None or gcs_total < 3 or gcs_total > 15:
        return None
    if gcs_total >= 15:
        return 0
    if gcs_total >= 13:
        return 1
    if gcs_total >= 9:
        return 2
    if gcs_total >= 4:
        return 3
    return 4


def age_group_bucket(age: float | None) -> str:
    """Assign adult patient age into clinical subgroup buckets for RQ6.

    Examples:
        >>> age_group_bucket(72.0)
        '65-79'
        >>> age_group_bucket(None)
        'unknown'
    """
    if age is None or math.isnan(age):
        return "unknown"
    if age < 45.0:
        return "18-44"
    if age < 65.0:
        return "45-64"
    if age < 80.0:
        return "65-79"
    return "80+"


def _extract_attr(event: Any, attr: str) -> Any:
    if isinstance(event, Mapping):
        if attr in event:
            return event[attr]
        for k, v in event.items():
            if k.endswith(f"/{attr}"):
                return v
        return None
    if hasattr(event, attr):
        return getattr(event, attr)
    return None


def _build_itemid_lookup(mapping: dict[str, tuple[int, ...]]) -> dict[int, str]:
    out: dict[int, str] = {}
    for name, ids in mapping.items():
        for iid in ids:
            out[int(iid)] = name
    return out


_CHART_ID_TO_NAME = _build_itemid_lookup(_CHART_VITAL_ITEMIDS)
_LAB_ID_TO_NAME = _build_itemid_lookup(_LAB_ITEMIDS)


class WardDeteriorationMIMIC4(BaseTask):
    """ICU transfer or in-hospital death within 24 h on general wards (MIMIC-IV).

    Works with :class:`~pyhealth.datasets.MIMIC4EHRDataset` (passing
    ``tables=["transfers", "labevents", "chartevents"]``; ``patients``,
    ``admissions``, and ``icustays`` are loaded automatically by
    ``MIMIC4EHRDataset``) or unified :class:`~pyhealth.datasets.MIMIC4Dataset`
    (optionally adding ``ed_root`` with ``ed_tables=["triage", "vitalsign"]``
    to capture pre-ward ED vitals).

    Cohort & temporal protocol:
        - Adult inpatient admissions (``age >= min_age``, default 18) containing
          at least one general-ward transfer segment (non-ICU, non-ED, non-PACU
          careunit in ``transfers``; ``"Neuro Stepdown"`` is treated as a
          step-down ward rather than an ICU careunit).
        - Deterioration event time ``t_event`` is the earliest of:
          (a) subsequent ICU entry (first ICU transfer or ``icustays.intime``
          strictly after general-ward entry within the same admission; because
          MIMIC-IV ``transfers`` has no planned vs. unplanned flag, this
          includes all subsequent ICU entries, whether directly from the ward
          or via an intermediate unit such as OR or PACU), or
          (b) in-hospital death (``admissions.deathtime`` when
          ``hospital_expire_flag == 1``).
        - Prediction times ``t`` are placed along each general-ward segment at
          ``min_ward_hours``, ``min_ward_hours + sample_every_hours``, ...,
          strictly before ``min(ward_outtime, t_event, dischtime)``.
        - Label ``deterioration_24h`` is ``1`` when ``t_event`` exists and
          ``0 < (t_event - t) <= horizon_hours`` (default 24 h), else ``0``.
        - Strictly zero future leakage: only measurements available with
          ``timestamp <= t`` and within ``lookback_hours`` (default 24 h) of
          ``t`` enter a sample. Laboratory observations use ``storetime``
          (when results are clinically posted), falling back to ``charttime``
          only when ``storetime`` is missing.
        - NEWS2 Scale 2 heuristic proxy: clinical NEWS2 Scale 2 requires a
          clinician-prescribed 88-92% SpO2 target, which is not stored as a
          structured order in MIMIC-IV. When ``infer_hypercapnic_scale2=True``
          (default), ``hypercapnic_scale2`` is heuristically set to ``1.0``
          whenever the latest blood gas in the lookback window has
          ``pco2 > 45 mmHg`` and either ``ph >= 7.35`` (compensated chronic
          hypercapnia) or missing ``ph``. Set ``infer_hypercapnic_scale2=False``
          to disable this proxy and evaluate NEWS2 strictly on Scale 1.
        - Default bedside imputations: when at least one core vital sign is
          observed in the lookback window, missing oxygen-delivery records
          default to room air (``supplemental_o2 = 0.0``) and missing GCS
          records default to Alert (``avpu_level = 0.0``).

    Args:
        feature_set: ``"score_inputs"`` (8 NEWS2/MEWS bedside inputs) or
            ``"vitals_labs"`` (all 26 vital, laboratory, and context features).
        horizon_hours: Forward deterioration prediction horizon in hours.
        sample_every_hours: Spacing between consecutive prediction times on a
            general ward.
        min_ward_hours: Minimum elapsed hours after general-ward entry before
            the first prediction time.
        lookback_hours: Lookback window in hours for the most recent vital sign
            or laboratory measurement at or before ``t``.
        min_age: Minimum patient age in years (default 18).
        max_samples_per_admission: Optional cap on chronological prediction times
            per admission (default ``None``, retaining all prediction times across
            the entire general-ward stay so late deteriorators are not dropped;
            pass an integer to cap early-stay samples).
        require_any_vital: When ``True`` (default), skip prediction times with
            zero observed vital signs in the lookback window.
        infer_hypercapnic_scale2: When ``True`` (default), heuristically set
            ``hypercapnic_scale2 = 1.0`` when ``pco2 > 45`` and
            ``ph >= 7.35`` (or ``ph`` is missing). Set to ``False`` to keep
            ``hypercapnic_scale2 = 0.0`` and run NEWS2 on Scale 1 only.

    Examples:
        >>> from pyhealth.tasks import WardDeteriorationMIMIC4
        >>> task = WardDeteriorationMIMIC4(feature_set="vitals_labs")
        >>> task.task_name
        'WardDeteriorationMIMIC4'
        >>> len(task.feature_names)
        26
    """

    task_name: str = "WardDeteriorationMIMIC4"
    input_schema: ClassVar[dict[str, Any]] = {
        "features": (
            "tensor",
            {
                "normalization": "zscore",
                "missing_indicators": True,
                "impute_strategy": "zero",
            },
        ),
    }
    output_schema: ClassVar[dict[str, Any]] = {"deterioration_24h": "binary"}

    def __init__(
        self,
        feature_set: Literal["score_inputs", "vitals_labs"] = "vitals_labs",
        horizon_hours: float = 24.0,
        sample_every_hours: float = 6.0,
        min_ward_hours: float = 0.0,
        lookback_hours: float = 24.0,
        min_age: float = 18.0,
        max_samples_per_admission: int | None = None,
        require_any_vital: bool = True,
        infer_hypercapnic_scale2: bool = True,
    ) -> None:
        if feature_set not in WARD_DETERIORATION_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {WARD_DETERIORATION_FEATURE_SETS}, "
                f"got {feature_set!r}."
            )
        if horizon_hours <= 0:
            raise ValueError(f"horizon_hours must be > 0, got {horizon_hours}.")
        if sample_every_hours <= 0:
            raise ValueError(
                f"sample_every_hours must be > 0, got {sample_every_hours}."
            )
        if lookback_hours <= 0:
            raise ValueError(f"lookback_hours must be > 0, got {lookback_hours}.")
        self.feature_set = feature_set
        self.horizon_hours = float(horizon_hours)
        self.sample_every_hours = float(sample_every_hours)
        self.min_ward_hours = float(min_ward_hours)
        self.lookback_hours = float(lookback_hours)
        self.min_age = float(min_age)
        self.max_samples_per_admission = max_samples_per_admission
        self.require_any_vital = bool(require_any_vital)
        self.infer_hypercapnic_scale2 = bool(infer_hypercapnic_scale2)

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Ordered feature names packed into the ``features`` tensor."""
        if self.feature_set == "score_inputs":
            return SCORE_INPUT_FEATURES
        return ALL_DETERIORATION_FEATURES

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        admissions = patient.get_events(event_type="admissions")
        if not admissions:
            return []

        patients_rows = patient.get_events(event_type="patients")
        pat_row = patients_rows[0] if patients_rows else None
        gender_raw = str(_extract_attr(pat_row, "gender") or "").strip().upper()
        sex_label = gender_raw if gender_raw in ("M", "F") else "unknown"
        sex_male = 1.0 if sex_label == "M" else (0.0 if sex_label == "F" else float("nan"))

        transfers = patient.get_events(event_type="transfers")
        icustays = patient.get_events(event_type="icustays")
        chartevents = patient.get_events(event_type="chartevents")
        labevents = patient.get_events(event_type="labevents")
        ed_vitals = patient.get_events(event_type="vitalsign")
        ed_triage = patient.get_events(event_type="triage")

        # Build timestamped observation list once per patient
        obs: list[tuple[datetime, str, float]] = self._collect_observations(
            chartevents=chartevents,
            labevents=labevents,
            ed_vitals=ed_vitals,
            ed_triage=ed_triage,
        )
        obs.sort(key=lambda row: row[0])

        # Group transfers and ICU stays by hadm_id
        transfers_by_adm: dict[str, list[Any]] = {}
        for tr in transfers:
            hid = str(_extract_attr(tr, "hadm_id") or "")
            if hid:
                transfers_by_adm.setdefault(hid, []).append(tr)

        icu_times_by_adm: dict[str, list[datetime]] = {}
        for icu in icustays:
            hid = str(_extract_attr(icu, "hadm_id") or "")
            t_in = _parse_time(getattr(icu, "timestamp", None))
            if hid and t_in is not None:
                icu_times_by_adm.setdefault(hid, []).append(t_in)

        samples: list[dict[str, Any]] = []
        horizon_td = timedelta(hours=self.horizon_hours)
        step_td = timedelta(hours=self.sample_every_hours)
        min_ward_td = timedelta(hours=self.min_ward_hours)
        lookback_td = timedelta(hours=self.lookback_hours)

        for adm in admissions:
            hadm_id = str(_extract_attr(adm, "hadm_id") or "")
            admittime = _parse_time(getattr(adm, "timestamp", None))
            dischtime = _parse_time(_extract_attr(adm, "dischtime"))
            if not hadm_id or admittime is None:
                continue

            age_val: float | None = None
            if pat_row is not None:
                age_val = mimic4_age_at(pat_row, admittime)
            if age_val is not None and age_val < self.min_age:
                continue

            expire_flag = _to_int(_extract_attr(adm, "hospital_expire_flag"))
            deathtime = (
                _parse_time(_extract_attr(adm, "deathtime"))
                if expire_flag == 1
                else None
            )

            adm_transfers = sorted(
                transfers_by_adm.get(hadm_id, []),
                key=lambda e: _parse_time(getattr(e, "timestamp", None)) or datetime.min,
            )

            # Collect all ICU entry timestamps for this admission
            icu_entries = list(icu_times_by_adm.get(hadm_id, []))
            ward_segments: list[tuple[datetime, datetime]] = []
            for tr in adm_transfers:
                ev_type = str(_extract_attr(tr, "eventtype") or "").strip().lower()
                if ev_type == "discharge":
                    continue
                careunit = _extract_attr(tr, "careunit")
                t_in = _parse_time(getattr(tr, "timestamp", None))
                t_out = _parse_time(_extract_attr(tr, "outtime")) or dischtime
                if t_in is None:
                    continue
                if is_icu_careunit(careunit):
                    icu_entries.append(t_in)
                elif is_general_ward_careunit(careunit) and t_out is not None and t_out > t_in:
                    ward_segments.append((t_in, t_out))

            if not ward_segments:
                continue

            icu_entries.sort()
            adm_sample_count = 0

            for seg_start, seg_end in ward_segments:
                # Unplanned ICU transfer or in-hospital death strictly after ward entry
                candidates: list[datetime] = [t for t in icu_entries if t > seg_start]
                if deathtime is not None and deathtime > seg_start:
                    candidates.append(deathtime)
                t_event = min(candidates) if candidates else None

                seg_limit = seg_end
                if t_event is not None and t_event < seg_limit:
                    seg_limit = t_event
                if dischtime is not None and dischtime < seg_limit:
                    seg_limit = dischtime

                pred_time = seg_start + min_ward_td
                while pred_time < seg_limit:
                    if (
                        self.max_samples_per_admission is not None
                        and adm_sample_count >= self.max_samples_per_admission
                    ):
                        break

                    win_start = pred_time - lookback_td
                    snapshot = self._snapshot_at(
                        obs,
                        win_start=win_start,
                        pred_time=pred_time,
                        infer_hypercapnic_scale2=self.infer_hypercapnic_scale2,
                    )
                    if self.require_any_vital and not snapshot["has_vital"]:
                        pred_time += step_td
                        continue

                    hours_on_ward = max(0.0, (pred_time - seg_start).total_seconds() / 3600.0)
                    raw_items: dict[str, Any] = dict(snapshot["values"])
                    raw_items["age"] = age_val if age_val is not None else float("nan")
                    raw_items["sex_male"] = sex_male
                    raw_items["sex"] = sex_label
                    raw_items["age_group"] = age_group_bucket(age_val)
                    raw_items["hours_on_ward"] = hours_on_ward

                    feature_vec = [
                        float(raw_items.get(name, float("nan")))
                        if raw_items.get(name) is not None
                        else float("nan")
                        for name in self.feature_names
                    ]

                    label = (
                        1
                        if (t_event is not None and timedelta(0) < (t_event - pred_time) <= horizon_td)
                        else 0
                    )

                    samples.append(
                        {
                            "patient_id": str(patient.patient_id),
                            "admission_id": hadm_id,
                            "prediction_time": pred_time.isoformat(),
                            "features": feature_vec,
                            "raw_items": raw_items,
                            "deterioration_24h": label,
                        }
                    )
                    adm_sample_count += 1
                    pred_time += step_td

        return samples

    def _collect_observations(
        self,
        chartevents: list[Any],
        labevents: list[Any],
        ed_vitals: list[Any],
        ed_triage: list[Any],
    ) -> list[tuple[datetime, str, float]]:
        obs: list[tuple[datetime, str, float]] = []

        # 1. ED triage and vitalsign events (if MIMIC4Dataset includes ed_root)
        for ev in list(ed_triage) + list(ed_vitals):
            ts = _parse_time(getattr(ev, "timestamp", None))
            if ts is None:
                continue
            hr = _in_bounds("heart_rate", _to_float(_extract_attr(ev, "heartrate")))
            if hr is not None:
                obs.append((ts, "heart_rate", hr))
            rr = _in_bounds("respiratory_rate", _to_float(_extract_attr(ev, "resprate")))
            if rr is not None:
                obs.append((ts, "respiratory_rate", rr))
            spo2 = _in_bounds("spo2", _to_float(_extract_attr(ev, "o2sat")))
            if spo2 is not None:
                obs.append((ts, "spo2", spo2))
            sbp = _in_bounds("sbp", _to_float(_extract_attr(ev, "sbp")))
            if sbp is not None:
                obs.append((ts, "sbp", sbp))
            dbp = _in_bounds("dbp", _to_float(_extract_attr(ev, "dbp")))
            if dbp is not None:
                obs.append((ts, "dbp", dbp))
            temp_c = _temperature_to_celsius(_to_float(_extract_attr(ev, "temperature")))
            if temp_c is not None:
                obs.append((ts, "temperature_c", temp_c))

        # 2. Chartevents (vitals, oxygen delivery, GCS)
        gcs_parts: dict[datetime, dict[str, float]] = {}
        for ev in chartevents:
            ts = _parse_time(getattr(ev, "timestamp", None))
            iid = _to_int(_extract_attr(ev, "itemid"))
            if ts is None or iid is None:
                continue
            cname = _CHART_ID_TO_NAME.get(iid)
            if cname is None:
                continue
            val = _to_float(_extract_attr(ev, "valuenum"))
            if val is None:
                val = _to_float(_extract_attr(ev, "value"))
            uom = str(_extract_attr(ev, "valueuom") or "")

            if cname in ("heart_rate", "respiratory_rate", "sbp", "dbp", "spo2"):
                v = _in_bounds(cname, val)
                if v is not None:
                    obs.append((ts, cname, v))
            elif cname == "temp_c":
                v = _in_bounds("temperature_c", val)
                if v is not None:
                    obs.append((ts, "temperature_c", v))
            elif cname == "temp_f":
                v = _temperature_to_celsius(val, unit=uom or "F")
                if v is not None:
                    obs.append((ts, "temperature_c", v))
            elif cname == "fio2" and val is not None:
                fio2_pct = val * 100.0 if 0.2 <= val <= 1.0 else val
                if 21.0 <= fio2_pct <= 100.0:
                    obs.append((ts, "supplemental_o2", 1.0 if fio2_pct > 21.5 else 0.0))
            elif cname == "o2_device":
                raw_txt = str(_extract_attr(ev, "value") or "").strip().lower()
                if raw_txt:
                    is_ra = (
                        raw_txt in _ROOM_AIR_EXACT_TOKENS
                        or _ROOM_AIR_WORD_RE.search(raw_txt) is not None
                    )
                    obs.append((ts, "supplemental_o2", 0.0 if is_ra else 1.0))
            elif cname == "gcs_total" and val is not None:
                avpu = _gcs_to_avpu(val)
                if avpu is not None:
                    obs.append((ts, "avpu_level", float(avpu)))
            elif cname in ("gcs_eye", "gcs_verbal", "gcs_motor") and val is not None:
                gcs_parts.setdefault(ts, {})[cname] = val

        for ts, parts in gcs_parts.items():
            if len(parts) == 3:
                avpu = _gcs_to_avpu(sum(parts.values()))
                if avpu is not None:
                    obs.append((ts, "avpu_level", float(avpu)))

        # 3. Hospital labevents (use storetime when present for clinical availability)
        for ev in labevents:
            ts = _parse_time(_extract_attr(ev, "storetime"))
            if ts is None:
                ts = _parse_time(getattr(ev, "timestamp", None))
            iid = _to_int(_extract_attr(ev, "itemid"))
            if ts is None or iid is None:
                continue
            lname = _LAB_ID_TO_NAME.get(iid)
            if lname is None:
                continue
            val = _to_float(_extract_attr(ev, "valuenum"))
            if val is None:
                val = _to_float(_extract_attr(ev, "value"))
            if lname == "spo2_lab":
                v = _in_bounds("spo2", val)
                if v is not None:
                    obs.append((ts, "spo2", v))
            elif lname == "fio2_lab" and val is not None:
                fio2_pct = val * 100.0 if 0.2 <= val <= 1.0 else val
                if 21.0 <= fio2_pct <= 100.0:
                    obs.append((ts, "supplemental_o2", 1.0 if fio2_pct > 21.5 else 0.0))
            else:
                v = _in_bounds(lname, val)
                if v is not None:
                    obs.append((ts, lname, v))

        return obs

    @staticmethod
    def _snapshot_at(
        obs: list[tuple[datetime, str, float]],
        win_start: datetime,
        pred_time: datetime,
        infer_hypercapnic_scale2: bool = True,
    ) -> dict[str, Any]:
        """Take the last observation of each variable inside ``[win_start, pred_time]``."""
        latest: dict[str, float] = {}
        start_idx = bisect_left(obs, (win_start, "", float("-inf")))
        for ts, name, val in obs[start_idx:]:
            if ts > pred_time:
                break
            latest[name] = val

        # Derive hypercapnic respiratory failure proxy (NEWS2 Scale 2)
        pco2 = latest.get("pco2")
        ph = latest.get("ph")
        if (
            infer_hypercapnic_scale2
            and pco2 is not None
            and pco2 > 45.0
            and (ph is None or ph >= 7.35)
        ):
            latest["hypercapnic_scale2"] = 1.0
        else:
            latest.setdefault("hypercapnic_scale2", 0.0)

        # Default supplemental_o2 to room air (0.0) and avpu_level to Alert (0.0)
        # only when vitals are observed without recorded oxygen/GCS abnormality,
        # matching standard NEWS2/MEWS EHR scoring conventions.
        core_vitals = ("respiratory_rate", "spo2", "sbp", "heart_rate", "temperature_c")
        has_vital = any(k in latest for k in core_vitals)
        if has_vital:
            latest.setdefault("supplemental_o2", 0.0)
            latest.setdefault("avpu_level", 0.0)

        return {"has_vital": has_vital, "values": latest}
