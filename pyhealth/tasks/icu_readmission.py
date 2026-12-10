"""ICU readmission prediction tasks (Barbieri et al., Scientific Reports 2020).

Stage 1 of BTY-73: defines the 30-day ICU readmission cohort,
clinical labels, static covariates, and paired (timestamp, code) event
streams on MIMIC-III without neural network model implementations.

Paper:
    Sebastiano Barbieri, James Kemp, Oscar Perez-Concha, Sradha Kotwal,
    Martin Gallagher, Angus Ritchie, and Louisa Jorm.
    "Benchmarking Deep Learning Architectures for Predicting Readmission to
    the ICU and Describing Patients-at-Risk."
    Scientific Reports 10, 1111 (2020).
    https://www.nature.com/articles/s41598-020-58053-z
"""

import logging
from datetime import date, datetime, timedelta
from typing import Any, ClassVar, Literal, NamedTuple

from pyhealth.data import Event, Patient
from pyhealth.tasks import BaseTask

logger = logging.getLogger(__name__)

_ADMISSION_TYPES = ("EMERGENCY", "URGENT", "ELECTIVE")
_ADMISSION_LOCATIONS = (
    "EMERGENCY ROOM ADMIT",
    "PHYS REFERRAL/NORMAL DELI",
    "TRANSFER FROM HOSP/EXTRAM",
)
_INSURANCES = ("Medicare", "Medicaid", "Private", "Government", "Self Pay")
_MARITAL_STATUSES = ("MARRIED", "SINGLE", "WIDOWED", "DIVORCED")
_ETHNICITY_PREFIXES = (
    "WHITE",
    "BLACK",
    "HISPANIC",
    "ASIAN",
)


def _parse_datetime(value: Any) -> datetime | None:
    """Parse a datetime, date, or timestamp string; return None if invalid."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d", "%Y-%m-%dT%H:%M:%S"):
            try:
                return datetime.strptime(text, fmt)
            except ValueError:
                continue
    return None


def _one_hot(value: str | None, categories: tuple[str, ...]) -> list[float]:
    """Encode ``value`` into ``len(categories) + 1`` slots (last is OTHER)."""
    vec = [0.0] * (len(categories) + 1)
    if value:
        upper = str(value).strip().upper()
        for idx, cat in enumerate(categories):
            if upper == cat.upper():
                vec[idx] = 1.0
                return vec
    vec[-1] = 1.0
    return vec


def _one_hot_prefix(
    value: str | None, prefixes: tuple[str, ...]
) -> list[float]:
    """Encode ``value`` by prefix match into ``len(prefixes) + 1`` slots."""
    vec = [0.0] * (len(prefixes) + 1)
    if value:
        upper = str(value).strip().upper()
        for idx, prefix in enumerate(prefixes):
            if upper.startswith(prefix):
                vec[idx] = 1.0
                return vec
    vec[-1] = 1.0
    return vec


def _safe_str(event: Any, attr: str) -> str | None:
    """Return stripped non-empty string attribute from an event, or None."""
    val = getattr(event, attr, None)
    if val is None:
        return None
    text = str(val).strip()
    if not text or text.lower() in ("nan", "none", "nat"):
        return None
    return text


class _Mortality(NamedTuple):
    """Internal mortality record with explicit source precision.

    ``precision`` describes how precisely the source recorded the death:

    - ``"timestamp"``: ``value`` is an exact death :class:`datetime` from an
      admission ``deathtime``.
    - ``"date"``: ``value`` is a calendar :class:`date` from a date-only
      ``dod``, ``dod_hosp``, or ``dod_ssn`` field.  It carries day-level
      precision only and must not be expanded to midnight or end-of-day.

    ``_extract_patient_death`` returns ``None`` instead of an instance when
    no mortality information is known.
    """

    precision: Literal["timestamp", "date"]
    value: datetime | date


class ICUReadmissionMIMIC3(BaseTask):
    """30-day ICU readmission prediction task for MIMIC-III.

    Implements an ICU-stay-level 30-day readmission baseline cohort,
    clinical labeling, static features, and irregular multi-stream event
    extraction inspired by Barbieri et al. (*Scientific Reports*, 2020) for
    :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Note:
        This task implements **stage one** of bounty ``BTY-73`` (cohort,
        labeling, and data representation). Time-aware attention and neural
        ODE benchmark models are separate follow-up contributions.

    Cohort & Labeling Rules:
        - Each valid stay in ``icustays`` (valid ``intime`` and ``outtime``
          with ``outtime >= intime``) is evaluated at ICU discharge.
        - **Minor exclusion:** If ``exclude_minors=True``, stays where age at
          ICU discharge is under 18 years (or ``dob`` is unparseable) are
          excluded.
        - **In-ICU death exclusion:** Stays where death occurs during
          ``[intime, outtime]`` (via patient ``dod``/``dod_hosp``/``dod_ssn``
          or admission ``deathtime`` / ``hospital_expire_flag`` at discharge)
          are excluded.
        - **Post-discharge death exclusion:** Stays where the patient dies
          within ``window`` after ``outtime`` without a prior ICU readmission
          are excluded (censoring competing mortality risk).
        - **Label:** ``1`` if a subsequent non-overlapping ICU stay starts
          within ``outtime <= next_intime <= outtime + window`` (after
          skipping any transfer stays within ``min_gap``); ``0`` otherwise.
        - **Planned vs. unplanned limitation:** MIMIC-III ``ICUSTAYS`` does
          not provide a reliable planned/unplanned readmission flag, so all
          qualifying subsequent ICU stays within ``window`` are labeled ``1``.

    Temporal Leakage Prevention & Deviations from Paper:
        - **ICD codes (``diagnoses_icd``, ``procedures_icd``):** In
          PyHealth's ``mimic3.yaml``, ICD codes carry hospital ``dischtime``
          as their timestamp. Unlike the paper's simplifying assumption that
          ICD codes are immediately available at ICU discharge, this task
          strictly requires ``dischtime <= current_outtime`` so codes from
          ongoing or future hospitalizations never leak.
        - **Prescriptions (``prescriptions``):** MIMIC-III ``startdate`` is
          date-only (``00:00:00``). Midnight timestamps on the ICU discharge
          calendar day (``startdate.date() == outtime.date()``) cannot prove
          pre-discharge administration and are **excluded**; non-midnight
          timestamps require ``intime <= startdate <= outtime``.
        - **Static features (29-D vs. paper's 23-D):** Uses fixed,
          dataset-independent one-hot groups (all 4 ``admission_type``
          slots plus fixed demographic/insurance categories) rather than
          data-dependent ``< 100``-stay rare-category merging.
        - **Chart events:** Emits raw ``CHART_<itemid>`` tokens rather than
          OASIS-binned vital-sign codes (configurable via
          ``include_chartevents``).
        - **Elapsed times:** ``dp`` stores elapsed **days** prior to
          ``current_outtime``; ``cp`` stores elapsed **hours** prior to
          ``current_outtime``. Events are ordered chronologically, and empty
          streams emit ``([0.0], [])`` so batch collation preserves timestamps.

    Args:
        window: Readmission horizon after ICU discharge. Defaults to 30 days.
        exclude_minors: Whether to exclude patients under 18 at ICU
            discharge. Defaults to True.
        include_chartevents: Whether to include ``chartevents`` in ``cp``
            alongside ``prescriptions``. Defaults to True.
        min_gap: Optional minimum gap after ``outtime``; subsequent stays
            starting within ``min_gap`` are treated as administrative
            transfers rather than readmissions. Defaults to None.
        **kwargs: Additional keyword arguments passed to
            :class:`~pyhealth.tasks.BaseTask`.

    Examples:
        >>> from pyhealth.tasks import ICUReadmissionMIMIC3
        >>> task = ICUReadmissionMIMIC3()
        >>> task.task_name
        'ICUReadmissionMIMIC3'
        >>> sorted(task.input_schema.keys())
        ['cp', 'dp', 'stat']
        >>> task.output_schema
        {'readmission': 'binary'}
    """

    task_name: str = "ICUReadmissionMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {
        "dp": "stagenet",
        "cp": "stagenet",
        "stat": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"readmission": "binary"}

    def __init__(
        self,
        window: timedelta = timedelta(days=30),
        exclude_minors: bool = True,
        include_chartevents: bool = True,
        min_gap: timedelta | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.window = window
        self.exclude_minors = exclude_minors
        self.include_chartevents = include_chartevents
        self.min_gap = min_gap

    @staticmethod
    def _extract_patient_death(
        patient_event: Event, admissions: list[Event]
    ) -> _Mortality | None:
        """Return a precision-preserving patient death record, if known.

        Priority:
        - Prefer timestamped admission ``deathtime`` values, keeping them as
          exact ``datetime`` values with ``"timestamp"`` precision.
        - Fall back to the date-only ``dod``/``dod_hosp``/``dod_ssn`` fields,
          keeping them as calendar ``date`` values with ``"date"`` precision.

        Date-only DOD values are deliberately not converted to midnight or
        end-of-day timestamps; the returned record exposes their day-level
        precision so callers can apply calendar semantics explicitly.

        Returns ``None`` when no mortality information is available.
        """

        # Prefer timestamped deathtime from admissions (more precise).
        deathtime_candidates: list[datetime] = []
        for adm in admissions:
            dt = _parse_datetime(getattr(adm, "deathtime", None))
            if dt is not None:
                deathtime_candidates.append(dt)

        if deathtime_candidates:
            return _Mortality("timestamp", min(deathtime_candidates))

        # Fall back to date-only DOD fields, preserving day-level precision.
        dod_candidates: list[date] = []
        for attr in ("dod", "dod_hosp", "dod_ssn"):
            dt = _parse_datetime(getattr(patient_event, attr, None))
            if dt is not None:
                dod_candidates.append(dt.date())

        if dod_candidates:
            return _Mortality("date", min(dod_candidates))

        return None

    @staticmethod
    def _compute_age_years(dob: datetime, ref_time: datetime) -> float:
        """Compute age in years, clamping MIMIC-III >89 date-shifted ages."""
        age = (ref_time - dob).total_seconds() / (365.25 * 86400.0)
        return min(age, 90.0)

    def _build_static_features(
        self,
        patient_event: Event,
        adm: Event | None,
        intime: datetime,
        outtime: datetime,
        dob: datetime | None,
        prior_icu_count_1y: int,
    ) -> list[float]:
        """Build fixed-width (29-D) static clinical feature vector."""
        age = (
            max(0.0, self._compute_age_years(dob, outtime))
            if dob is not None
            else 0.0
        )
        gender = _safe_str(patient_event, "gender")
        is_male = 1.0 if gender and gender.upper() == "M" else 0.0
        icu_los_days = max(0.0, (outtime - intime).total_seconds() / 86400.0)

        pre_icu_hosp_los_days = 0.0
        if adm is not None:
            admittime = _parse_datetime(adm.timestamp)
            if admittime is not None and intime >= admittime:
                pre_icu_hosp_los_days = (
                    intime - admittime
                ).total_seconds() / 86400.0

        adm_type = _safe_str(adm, "admission_type") if adm else None
        adm_loc = _safe_str(adm, "admission_location") if adm else None
        insurance = _safe_str(adm, "insurance") if adm else None
        marital = _safe_str(adm, "marital_status") if adm else None
        ethnicity = _safe_str(adm, "ethnicity") if adm else None

        return (
            [
                age,
                is_male,
                icu_los_days,
                pre_icu_hosp_los_days,
                float(prior_icu_count_1y),
            ]
            + _one_hot(adm_type, _ADMISSION_TYPES)
            + _one_hot(adm_loc, _ADMISSION_LOCATIONS)
            + _one_hot(insurance, _INSURANCES)
            + _one_hot(marital, _MARITAL_STATUSES)
            + _one_hot_prefix(ethnicity, _ETHNICITY_PREFIXES)
        )

    def _extract_dp_stream(
        self,
        patient: Patient,
        outtime: datetime,
        hadm_dischtimes: dict[str, datetime],
    ) -> tuple[list[float], list[str]]:
        """Extract diagnoses and procedures available by ``outtime``."""
        events_list: list[tuple[datetime, str]] = []

        for event_type, prefix in (
            ("diagnoses_icd", "DIAG_"),
            ("procedures_icd", "PROC_"),
        ):
            for ev in patient.get_events(event_type=event_type):
                code = _safe_str(ev, "icd9_code")
                if not code:
                    continue
                ev_time = _parse_datetime(ev.timestamp)
                if ev_time is None:
                    hadm_id = _safe_str(ev, "hadm_id")
                    if hadm_id and hadm_id in hadm_dischtimes:
                        ev_time = hadm_dischtimes[hadm_id]
                if ev_time is None or ev_time > outtime:
                    continue
                events_list.append((ev_time, f"{prefix}{code}"))

        if not events_list:
            return ([0.0], [])

        events_list.sort(key=lambda item: (item[0], item[1]))
        times_days = [
            max(0.0, (outtime - ts).total_seconds() / 86400.0)
            for ts, _ in events_list
        ]
        codes = [code for _, code in events_list]
        return (times_days, codes)

    def _extract_cp_stream(
        self,
        patient: Patient,
        intime: datetime,
        outtime: datetime,
        hadm_id: str | None,
        icustay_id: str | None,
    ) -> tuple[list[float], list[str]]:
        """Extract medications and chart events within ``[intime, outtime]``."""
        events_list: list[tuple[datetime, str]] = []

        for ev in patient.get_events(event_type="prescriptions"):
            ev_hadm = _safe_str(ev, "hadm_id")
            if hadm_id and ev_hadm and ev_hadm != hadm_id:
                continue
            ev_time = _parse_datetime(ev.timestamp)
            if ev_time is None or ev_time < intime or ev_time > outtime:
                continue
            # MIMIC-III prescriptions startdate is date-only (00:00:00).
            # Exclude midnight timestamps on the discharge calendar day because
            # post-discharge prescriptions on that day also carry 00:00:00.
            if (
                ev_time.hour == 0
                and ev_time.minute == 0
                and ev_time.second == 0
                and ev_time.microsecond == 0
                and ev_time.date() >= outtime.date()
            ):
                continue
            code = _safe_str(ev, "ndc") or _safe_str(ev, "drug")
            if not code:
                continue
            events_list.append((ev_time, f"MED_{code}"))

        if self.include_chartevents:
            chart_events: list[tuple[datetime, str]] = []
            for ev in patient.get_events(event_type="chartevents"):
                ev_icu = _safe_str(ev, "icustay_id")
                if icustay_id and ev_icu and ev_icu != icustay_id:
                    continue
                ev_time = _parse_datetime(ev.timestamp)
                if ev_time is None or ev_time < intime or ev_time > outtime:
                    continue
                itemid = _safe_str(ev, "itemid")
                if not itemid:
                    continue
                chart_events.append((ev_time, f"CHART_{itemid}"))

            # Deduplicate consecutive identical chart codes, keeping latest
            chart_events.sort(key=lambda item: (item[0], item[1]))
            deduped_charts: list[tuple[datetime, str]] = []
            for ts, code in chart_events:
                if deduped_charts and deduped_charts[-1][1] == code:
                    deduped_charts[-1] = (ts, code)
                else:
                    deduped_charts.append((ts, code))
            events_list.extend(deduped_charts)

        if not events_list:
            return ([0.0], [])

        events_list.sort(key=lambda item: (item[0], item[1]))
        times_hours = [
            max(0.0, (outtime - ts).total_seconds() / 3600.0)
            for ts, _ in events_list
        ]
        codes = [code for _, code in events_list]
        return (times_hours, codes)

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Generate 30-day ICU readmission samples for one patient.

        Mortality handling preserves the precision of the source record.
        Exact death timestamps support clock-time ordering (a readmission at
        the death timestamp is accepted).  Date-only DOD records are compared
        as calendar dates: death on or before the ICU discharge date excludes
        the stay, readmission must fall on a strictly earlier date than death,
        and the boundary day of the prediction window is treated
        conservatively.
        """
        patient_events: list[Event] = patient.get_events(event_type="patients")
        if not patient_events:
            return []
        patient_event = patient_events[0]
        dob = _parse_datetime(getattr(patient_event, "dob", None))

        admissions: list[Event] = patient.get_events(event_type="admissions")
        adm_map: dict[str, Event] = {}
        hadm_dischtimes: dict[str, datetime] = {}
        for adm in admissions:
            hid = _safe_str(adm, "hadm_id")
            if hid:
                adm_map[hid] = adm
                disch = _parse_datetime(getattr(adm, "dischtime", None))
                if disch is not None:
                    hadm_dischtimes[hid] = disch

        mortality = self._extract_patient_death(patient_event, admissions)
        death_ts: datetime | None = None
        death_date: date | None = None
        if mortality is not None:
            if mortality.precision == "timestamp" and isinstance(
                mortality.value, datetime
            ):
                death_ts = mortality.value
            elif mortality.precision == "date" and isinstance(
                mortality.value, date
            ):
                death_date = mortality.value

        raw_stays: list[Event] = patient.get_events(event_type="icustays")
        valid_stays: list[tuple[datetime, datetime, str, Event]] = []
        for stay in raw_stays:
            intime = _parse_datetime(stay.timestamp)
            outtime = _parse_datetime(getattr(stay, "outtime", None))
            if intime is None or outtime is None or outtime < intime:
                continue
            stay_id = _safe_str(stay, "icustay_id") or ""
            valid_stays.append((intime, outtime, stay_id, stay))

        valid_stays.sort(key=lambda item: (item[0], item[1], item[2]))
        if not valid_stays:
            return []

        samples: list[dict[str, Any]] = []
        for idx, (intime, outtime, icustay_id, stay) in enumerate(valid_stays):
            if self.exclude_minors:
                if dob is None:
                    continue
                age_years = outtime.year - dob.year - (
                    (outtime.month, outtime.day) < (dob.month, dob.day)
                )
                if age_years < 18:
                    continue

            # Exclude death up to and including ICU discharge.  For an exact
            # timestamp this covers deaths before admission and during the
            # stay; for a date-only record it covers the discharge calendar
            # day, whose exact ordering within the day is unknown.
            if death_ts is not None and death_ts <= outtime:
                continue
            if death_date is not None and death_date <= outtime.date():
                continue

            hadm_id = _safe_str(stay, "hadm_id")
            adm = adm_map.get(hadm_id) if hadm_id else None

            if adm is not None:
                expire_flag = _safe_str(adm, "hospital_expire_flag")
                adm_disch = (
                    hadm_dischtimes.get(hadm_id) if hadm_id else None
                )
                if (
                    expire_flag == "1"
                    and adm_disch is not None
                    and abs((adm_disch - outtime).total_seconds()) <= 60.0
                ):
                    continue

            # Find first subsequent non-overlapping ICU stay (skipping
            # administrative transfers within min_gap if configured)
            next_intime: datetime | None = None
            for next_in, _, _, _ in valid_stays[idx + 1 :]:
                if next_in < outtime:
                    continue
                if (
                    self.min_gap is not None
                    and (next_in - outtime) <= self.min_gap
                ):
                    continue
                next_intime = next_in
                break

            if next_intime is not None and (next_intime - outtime) <= self.window:
                if death_ts is not None:
                    # Exact ordering preserves the existing equality policy.
                    has_valid_readmission = next_intime <= death_ts
                elif death_date is not None:
                    # Date-only ordering requires a strictly earlier calendar
                    # day; same-day events cannot be ordered.
                    has_valid_readmission = next_intime.date() < death_date
                else:
                    has_valid_readmission = True
            else:
                has_valid_readmission = False

            if has_valid_readmission:
                label = 1
            elif (
                death_ts is not None
                and outtime < death_ts <= outtime + self.window
            ):
                # No valid earlier readmission: censor mortality in window.
                continue
            elif death_date is not None and (
                outtime.date() < death_date <= (outtime + self.window).date()
            ):
                # Date-only records include the boundary calendar day
                # conservatively because ordering within the day is unknown.
                continue
            else:
                label = 0

            one_year_ago = outtime - timedelta(days=365)
            prior_1y = sum(
                1
                for _, prior_out, _, _ in valid_stays[:idx]
                if one_year_ago <= prior_out < intime
            )

            stat = self._build_static_features(
                patient_event=patient_event,
                adm=adm,
                intime=intime,
                outtime=outtime,
                dob=dob,
                prior_icu_count_1y=prior_1y,
            )
            dp = self._extract_dp_stream(patient, outtime, hadm_dischtimes)
            cp = self._extract_cp_stream(
                patient, intime, outtime, hadm_id, icustay_id or None
            )

            samples.append(
                {
                    "visit_id": icustay_id or hadm_id or str(idx),
                    "patient_id": patient.patient_id,
                    "dp": dp,
                    "cp": cp,
                    "stat": stat,
                    "readmission": label,
                }
            )

        return samples
