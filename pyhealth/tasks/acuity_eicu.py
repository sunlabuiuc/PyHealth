"""Real-time ICU acuity and life-sustaining therapy prediction on eICU-CRD.

The prediction setting of APRICOT-M (Contreras et al., "Real-time prediction
of intensive care unit patient acuity and therapy requirements using
state-space modelling", Nature Communications 16, 7315 (2025),
https://doi.org/10.1038/s41467-025-62121-1) on eICU, following
:class:`~pyhealth.tasks.ICUAcuityMIMIC4`. eICU has no table of therapy start
and end times, so the periods are derived from charted observations.

This is a clean reimplementation from the paper's Methods. The authors' code
(https://github.com/iheallab/apricotM) is GPL-3.0, so no code was copied; it
was only read to confirm details the paper leaves open (which eICU records
mark each therapy, and the 24-hour vasopressor gap).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .acuity_mimic4 import _REQUIRED_VITALS, ICUAcuityMIMIC4
from .yaib_eicu import _DYNAMIC_FEATURES, _TABLE_OFFSETS, _YAIBEICUTask

# respiratoryCharting labels charted for a ventilated patient.
VENTILATOR_LABELS = (
    "PEEP",
    "Total RR",
    "Vent Rate",
    "Tidal Volume (set)",
    "Tidal Volume Observed (VT)",
    "Tidal Volume, Delivered",
)
# treatment strings of continuous renal replacement therapy.
CRRT_TREATMENTS = ("renal|dialysis|C V V H", "renal|dialysis|C V V H D")
# infusionDrug names, matched in lower case. "norepinephrine" comes before
# "epinephrine", which it contains; the brand names are the ones eICU sites
# chart instead of the generic name.
VASOPRESSOR_REGEX = (
    r"(norepinephrine|levophed|epinephrine|phenylephrine|neo-? ?synephrine"
    r"|vasopressin|dopamine)"
)
_VASOPRESSOR_BRANDS = {
    "levophed": "norepinephrine",
    "neosynephrine": "phenylephrine",
}
# A day or more between records of a vasopressor starts a new period.
VASOPRESSOR_GAP_MINUTES = 24 * 60
# intakeOutput labels of transfused blood products.
BLOOD_PRODUCT_REGEX = (
    r"(?i)(\bp?rbcs?\b|red (blood )?cells?|whole blood|\bffp\b|\bplasma\b"
    r"|platelet|cell saver|^blood products?$)"
)
# Plasma-Lyte is a crystalloid fluid, not plasma.
_NOT_TRANSFUSED_REGEX = r"(?i)(output|loss|cryo|plasma[- ]?lyte)"
# One unit of blood product, and the units in 24 hours of a massive transfusion.
TRANSFUSION_UNIT_ML = 200.0
MASSIVE_TRANSFUSION_UNITS = 10.0


def therapy_periods(
    observations: Iterable[tuple[float, bool]], max_gap: float | None = None
) -> list[tuple[float, float]]:
    """Periods in which a charted therapy is on.

    A period starts at the first "on" observation and ends at the next "off"
    one, or at the last observation if the therapy is never charted off.
    Where both are charted at the same time, "on" wins.

    Args:
        observations: ``(offset, on)`` pairs, offsets in minutes since ICU
            admission, in any order.
        max_gap: With a value, ``max_gap`` minutes or more without an
            observation also end a period, at its last observation.

    Returns:
        ``(start, end)`` per period, in time order. A lone "on" observation
        gives a period with ``start == end``.

    Examples:
        Ventilator settings at 0 and 60, extubated at 90, settings at 300:

        >>> therapy_periods([(0, True), (60, True), (90, False), (300, True)])
        [(0, 90), (300, 300)]
        >>> therapy_periods([(0, True), (60, True), (3000, True)], max_gap=1440)
        [(0, 60), (3000, 3000)]
    """
    states: dict[float, bool] = {}
    for offset, on in observations:
        states[offset] = states.get(offset, False) or on
    periods: list[tuple[float, float]] = []
    start = previous = None
    for offset in sorted(states):
        if (
            start is not None
            and max_gap is not None
            and offset - previous >= max_gap
        ):
            periods.append((start, previous))
            start = None
        if states[offset] and start is None:
            start = offset
        elif not states[offset] and start is not None:
            periods.append((start, offset))
            start = None
        previous = offset
    if start is not None:
        periods.append((start, previous))
    return periods


class _MinutesAsHours:
    """A patient whose measurement offsets are 60 times too large.

    :meth:`ICUAcuityEICU._measurements` reads the parent's measurements
    through it.
    """

    def __init__(self, patient: Any) -> None:
        self._patient = patient

    def get_events(self, event_type: str, return_df: bool = True) -> pl.DataFrame:
        events = self._patient.get_events(event_type=event_type, return_df=return_df)
        offset = pl.col(f"{event_type}/{_TABLE_OFFSETS[event_type]}")
        return events.with_columns(offset.cast(pl.Float64, strict=False) * 60)


class ICUAcuityEICU(_YAIBEICUTask):
    """Next-4-hour ICU acuity, acuity transitions and therapy changes (eICU).

    Works with :class:`~pyhealth.datasets.eICUDataset`. The fields, the 12
    labels (:attr:`LABELS`) and the interval rules are those of
    :class:`~pyhealth.tasks.ICUAcuityMIMIC4`.

    Cohort (paper Methods): every ICU stay of an adult (age 18 or more) that
    lasts between ``min_stay_hours`` (8) hours and ``max_stay_days`` (30)
    days and has at least one measurement of each of the six routine vital
    signs (heart rate, respiratory rate, systolic and diastolic blood
    pressure, temperature and oxygen saturation) during the stay.

    Each stay is cut into 4-hour intervals from ICU admission. An interval is
    ``unstable`` when a life-sustaining therapy is present in it, and
    ``stable`` otherwise. The last interval is ``deceased`` when the patient
    died in the ICU (``unitdischargestatus`` "Expired" or
    ``unitdischargelocation`` "Death") and ``discharge`` when the patient
    left the ICU alive (with ``discharge_home_only``, only when
    ``unitdischargelocation`` is "Home"; otherwise it keeps its stable or
    unstable state). Without a unit discharge status or location of death,
    the outcome is unknown and the sample predicting the last interval is
    dropped.

    eICU charts observations, not start and end times, so therapy periods are
    derived (see :func:`~pyhealth.tasks.acuity_eicu.therapy_periods`):

    - **Mechanical ventilation**: on at each ventilator setting in
      ``respiratorycharting`` and at each care plan entry of an intubated
      airway or a ventilated patient; off at a care plan entry of a patient
      who is not intubated, breathes spontaneously or has non-invasive
      ventilation. At the same time, a ventilator setting outranks the
      care plan, and the care plan's ventilation entry its airway entry (a
      patient with a chronic tracheostomy may breathe spontaneously).
    - **Vasopressors**: records of norepinephrine, epinephrine,
      phenylephrine, vasopressin or dopamine in ``infusiondrug``, by drug. A
      rate of 0 ends the period, and so do 24 hours without a record.
    - **CRRT**: from the first to the last CVVH or CVVHD entry in
      ``treatment``, or to ICU discharge if one is active upon discharge.
    - **Massive transfusion** (``include_massive_transfusion``): present for
      as long as the blood products recorded in ``intakeoutput`` over the
      past 24 hours add up to at least 10 units (2,000 mL, at 200 mL per
      unit), so up to 24 hours after the last one. It sets the state, and
      has no label of its own. The paper gives no separate duration. It
      calls a patient unstable who "had a massive blood transfusion (> 10
      units in the last 24 h)" and takes its acuity definition from Ren et
      al. (2020, https://arxiv.org/abs/2005.05163), who check "for each
      four-hour interval" whether the total "in the prior 24 hours met or
      exceeded 10 units". The authors' eICU code instead marks only the
      times of the records that reach the total, and
      :class:`~pyhealth.tasks.ICUAcuityMIMIC4` uses the charted start and
      end of MIMIC-IV's massive transfusion procedure.

    A period that is never charted off ends at the last observation, so a
    "stop" can mean that charting stopped. A ventilation or CRRT period also
    runs across any gap in charting until an "off" entry or the last "on"
    one, as in the authors' code. Care plan and ``treatment``
    entries are written when the clinical team documents them, often hours
    after a therapy starts or stops, so onsets and stops can be late, and
    inputs such as FiO2 may already reflect a therapy whose labeled onset is
    in the next interval. The care plan and therapy records themselves are
    used for the labels only.

    The CVVH and CVVHD ``treatment`` strings and the care plan values were
    checked only on synthetic data and the open eICU demo, not on the full
    eICU-CRD, which may chart these therapies under other values too.

    One sample per stay and interval ``j >= 1`` (the prediction window) whose
    observation window, hours ``[4(j - 1), 4j)``, has at least one event:

    - ``events``: the 48 YAIB labs and vitals (see
      :class:`~pyhealth.tasks.YAIBMortalityEICU`) of the observation window
      as (time, variable, value) triplets, not resampled or imputed.
    - ``static``: age, sex, height and weight.
    - ``acuity``: the 12 binary labels.
    - ``stay_id``, ``window`` (``j``) and ``hospital_id`` (-1 if missing), for
      episode-level evaluation and splits by hospital.

    Fit the processors on the training patients only, with
    ``set_task(task, split=...)``.

    Requires the ``lab``, ``vitalperiodic``, ``vitalaperiodic``,
    ``intakeoutput``, ``respiratorycharting``, ``nursecharting``,
    ``infusiondrug``, ``treatment`` and (with ``use_care_plan``)
    ``careplangeneral`` tables.

    Args:
        window_hours: Length of the observation and prediction windows (4 in
            the paper).
        min_stay_hours: Shortest ICU stay kept.
        max_stay_days: Longest ICU stay kept.
        include_massive_transfusion: Count a massive transfusion as a
            life-sustaining therapy for the stable/unstable state.
        discharge_home_only: Label the last interval ``discharge`` only when
            the patient went home from the ICU, as in the authors' code. By
            default any alive ICU discharge counts, as the paper's text
            describes.
        use_care_plan: Read ventilation from the care plan too. Without it,
            the ``careplangeneral`` table is not needed, but nothing charts
            ventilation off: a stay is ventilated from its first to its last
            ventilator setting.

    Examples:
        >>> from pyhealth.datasets import eICUDataset
        >>> from pyhealth.tasks import ICUAcuityEICU
        >>> dataset = eICUDataset(
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=["lab", "vitalperiodic", "vitalaperiodic",
        ...             "intakeoutput", "respiratorycharting",
        ...             "nursecharting", "infusiondrug", "treatment",
        ...             "careplangeneral"],
        ... )  # doctest: +SKIP
        >>> samples = dataset.set_task(ICUAcuityEICU())  # doctest: +SKIP
        >>> ICUAcuityEICU.LABELS[:4]
        ['discharge', 'stable', 'unstable', 'deceased']
    """

    task_name: str = "ICUAcuityEICU"
    input_schema: ClassVar[dict[str, Any]] = ICUAcuityMIMIC4.input_schema
    output_schema: ClassVar[dict[str, Any]] = ICUAcuityMIMIC4.output_schema
    LABELS: ClassVar[list[str]] = ICUAcuityMIMIC4.LABELS

    # The interval and label rules do not depend on the database.
    _interval_flags = ICUAcuityMIMIC4._interval_flags
    _labels_for = staticmethod(ICUAcuityMIMIC4._labels_for)

    def __init__(
        self,
        window_hours: float = 4.0,
        min_stay_hours: float = 8.0,
        max_stay_days: float = 30.0,
        include_massive_transfusion: bool = True,
        discharge_home_only: bool = False,
        use_care_plan: bool = True,
    ) -> None:
        super().__init__()
        if window_hours <= 0:
            raise ValueError("window_hours must be positive")
        if min_stay_hours < 2 * window_hours:
            raise ValueError(
                "min_stay_hours must cover one observation and one prediction "
                "window (2 * window_hours)"
            )
        self.window_hours = float(window_hours)
        self.min_stay_hours = float(min_stay_hours)
        self.max_stay_days = float(max_stay_days)
        self.include_massive_transfusion = include_massive_transfusion
        self.discharge_home_only = discharge_home_only
        self.use_care_plan = use_care_plan
        self._EXTRA_TABLES = ("infusiondrug", "treatment") + (
            ("careplangeneral",) if use_care_plan else ()
        )

    # ------------------------------------------------------------ therapies
    def _extra_rows(self) -> dict[str, pl.Expr]:
        rows = {
            "respiratorycharting": _ventilator_setting(),
            "infusiondrug": _vasopressor().is_not_null(),
            "treatment": pl.col("treatment/treatmentstring").is_in(
                list(CRRT_TREATMENTS)
            ),
        }
        if self.include_massive_transfusion:
            rows["intakeoutput"] = _blood_product()
        if self.use_care_plan:
            rows["careplangeneral"] = pl.col("careplangeneral/cplgroup").is_in(
                ["Airway", "Ventilation"]
            )
        return rows

    def _ventilation(self, patient: Any) -> dict[int, list[tuple[float, float]]]:
        """Per stay: periods of invasive mechanical ventilation."""
        # Per stay and time, the entry that outranks the others.
        charted: dict[int, dict[float, tuple[int, bool]]] = {}

        def chart(stay_id: int, offset: float, rank: int, on: bool) -> None:
            states = charted.setdefault(stay_id, {})
            states[offset] = max(states.get(offset, (0, False)), (rank, on))

        settings = _rows(
            patient, "respiratorycharting", "respchartoffset", _ventilator_setting()
        )
        for stay_id, offset in settings:
            chart(stay_id, offset, 3, True)
        if self.use_care_plan:
            entries = _rows(
                patient,
                "careplangeneral",
                "cplitemoffset",
                pl.col("careplangeneral/cplgroup").is_in(["Airway", "Ventilation"]),
                pl.col("careplangeneral/cplgroup"),
                pl.col("careplangeneral/cplitemvalue"),
            )
            for stay_id, offset, group, value in entries:
                on = _care_plan_ventilated(value)
                if on is not None:
                    chart(stay_id, offset, 2 if group == "Ventilation" else 1, on)
        return {
            stay_id: therapy_periods((t, on) for t, (_, on) in states.items())
            for stay_id, states in charted.items()
        }

    def _vasopressors(self, patient: Any) -> dict[int, list[tuple[float, float]]]:
        """Per stay: vasopressor infusion periods, those of each drug apart."""
        records: dict[tuple[int, str], list[tuple[float, bool]]] = {}
        for stay_id, offset, drug, rate in _rows(
            patient,
            "infusiondrug",
            "infusionoffset",
            _vasopressor().is_not_null(),
            _vasopressor(),
            pl.col("infusiondrug/drugrate").cast(pl.Float64, strict=False),
        ):
            # A missing or non-numeric rate still records an infusion.
            records.setdefault((stay_id, drug), []).append((offset, rate != 0))
        periods: dict[int, list[tuple[float, float]]] = {}
        for (stay_id, _), observations in records.items():
            periods.setdefault(stay_id, []).extend(
                therapy_periods(observations, VASOPRESSOR_GAP_MINUTES)
            )
        return periods

    def _crrt(
        self, patient: Any, ends: dict[int, float]
    ) -> dict[int, list[tuple[float, float]]]:
        """Per stay: the CRRT period. ``ends`` holds the unit discharge times."""
        entries: dict[int, list[tuple[float, bool]]] = {}
        for stay_id, offset, active in _rows(
            patient,
            "treatment",
            "treatmentoffset",
            pl.col("treatment/treatmentstring").is_in(list(CRRT_TREATMENTS)),
            pl.col("treatment/activeupondischarge").str.to_lowercase() == "true",
        ):
            entries.setdefault(stay_id, []).append((offset, bool(active)))
        periods = {}
        for stay_id, rows in entries.items():
            offsets = [offset for offset, _ in rows]
            end = max(offsets)
            if any(active for _, active in rows):
                end = max(end, ends.get(stay_id, end))
            periods[stay_id] = [(min(offsets), end)]
        return periods

    def _massive_transfusions(
        self, patient: Any
    ) -> dict[int, list[tuple[float, float]]]:
        """Per stay: periods with at least 10 units in the past 24 hours."""
        volumes: dict[int, list[tuple[float, float]]] = {}
        for stay_id, offset, volume in _rows(
            patient,
            "intakeoutput",
            "intakeoutputoffset",
            _blood_product(),
            pl.col("intakeoutput/cellvaluenumeric").cast(pl.Float64, strict=False),
        ):
            if volume is not None and volume > 0:
                volumes.setdefault(stay_id, []).append((offset, volume))
        needed = MASSIVE_TRANSFUSION_UNITS * TRANSFUSION_UNIT_ML
        day = 24 * 60
        periods: dict[int, list[tuple[float, float]]] = {}
        for stay_id, rows in volumes.items():
            for now in sorted({offset for offset, _ in rows}):
                past = sorted((t, v) for t, v in rows if now - day <= t <= now)
                if sum(v for _, v in past) < needed:
                    continue
                # Lasts until enough of these volumes are a day old. A later
                # record that keeps the total up has a period of its own.
                end = next(
                    t + day
                    for t, _ in past
                    if sum(v for s, v in past if s > t) < needed
                )
                periods.setdefault(stay_id, []).append((now, end))
        return periods

    def _therapies(
        self, patient: Any, ends: dict[int, float]
    ) -> dict[int, list[tuple[str, float, float]]]:
        """Per stay: (therapy, start hour, end hour) since ICU admission."""
        kinds = {
            "mv": self._ventilation(patient),
            "vp": self._vasopressors(patient),
            "crrt": self._crrt(patient, ends),
        }
        if self.include_massive_transfusion:
            kinds["bt"] = self._massive_transfusions(patient)
        therapies: dict[int, list[tuple[str, float, float]]] = {}
        for kind, by_stay in kinds.items():
            for stay_id, periods in by_stay.items():
                therapies.setdefault(stay_id, []).extend(
                    (kind, start / 60, end / 60) for start, end in periods
                )
        return therapies

    # ------------------------------------------------------------ inputs
    def _measurements(
        self, patient: Any, stays: pl.DataFrame, features: dict[str, Any]
    ) -> pl.DataFrame:
        """The parent's measurements plus ``hours``, the fractional hours.

        The parent only returns the whole hour, ``floor(offset / 60)``. eICU
        offsets are whole minutes, so with offsets 60 times larger that
        column holds the exact minute.
        """
        minute = pl.col("hour")
        return (
            super()
            ._measurements(_MinutesAsHours(patient), stays, features)
            .with_columns((minute / 60).alias("hours"), minute // 60)
        )

    # ------------------------------------------------------------ outcomes
    def _final_states(self, patient: Any) -> dict[int, str | None]:
        """Per stay with a known outcome: the last interval's state.

        None keeps the therapy state of the interval.
        """
        events = patient.get_events(event_type="patient", return_df=True)
        states: dict[int, str | None] = {}
        for stay_id, status, location in events.select(
            pl.col("patient/patientunitstayid").cast(pl.Int64),
            pl.col("patient/unitdischargestatus").str.strip_chars(),
            pl.col("patient/unitdischargelocation").str.strip_chars(),
        ).iter_rows():
            if status == "Expired" or location == "Death":
                states[stay_id] = "deceased"
            elif status == "Alive":
                home = location == "Home"
                states[stay_id] = (
                    "discharge" if home or not self.discharge_home_only else None
                )
        return states

    # ------------------------------------------------------------ samples
    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        stays = self._stays(patient)
        if stays.height == 0:
            return []
        static = self._static(patient, stays)
        events = self._measurements(patient, stays, _DYNAMIC_FEATURES)
        therapies = self._therapies(
            patient, dict(stays.select("stay_id", "los_minutes").iter_rows())
        )
        finals = self._final_states(patient)
        required = {self.DYNAMIC_FEATURES.index(name) for name in _REQUIRED_VITALS}
        w = self.window_hours

        samples = []
        for stay_id, hospital_id, los in stays.select(
            "stay_id", "hospital_id", "los_hours"
        ).iter_rows():
            if not self.min_stay_hours <= los <= self.max_stay_days * 24:
                continue
            if not static[stay_id][0] >= 18:  # also drops a missing (NaN) age
                continue
            stay_events = events.filter(
                (pl.col("stay_id") == stay_id)
                & (pl.col("hours") >= 0)
                & (pl.col("hours") < los)
            ).sort("hours", "feature", "value")
            if not required <= set(stay_events["feature"].to_list()):
                continue

            n_intervals = math.ceil(los / w)
            flags = self._interval_flags(therapies.get(stay_id, []), n_intervals)
            states = ["unstable" if f else "stable" for f in flags]
            if stay_id in finals:
                states[-1] = finals[stay_id] or states[-1]
            else:  # unknown outcome: no sample predicts the last interval
                n_intervals -= 1

            hours = stay_events["hours"].to_numpy()
            tokens = [self.DYNAMIC_FEATURES[f] for f in stay_events["feature"]]
            values = stay_events["value"].to_list()
            bounds = np.searchsorted(hours, np.arange(n_intervals) * w)
            for j in range(1, n_intervals):
                start, stop = bounds[j - 1], bounds[j]
                if start == stop:
                    continue
                samples.append(
                    {
                        "patient_id": patient.patient_id,
                        "stay_id": stay_id,
                        "hospital_id": -1 if hospital_id is None else hospital_id,
                        "window": j,
                        "events": {
                            "time": hours[start:stop].tolist(),
                            "tokens": tokens[start:stop],
                            "values": [[v] for v in values[start:stop]],
                        },
                        "static": static[stay_id],
                        "acuity": self._labels_for(flags, states, j),
                    }
                )
        return samples


def _rows(
    patient: Any, table: str, offset: str, selected: pl.Expr, *columns: pl.Expr
) -> list[tuple]:
    """(stay ID, offset in minutes, *columns) of a table's selected rows."""
    events = patient.get_events(event_type=table, return_df=True)
    if events.height == 0:
        return []
    return (
        events.filter(selected)
        .select(
            pl.col(f"{table}/patientunitstayid").cast(pl.Int64).alias("stay_id"),
            pl.col(f"{table}/{offset}").cast(pl.Float64, strict=False).alias("offset"),
            *(column.alias(f"column_{i}") for i, column in enumerate(columns)),
        )
        .drop_nulls(["stay_id", "offset"])
        .rows()
    )


def _ventilator_setting() -> pl.Expr:
    return pl.col("respiratorycharting/respchartvaluelabel").is_in(
        list(VENTILATOR_LABELS)
    )


def _vasopressor() -> pl.Expr:
    """The vasopressor an infusion holds, or null."""
    return (
        pl.col("infusiondrug/drugname")
        .str.to_lowercase()
        .str.extract(VASOPRESSOR_REGEX)
        .str.replace_all("[- ]", "")
        .replace(_VASOPRESSOR_BRANDS)
    )


def _blood_product() -> pl.Expr:
    label = pl.col("intakeoutput/celllabel")
    return label.str.contains(BLOOD_PRODUCT_REGEX) & ~label.str.contains(
        _NOT_TRANSFUSED_REGEX
    )


def _care_plan_ventilated(value: str | None) -> bool | None:
    """Whether a care plan entry means invasive ventilation (None: unclear)."""
    value = (value or "").strip().lower()
    if value.startswith(("intubated", "ventilated")):
        return True
    if value.startswith(("not intubated", "spontaneous", "non-invasive")):
        return False
    return None
