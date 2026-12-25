"""Time-to-event tasks for four public survival cohorts: Rotterdam, PBC, serum free light chain (FLCHAIN) and Wilms tumour (NWTCO).

Each task emits one sample per patient with complete covariates (a complete-case analysis, as the SUPPORT2 task does): ``features``
(numeric covariates as they are, categorical covariates one-hot coded with the first level dropped), ``duration`` in years (a
follow-up of zero or less is set to one day, in every task here) and ``event``
(1 for the event of interest, 0 for right censoring). Missing covariates drop the patient. Covariates are not standardised here; the survival
models standardise their input with training-batch statistics.

The Rotterdam and TCGA tasks read the same tables as :class:`~pyhealth.tasks.MultiEventSurvivalRotterdam` and
:class:`~pyhealth.tasks.TCGASurvivalPrediction` but emit a different contract. The survival models and calibration methods for a single
event read ``features``, ``duration`` in years and ``event``; ``MultiEventSurvivalRotterdam`` emits a pair of times and indicators, and
``TCGASurvivalPrediction`` emits ``embedding`` with ``duration`` in days. They are separate tasks rather than options of those two,
so that code using the existing names, units and schemas keeps working.

Sources (all open): the ``survival`` R package data through the Rdatasets mirror, https://vincentarelbundock.github.io/Rdatasets/.

* ``SurvivalTimeToEventRotterdamOS`` and ``SurvivalTimeToEventRotterdamRFS``: 2,982 primary breast cancers of the Rotterdam tumour
  bank (Foekens et al. 2000); overall survival (``dtime``, ``death``) and recurrence-free survival (``rtime`` for a recurrence,
  otherwise ``dtime``, an event if either ``recur`` or ``death``: the standard definition in the R help page of ``rotterdam``, which counts a
  death after the last recurrence follow-up at the time of death). Use with :class:`~pyhealth.datasets.RotterdamDataset`.
* ``SurvivalTimeToEventPBCR``: the Mayo Clinic primary biliary cirrhosis trial and registry (Therneau and Grambsch 2000), death as the
  event with liver transplantation as censoring; the 276 patients with complete covariates. Use with
  :class:`~pyhealth.datasets.PBCRDataset`.
* ``SurvivalTimeToEventFLChain``: the Rochester Epidemiology Project serum free light chain study (Dispenzieri et al. 2012), death
  of any cause. Use with :class:`~pyhealth.datasets.FLChainDataset`.
* ``SurvivalTimeToEventNWTCO``: the National Wilms Tumor Study (D'Angio et al. 1989; Breslow and Chatterjee 1999), relapse as the event,
  a case-cohort sample (see the limitation in :class:`SurvivalTimeToEventNWTCO`). Use with :class:`~pyhealth.datasets.NWTCODataset`.
"""

from __future__ import annotations

import math
from typing import Any, ClassVar

from pyhealth.data import Patient

from .base_task import BaseTask

__all__ = [
    "CompetingRisksMGUS2",
    "CompetingRisksPBCR",
    "CompetingRisksRotterdam",
    "SurvivalTimeToEventFLChain",
    "SurvivalTimeToEventNWTCO",
    "SurvivalTimeToEventPBCR",
    "SurvivalTimeToEventRotterdamOS",
    "SurvivalTimeToEventRotterdamRFS",
    "SurvivalTimeToEventTCGA",
]

DAYS_PER_YEAR = 365.25
_MISSING = {"", "na", "nan", "none", "null"}


def _number(value: Any) -> float | None:
    """A float from a table value, or None when it is missing or not a number."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    text = str(value).strip()
    if text.lower() in _MISSING:
        return None
    if text.upper() in ("TRUE", "FALSE"):
        return 1.0 if text.upper() == "TRUE" else 0.0
    try:
        number = float(text)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def _level(value: Any) -> str | None:
    """A categorical value as a normalised string ("2.0" and 2 both give "2"), None when missing."""
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in _MISSING:
        return None
    number = _number(text)
    if number is not None and float(number).is_integer():
        return str(int(number))
    return text


class _TabularSurvival(BaseTask):
    """Shared parsing: numeric columns, one-hot categorical columns, a duration and an event."""

    input_schema: ClassVar[dict[str, str]] = {"features": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"duration": "tensor", "event": "tensor"}

    table: ClassVar[str]
    numeric: ClassVar[tuple[str, ...]] = ()
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {}

    @classmethod
    def feature_names(cls) -> list[str]:
        names = list(cls.numeric)
        for column, levels in cls.categorical.items():
            names += [f"{column}={level}" for level in levels[1:]]
        return names

    @staticmethod
    def outcome(row: dict) -> tuple[float, float] | None:
        """(time in days, event) of one record, or None when either is missing."""
        raise NotImplementedError

    def __call__(self, patient: Patient) -> list[dict]:
        events = patient.get_events(self.table)
        if len(events) != 1:
            raise ValueError(f"{self.table} record {patient.patient_id}: expected exactly one event, got {len(events)}")
        row = events[0].attr_dict
        features = []
        for column in self.numeric:
            value = _number(row.get(column))
            if value is None:
                return []
            features.append(value)
        for column, levels in self.categorical.items():
            level = _level(row.get(column))
            if level is None or level not in levels:
                return []
            features += [1.0 if level == other else 0.0 for other in levels[1:]]
        parsed = self.outcome(row)
        if parsed is None:
            return []
        days, event = parsed
        if not days > 0:
            days = 1.0                                   # a record observed for no time still needs a positive duration
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "duration": [days / DAYS_PER_YEAR],
                "event": [float(event)],
            }
        ]


class _RotterdamBase(_TabularSurvival):
    table = "rotterdam"
    numeric = ("year", "age", "meno", "grade", "nodes", "pgr", "er", "hormon", "chemo")
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {"size": ("<=20", "20-50", ">50")}

class SurvivalTimeToEventRotterdamOS(_RotterdamBase):
    """Overall survival of the Rotterdam breast cancer cohort (event: death).

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventRotterdamOS
        >>> task = SurvivalTimeToEventRotterdamOS()
        >>> task.task_name
        'SurvivalTimeToEventRotterdamOS'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventRotterdamOS"

    @staticmethod
    def outcome(row: dict):
        time, event = _number(row.get("dtime")), _number(row.get("death"))
        return None if time is None or event is None else (time, event)


class SurvivalTimeToEventRotterdamRFS(_RotterdamBase):
    """Recurrence-free survival of the Rotterdam cohort (event: recurrence or death, whichever is first).

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventRotterdamRFS
        >>> task = SurvivalTimeToEventRotterdamRFS()
        >>> task.task_name
        'SurvivalTimeToEventRotterdamRFS'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventRotterdamRFS"

    @staticmethod
    def outcome(row: dict):
        recurrence_time, dtime = _number(row.get("rtime")), _number(row.get("dtime"))
        recur, death = _number(row.get("recur")), _number(row.get("death"))
        if None in (recurrence_time, dtime, recur, death):
            return None
        if recur > 0.5:
            return recurrence_time, 1.0
        return dtime, 1.0 if death > 0.5 else 0.0


class SurvivalTimeToEventPBCR(_TabularSurvival):
    """Survival of primary biliary cirrhosis patients (event: death; transplantation and the end of follow-up censor).

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventPBCR
        >>> task = SurvivalTimeToEventPBCR()
        >>> task.task_name
        'SurvivalTimeToEventPBCR'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventPBCR"
    table = "pbc_r"
    numeric = ("age", "bili", "chol", "albumin", "copper", "alk.phos", "ast", "trig", "platelet", "protime", "ascites", "hepato", "spiders", "edema")
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {"sex": ("f", "m"), "trt": ("1", "2"), "stage": ("1", "2", "3", "4")}

    @staticmethod
    def outcome(row: dict):
        time, status = _number(row.get("time")), _number(row.get("status"))
        return None if time is None or status is None else (time, 1.0 if status == 2 else 0.0)


class SurvivalTimeToEventFLChain(_TabularSurvival):
    """Survival after the serum free light chain measurement (event: death of any cause).

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventFLChain
        >>> task = SurvivalTimeToEventFLChain()
        >>> task.task_name
        'SurvivalTimeToEventFLChain'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventFLChain"
    table = "flchain"
    numeric = ("age", "sample.yr", "kappa", "lambda", "flc.grp", "creatinine", "mgus")
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {"sex": ("F", "M")}

    @staticmethod
    def outcome(row: dict):
        time, event = _number(row.get("futime")), _number(row.get("death"))
        return None if time is None or event is None else (time, event)


class SurvivalTimeToEventNWTCO(_TabularSurvival):
    """Time to relapse in the National Wilms Tumor Study (a case-cohort sample); age is in months.

    Limitation: the table is not a random sample of the cohort. It holds every relapse plus a random subcohort (flagged in
    ``in.subcohort``), and the task returns all rows without weights. Event rates, survival estimates and calibration
    therefore describe this sample, in which relapses are over-represented, not the study population; a population
    estimate needs case-cohort weights (for example R's ``survival::cch``).

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventNWTCO
        >>> task = SurvivalTimeToEventNWTCO()
        >>> task.task_name
        'SurvivalTimeToEventNWTCO'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventNWTCO"
    table = "nwtco"
    numeric = ("age",)
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {"instit": ("1", "2"), "histol": ("1", "2"), "stage": ("1", "2", "3", "4"), "study": ("3", "4")}

    @staticmethod
    def outcome(row: dict):
        time, event = _number(row.get("edrel")), _number(row.get("rel"))
        return None if time is None or event is None else (time, event)


class SurvivalTimeToEventTCGA(_TabularSurvival):
    """Overall survival of 10,400 TCGA patients from a 256-dimensional bulk RNA-seq embedding (event: death).
    
    Use with :class:`~pyhealth.datasets.TCGARNASeqDataset`. The embedding is the frozen BulkRNABert vector of the tumour's expression (Gelard et al. 2025);
    ``duration`` is in years like the other survival tasks. Unlike :class:`~pyhealth.tasks.TCGASurvivalPrediction`, which raises on a
    malformed row, this task leaves out patients without a readable embedding or follow-up time or with an event other than 0 or 1, as the other
    tasks here leave out incomplete records. A follow-up of zero or less is set to one day. The 33 cohorts
    are pooled; the cohort is kept in ``cohort`` for subgroup analyses.

    Examples:
        >>> from pyhealth.tasks import SurvivalTimeToEventTCGA
        >>> task = SurvivalTimeToEventTCGA()
        >>> task.task_name
        'SurvivalTimeToEventTCGA'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "SurvivalTimeToEventTCGA"
    table = "tcga_rna_seq"

    def __call__(self, patient: Patient) -> list[dict]:
        import json

        events = patient.get_events(self.table)
        if len(events) != 1:
            raise ValueError(f"{self.table} record {patient.patient_id}: expected exactly one event, got {len(events)}")
        row = events[0].attr_dict
        try:
            features = [float(v) for v in json.loads(row["embedding"])]
        except (KeyError, TypeError, ValueError):
            return []
        days, event = _number(row.get("duration")), _number(row.get("event"))
        if not features or days is None or event not in (0.0, 1.0) or not all(math.isfinite(v) for v in features):
            return []
        if not days > 0:
            days = 1.0
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "duration": [days / DAYS_PER_YEAR],
                "event": [float(event)],
                "cohort": str(row.get("cohort", "")),
            }
        ]


class CompetingRisksRotterdam(_RotterdamBase):
    """First event of the Rotterdam cohort as a competing-risks outcome: 1 recurrence, 2 death without a recurrence, 0 censored.

    Examples:
        >>> from pyhealth.tasks import CompetingRisksRotterdam
        >>> task = CompetingRisksRotterdam()
        >>> task.task_name
        'CompetingRisksRotterdam'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "CompetingRisksRotterdam"

    @staticmethod
    def outcome(row: dict):
        recurrence_time, dtime = _number(row.get("rtime")), _number(row.get("dtime"))
        recur, death = _number(row.get("recur")), _number(row.get("death"))
        if None in (recurrence_time, dtime, recur, death):
            return None
        if recur > 0.5:
            return recurrence_time, 1.0
        return dtime, 2.0 if death > 0.5 else 0.0


class CompetingRisksPBCR(SurvivalTimeToEventPBCR):
    """Primary biliary cirrhosis with transplantation and death competing: 1 transplantation, 2 death, 0 censored at the end of follow-up.

    Examples:
        >>> from pyhealth.tasks import CompetingRisksPBCR
        >>> task = CompetingRisksPBCR()
        >>> task.task_name
        'CompetingRisksPBCR'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "CompetingRisksPBCR"

    @staticmethod
    def outcome(row: dict):
        time, status = _number(row.get("time")), _number(row.get("status"))
        if time is None or status is None or status not in (0.0, 1.0, 2.0):
            return None
        return time, float(status)


class CompetingRisksMGUS2(_TabularSurvival):
    """MGUS with progression and death competing: 1 progression to a plasma cell malignancy, 2 death without progression, 0 censored at the last follow-up.

    Examples:
        >>> from pyhealth.tasks import CompetingRisksMGUS2
        >>> task = CompetingRisksMGUS2()
        >>> task.task_name
        'CompetingRisksMGUS2'
        >>> sorted(task.output_schema)
        ['duration', 'event']
    """

    task_name = "CompetingRisksMGUS2"
    table = "mgus2"
    numeric = ("age", "dxyr", "hgb", "creat", "mspike")
    categorical: ClassVar[dict[str, tuple[str, ...]]] = {"sex": ("F", "M")}

    @staticmethod
    def outcome(row: dict):
        ptime, pstat = _number(row.get("ptime")), _number(row.get("pstat"))
        futime, death = _number(row.get("futime")), _number(row.get("death"))
        if None in (ptime, pstat, futime, death):
            return None
        to_days = DAYS_PER_YEAR / 12.0                                   # the table is in months
        if pstat > 0.5:
            return ptime * to_days, 1.0
        return futime * to_days, 2.0 if death > 0.5 else 0.0
