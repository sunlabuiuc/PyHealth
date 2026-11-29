"""Baseline cardiovascular disease vs. death competing-risk task for Framingham.

Contributor: Yang Chen (yangc9).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
Jeanselme, Yoon, Tom and Barrett, CHIL 2023.
https://proceedings.mlr.press/v209/jeanselme23a.html

The paper models the time to cardiovascular disease (CVD) from the first
Framingham examination, with death from other causes as a competing risk, on
the 4,434-participant Framingham Heart Study teaching dataset distributed with
the authors' DeepSurvivalMachines fork. This task reproduces that cohort and
adds two switches used by the example ablations: the covariate set (all 18
baseline covariates or the 7 Framingham risk-score covariates) and whether
death is a competing risk or ordinary censoring.
"""

from typing import Any, Literal

import numpy as np

from pyhealth.data import Event, Patient

from .base_task import BaseTask

DAYS_PER_YEAR = 365.25

FRAMINGHAM_CATEGORICAL: dict[str, tuple[int, ...]] = {
    "SEX": (1, 2),
    "CURSMOKE": (0, 1),
    "DIABETES": (0, 1),
    "BPMEDS": (0, 1),
    "educ": (1, 2, 3, 4),
    "PREVCHD": (0, 1),
    "PREVAP": (0, 1),
    "PREVMI": (0, 1),
    "PREVSTRK": (0, 1),
    "PREVHYP": (0, 1),
}
"""Coded baseline covariates and their admissible codes in the source CSV."""

FRAMINGHAM_NUMERIC: tuple[str, ...] = (
    "TOTCHOL",
    "AGE",
    "SYSBP",
    "DIABP",
    "CIGPDAY",
    "BMI",
    "HEARTRTE",
    "GLUCOSE",
)
"""Continuous baseline covariates, in the order used by the reference loader."""

FRAMINGHAM_FEATURES: tuple[str, ...] = (*FRAMINGHAM_CATEGORICAL, *FRAMINGHAM_NUMERIC)
"""The 18 covariates of the paper's Framingham analysis, in feature order."""

FRAMINGHAM_RISK_SCORE_FEATURES: tuple[str, ...] = (
    "SEX",
    "CURSMOKE",
    "DIABETES",
    "BPMEDS",
    "TOTCHOL",
    "AGE",
    "SYSBP",
)
"""The Framingham general CVD risk score covariates available at the first exam.

HDL cholesterol, also used by the published score, was only measured at the
third examination of the teaching dataset and is therefore left out.
"""

FRAMINGHAM_OUTCOME_COLUMNS: tuple[str, ...] = (
    "TIME",
    "PERIOD",
    "CVD",
    "DEATH",
    "TIMECVD",
    "TIMEDTH",
)
"""Exam timing and first-event columns the task reads besides the covariates."""

CovariateSet = Literal["all", "risk_score"]
TimeUnit = Literal["days", "years"]


def _missing(value: Any) -> bool:
    """Recognize empty source fields before encoding baseline features.

    Args:
        value: A scalar read from a Framingham event, including CSV missing
            markers such as ``""`` or ``"NA"``.

    Returns:
        Whether the field is missing and should stay NaN until imputation.

    Examples:
        >>> _missing(""), _missing("NA"), _missing(3.0)
        (True, True, False)
    """
    if value is None:
        return True
    if isinstance(value, float) and np.isnan(value):
        return True
    return str(value).strip().lower() in {"", "na", "nan", "none", "<na>", "null"}


def _number(row: Event, name: str) -> float:
    """Read one numeric attribute of a baseline exam, NaN when missing.

    Args:
        row: Baseline Framingham event.
        name: Attribute name in the source CSV.

    Returns:
        The value as a float, or NaN when the field is missing.

    Raises:
        ValueError: The field is present but not a finite number.
    """
    value = row[name]
    if _missing(value):
        return float("nan")
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Framingham {name} is not numeric: {value!r}") from error
    if not np.isfinite(number):
        raise ValueError(f"Framingham {name} must be finite: {value!r}")
    return number


def framingham_features(row: Event, names: tuple[str, ...]) -> list[float]:
    """Encode one baseline exam with the task's fixed covariate vocabulary.

    Coded covariates keep their source codes (for example ``SEX`` 1/2 and
    ``educ`` 1 to 4) so that the features match the reference loader; they are
    standardized later, after patient-level splitting, by
    :class:`~pyhealth.tasks.CompetingRisksPreprocessor`. Missing values stay
    NaN; nothing is backfilled from later examinations.

    Args:
        row: Baseline Framingham event with the requested attributes.
        names: Covariate names, a subset of :data:`FRAMINGHAM_FEATURES`.

    Returns:
        One float per requested covariate, NaN where the source is missing.

    Raises:
        ValueError: A coded covariate holds an unknown code, or a value is not
            a finite number.

    Examples:
        >>> from pyhealth.data import Event
        >>> row = Event("framingham", SEX=2, AGE=52.0)
        >>> framingham_features(row, ("SEX", "AGE"))
        [2.0, 52.0]
    """
    values: list[float] = []
    for name in names:
        number = _number(row, name)
        codes = FRAMINGHAM_CATEGORICAL.get(name)
        if codes is not None and not np.isnan(number) and number not in codes:
            raise ValueError(f"Unknown Framingham code for {name}: {number}")
        values.append(number)
    return values


class CompetingRisksFramingham(BaseTask):
    """First-exam CVD vs. death competing-risk samples from Framingham.

    Works with :class:`~pyhealth.datasets.FraminghamDataset`. Each patient's
    earliest examination (period 1, exam time 0 in the teaching dataset)
    provides the covariates. Follow-up runs from that exam to the first of
    cardiovascular disease (``CVD`` at ``TIMECVD``) and death (``DEATH`` at
    ``TIMEDTH``), or to the end of follow-up (``TIMEDTH``) for censored
    participants. Labels are 0 = censored, 1 = CVD (the paper's primary
    outcome), 2 = death without prior CVD (the competing risk). The reference
    loader numbers the two events the other way round; the counts are the same
    (1,157 CVD, 787 deaths, 2,490 censored).

    Differences from the reference loader are deliberate: missing baseline
    values stay NaN (the reference ``groupby().first()`` backfills them from
    later exams and then mean-imputes on the full cohort), and imputation and
    scaling are left to :class:`~pyhealth.tasks.CompetingRisksPreprocessor`
    fitted on training patients only.

    Args:
        covariates: ``"all"`` for the paper's 18 covariates
            (:data:`FRAMINGHAM_FEATURES`) or ``"risk_score"`` for the 7
            Framingham risk-score covariates
            (:data:`FRAMINGHAM_RISK_SCORE_FEATURES`).
        competing: Keep death as competing event 2 (default). With ``False``
            death is treated as censoring (label 0 at the death time), which is
            how a single-risk CVD model sees the cohort.
        time_unit: ``"days"`` (source unit, default) or ``"years"``
            (days / 365.25).
        time_shift_days: Days added to every follow-up time before unit
            conversion. The reference loader adds one day so that participants
            with an event recorded at the baseline exam get a positive time.
            Use 0 to keep the source times.

    Examples:
        >>> task = CompetingRisksFramingham(covariates="risk_score")
        >>> task.feature_names
        ('SEX', 'CURSMOKE', 'DIABETES', 'BPMEDS', 'TOTCHOL', 'AGE', 'SYSBP')
        >>> task.output_schema
        {'time': 'raw', 'event': 'raw'}
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name = "CompetingRisksFramingham"

    def __init__(
        self,
        covariates: CovariateSet = "all",
        competing: bool = True,
        time_unit: TimeUnit = "days",
        time_shift_days: float = 1.0,
    ) -> None:
        """Declare raw clinical/mask inputs and first-event time/cause labels."""
        if covariates == "all":
            self.feature_names = FRAMINGHAM_FEATURES
        elif covariates == "risk_score":
            self.feature_names = FRAMINGHAM_RISK_SCORE_FEATURES
        else:
            raise ValueError("covariates must be 'all' or 'risk_score'")
        if time_unit not in ("days", "years"):
            raise ValueError("time_unit must be 'days' or 'years'")
        if not np.isfinite(time_shift_days) or time_shift_days < 0:
            raise ValueError("time_shift_days must be finite and nonnegative")
        self.covariates = covariates
        self.competing = bool(competing)
        self.time_unit = time_unit
        self.time_shift_days = float(time_shift_days)
        self.input_schema = {"features": "raw", "missing_mask": "raw"}
        self.output_schema = {"time": "raw", "event": "raw"}
        super().__init__()

    @property
    def num_risks(self) -> int:
        """Number of event types the task labels: 2 competing, else 1."""
        return 2 if self.competing else 1

    def _time(self, days: float) -> float:
        """Shift and convert a follow-up duration from source days."""
        days += self.time_shift_days
        return days / DAYS_PER_YEAR if self.time_unit == "years" else days

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Build one sample from the patient's earliest Framingham examination.

        Args:
            patient: Patient with events loaded by FraminghamDataset.

        Returns:
            Zero samples for a patient without Framingham rows, otherwise one
            sample with patient_id, features, a binary missing_mask, time and
            event.

        Raises:
            ValueError: Exam times, outcome indicators, event times or
                covariate codes violate the source contract.
        """
        rows = patient.get_events("framingham")
        if not rows:
            return []
        exam_times = [_number(row, "TIME") for row in rows]
        if any(np.isnan(exam_times)) or min(exam_times) < 0:
            raise ValueError("Framingham exam TIME must be a nonnegative number")
        baseline = rows[int(np.argmin(exam_times))]
        start = min(exam_times)
        indicators = {}
        for name in ("CVD", "DEATH"):
            value = _number(baseline, name)
            if value not in (0.0, 1.0):
                raise ValueError(f"Framingham {name} must be 0 or 1, got {value}")
            indicators[name] = value == 1.0
        time_cvd, time_death = (_number(baseline, n) for n in ("TIMECVD", "TIMEDTH"))
        if np.isnan(time_death) or time_death < start:
            raise ValueError("Framingham TIMEDTH must be at or after the exam")
        if indicators["CVD"]:
            if np.isnan(time_cvd) or time_cvd < start or time_cvd > time_death:
                raise ValueError("Framingham TIMECVD must lie within follow-up")
            event, end = 1, time_cvd
        elif indicators["DEATH"]:
            event, end = (2 if self.competing else 0), time_death
        else:
            event, end = 0, time_death
        features = framingham_features(baseline, self.feature_names)
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "missing_mask": np.isnan(features).astype(float).tolist(),
                "time": self._time(end - start),
                "event": event,
            }
        ]
