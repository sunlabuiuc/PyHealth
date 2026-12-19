"""Framingham competing risks task: cardiovascular disease or death.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import math
from typing import Any

from pyhealth.data import Event, Patient

from .base_task import BaseTask

FRAMINGHAM_FEATURES = (
    "sex",
    "cursmoke",
    "diabetes",
    "bpmeds",
    "educ",
    "prevchd",
    "prevap",
    "prevmi",
    "prevstrk",
    "prevhyp",
    "totchol",
    "age",
    "sysbp",
    "diabp",
    "cigpday",
    "bmi",
    "heartrte",
    "glucose",
)

_MISSING_TOKENS = frozenset({"", "na", "nan"})
_CENSORED, _CVD, _DEATH = 0, 1, 2
_OFFSET_DAYS = 1.0


def _to_number(value: Any, name: str) -> float:
    """Convert a field of an exam row to a float.

    Args:
        value: Field of a Framingham event, usually a string or None.
        name: Column name, used in the error message.

    Returns:
        The numeric value. None, an empty string, NA and NaN in any letter
        case give NaN.

    Raises:
        ValueError: If the field is present and is not a number.
    """
    if value is None or str(value).strip().lower() in _MISSING_TOKENS:
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number, got {value!r}") from error


def _finite(exam: Event, name: str) -> float:
    """Read a field that every exam row must hold.

    Args:
        exam: One exam of a participant.
        name: One of time, period, timecvd and timedth.

    Returns:
        The numeric value.

    Raises:
        ValueError: If the field is missing or is not a finite number.
    """
    number = _to_number(exam[name], name)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {exam[name]!r}")
    return number


def _indicator(exam: Event, name: str) -> bool:
    """Read a 0/1 event indicator.

    Args:
        exam: One exam of a participant.
        name: Either cvd or death.

    Returns:
        True when the event occurred.

    Raises:
        ValueError: If the field is not 0 or 1.
    """
    flag = _to_number(exam[name], name)
    if flag not in (0.0, 1.0):
        raise ValueError(f"{name} must be 0 or 1, got {exam[name]!r}")
    return flag == 1.0


def _covariate(exam: Event, name: str) -> float:
    """Read one covariate of one exam.

    Args:
        exam: One exam of a participant.
        name: Covariate name from FRAMINGHAM_FEATURES.

    Returns:
        The value as recorded, or NaN when the field is missing.

    Raises:
        ValueError: If the field is present and is not a finite number.
    """
    number = _to_number(exam[name], name)
    if math.isinf(number):
        raise ValueError(f"{name} must be a finite number, got {exam[name]!r}")
    return number


def _first_recorded(exams: list[Event], name: str) -> float:
    """Find the first recorded value of a covariate in a run of exams.

    Args:
        exams: Exams of a participant in exam order.
        name: Covariate name from FRAMINGHAM_FEATURES.

    Returns:
        The first value that is not missing, or NaN when no exam has one.

    Raises:
        ValueError: If a field read on the way is not a finite number.
    """
    for exam in exams:
        value = _covariate(exam, name)
        if not math.isnan(value):
            return value
    return math.nan


def _in_exam_order(rows: list[Event]) -> list[Event]:
    """Sort the exams of a participant by day and then by period.

    Args:
        rows: Framingham events of one participant, one per exam.

    Returns:
        The exams from the earliest ``time`` on. The first one is the
        baseline exam.

    Raises:
        ValueError: If ``time`` or ``period`` is not a finite number, or two
            exams have the same period.
    """
    keyed = [(_finite(row, "time"), _finite(row, "period"), row) for row in rows]
    periods = [period for _, period, _ in keyed]
    repeated = sorted({period for period in periods if periods.count(period) > 1})
    if repeated:
        raise ValueError(f"period {repeated[0]:g} occurs in more than one exam")
    return [row for _, _, row in sorted(keyed, key=lambda exam: exam[:2])]


def _days_after_baseline(baseline: Event, name: str) -> float:
    """Count the days from the baseline exam to an event or to last contact.

    Args:
        baseline: The baseline exam of a participant.
        name: Either timecvd or timedth.

    Returns:
        The number of days, 0 when the day is the day of the exam.

    Raises:
        ValueError: If a day is not a finite number, or the day lies before
            the baseline exam.
    """
    day = _finite(baseline, name)
    exam_day = _finite(baseline, "time")
    if day < exam_day:
        raise ValueError(
            f"{name} {day:g} lies before the baseline exam on day {exam_day:g}"
        )
    return day - exam_day


class CompetingRisksFramingham(BaseTask):
    """First of cardiovascular disease or death after the baseline exam.

    Works with :class:`~pyhealth.datasets.FraminghamDataset`. A participant
    has up to three exams and gives one sample. The baseline exam is the
    exam with the smallest ``time``, and ``period`` breaks a tie. The event
    label is 1 for cardiovascular disease (CVD) at ``timecvd``, 2 for death
    without CVD at ``timedth`` and 0 for censoring at ``timedth``. Time is
    the number of days from the baseline exam plus one day, so an event on
    the day of the exam has a positive time. The loader released with the
    Neural Fine-Gray paper gives the same times and codes the events the
    other way round, 1 for death and 2 for CVD.

    Features are the 18 covariates of ``FRAMINGHAM_FEATURES`` at the baseline
    exam, as floats with the values as recorded (sex is 1 for men and 2 for
    women). A missing value stays NaN and is flagged with 1.0 in
    ``missing_mask``, so imputation can be fitted on the training split with
    :class:`~pyhealth.tasks.competing_risks.CompetingRisksPreprocessor`.

    Args:
        fill_from_later_exams: If True, a covariate missing at the baseline
            exam takes its first recorded value from the later exams, in
            exam order, as the loader of the paper does. The default keeps
            to the baseline exam, because a value measured years later is
            not known at baseline.
        death_as_censoring: If True, a death without CVD is labeled 0 at the
            same time, which leaves CVD as the only event.
        include_prevalent: If False, a participant whose CVD is recorded on
            the day of the baseline exam gives no sample.

    Attributes:
        fill_from_later_exams: Whether later exams fill missing covariates.
        death_as_censoring: Whether death is labeled as censoring.
        include_prevalent: Whether participants with CVD at baseline stay.
        feature_names: Covariate names in feature order.
        num_risks: Number of event types, 1 with ``death_as_censoring`` and
            2 otherwise.

    Raises:
        ValueError: When the task is called on a participant with an exam
            ``time`` or ``period`` that is not a finite number, two exams of
            the same period, ``cvd`` or ``death`` other than 0 or 1, an
            event time that is not a finite number or lies before the
            baseline exam, or a covariate that is not a finite number.

    Examples:
        >>> task = CompetingRisksFramingham()
        >>> task.feature_names[:4]
        ('sex', 'cursmoke', 'diabetes', 'bpmeds')
        >>> len(task.feature_names)
        18
        >>> task.output_schema
        {'time': 'raw', 'event': 'raw'}
        >>> CompetingRisksFramingham(death_as_censoring=True).num_risks
        1
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "CompetingRisksFramingham"

    def __init__(
        self,
        fill_from_later_exams: bool = False,
        death_as_censoring: bool = False,
        include_prevalent: bool = True,
    ) -> None:
        """Set the schemas and store the task options."""
        self.input_schema = {"features": "raw", "missing_mask": "raw"}
        self.output_schema = {"time": "raw", "event": "raw"}
        self.fill_from_later_exams = bool(fill_from_later_exams)
        self.death_as_censoring = bool(death_as_censoring)
        self.include_prevalent = bool(include_prevalent)
        self.feature_names = FRAMINGHAM_FEATURES
        self.num_risks = 1 if self.death_as_censoring else 2
        super().__init__()

    def _first_event(self, baseline: Event) -> tuple[float, int] | None:
        """Derive the label of a participant and apply the task options.

        Args:
            baseline: The baseline exam of a participant.

        Returns:
            The time in days and the event label, or None when the
            participant has CVD on the day of the baseline exam and
            ``include_prevalent`` is False.

        Raises:
            ValueError: If ``cvd`` or ``death`` is not 0 or 1, or an event
                time is not a finite number or lies before the baseline exam.
        """
        had_cvd = _indicator(baseline, "cvd")
        died = _indicator(baseline, "death")
        days_to_cvd = _days_after_baseline(baseline, "timecvd")
        days_to_death = _days_after_baseline(baseline, "timedth")
        if had_cvd:
            if days_to_cvd == 0 and not self.include_prevalent:
                return None
            return days_to_cvd + _OFFSET_DAYS, _CVD
        if died and not self.death_as_censoring:
            return days_to_death + _OFFSET_DAYS, _DEATH
        return days_to_death + _OFFSET_DAYS, _CENSORED

    def _covariates(self, exams: list[Event]) -> list[float]:
        """Collect the covariates of a participant.

        Args:
            exams: Exams of a participant in exam order, baseline first.

        Returns:
            The baseline values in the order of ``feature_names``. With
            ``fill_from_later_exams`` a value missing at baseline comes from
            the first later exam that has it. A value never recorded is NaN.

        Raises:
            ValueError: If a covariate is not a finite number.
        """
        values = [_covariate(exams[0], name) for name in self.feature_names]
        if not self.fill_from_later_exams:
            return values
        return [
            _first_recorded(exams[1:], name) if math.isnan(value) else value
            for name, value in zip(self.feature_names, values)
        ]

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Build the sample of one participant.

        Args:
            patient: Participant loaded by FraminghamDataset.

        Returns:
            An empty list for a participant without a framingham event, or
            for one left out by ``include_prevalent=False``. Otherwise one
            sample with ``patient_id``, ``features``, ``missing_mask``,
            ``time`` and ``event``.

        Raises:
            ValueError: If ``time`` or ``period`` of an exam is not a finite
                number, two exams have the same period, ``cvd`` or ``death``
                is not 0 or 1, an event time is not a finite number or lies
                before the baseline exam, or a covariate is not a finite
                number.
        """
        rows = patient.get_events("framingham")
        if not rows:
            return []
        try:
            exams = _in_exam_order(rows)
            label = self._first_event(exams[0])
            if label is None:
                return []
            features = self._covariates(exams)
        except ValueError as error:
            raise ValueError(
                f"Framingham participant {patient.patient_id}: {error}"
            ) from error
        time, event = label
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "missing_mask": [float(math.isnan(value)) for value in features],
                "time": time,
                "event": event,
            }
        ]
