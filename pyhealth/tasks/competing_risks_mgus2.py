"""MGUS2 competing risks task: progression to plasma cell malignancy or death.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html
"""

import math
from typing import Any

from pyhealth.data import Event, Patient

from .base_task import BaseTask

MGUS2_DEMOGRAPHIC = ("age", "sex", "dxyr")
MGUS2_LABORATORY = ("hgb", "creat", "mspike")
MGUS2_FEATURE_SETS = {
    "all": MGUS2_DEMOGRAPHIC + MGUS2_LABORATORY,
    "demographic": MGUS2_DEMOGRAPHIC,
    "laboratory": MGUS2_LABORATORY,
}

_MISSING_TOKENS = frozenset({"", "na", "nan"})
_SEX_CODES = {"F": 0.0, "M": 1.0}
_CENSORED, _PROGRESSION, _DEATH = 0, 1, 2


def _is_missing(value: Any) -> bool:
    """Tell whether a source field holds no value.

    Args:
        value: Field of an MGUS2 event, usually a string or None.

    Returns:
        True for None, an empty string, NA or NaN in any letter case.
    """
    return value is None or str(value).strip().lower() in _MISSING_TOKENS


def _to_number(value: Any, name: str) -> float:
    """Convert a source field to a float.

    Args:
        value: Field of an MGUS2 event.
        name: Column name, used in the error message.

    Returns:
        The numeric value, or NaN when the field is missing.

    Raises:
        ValueError: If the field is present and is not a number.
    """
    if _is_missing(value):
        return math.nan
    try:
        return float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a number, got {value!r}") from error


def _covariate(row: Event, name: str) -> float:
    """Encode one covariate as a float.

    Args:
        row: The single MGUS2 event of a patient.
        name: Covariate name from MGUS2_FEATURE_SETS.

    Returns:
        The numeric value, with sex coded 1.0 for M and 0.0 for F. A missing
        field gives NaN.

    Raises:
        ValueError: If sex is neither F nor M, or a value is not a finite
            number.
    """
    value = row[name]
    if name == "sex":
        if _is_missing(value):
            return math.nan
        code = str(value).strip()
        if code not in _SEX_CODES:
            raise ValueError(f"sex must be F or M, got {value!r}")
        return _SEX_CODES[code]
    number = _to_number(value, name)
    if math.isinf(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def _months(row: Event, name: str) -> float:
    """Read a time to an event or to last contact.

    Args:
        row: The single MGUS2 event of a patient.
        name: Either ptime or futime.

    Returns:
        The time in months.

    Raises:
        ValueError: If the time is missing, not finite or not positive.
    """
    months = _to_number(row[name], name)
    if not math.isfinite(months) or months <= 0:
        raise ValueError(f"{name} must be a positive finite time, got {row[name]!r}")
    return months


def _indicator(row: Event, name: str) -> bool:
    """Read a 0/1 event indicator.

    Args:
        row: The single MGUS2 event of a patient.
        name: Either pstat or death.

    Returns:
        True when the event occurred.

    Raises:
        ValueError: If the field is not 0 or 1.
    """
    flag = _to_number(row[name], name)
    if flag not in (0.0, 1.0):
        raise ValueError(f"{name} must be 0 or 1, got {row[name]!r}")
    return flag == 1.0


class CompetingRisksMGUS2(BaseTask):
    """First event after an MGUS diagnosis, with death as a competing risk.

    Works with :class:`~pyhealth.datasets.MGUS2Dataset`. Each patient gives
    one sample built from the values recorded at diagnosis. The event label
    is 1 for progression to a plasma cell malignancy at ``ptime``, 2 for
    death without progression at ``futime`` and 0 for censoring at
    ``futime``. Time is in months since diagnosis.

    Features are floats in the order of ``feature_names``. Sex is 1.0 for M
    and 0.0 for F. A missing value stays NaN and is flagged with 1.0 in
    ``missing_mask``, so imputation can be fitted on the training split with
    :class:`~pyhealth.tasks.competing_risks.CompetingRisksPreprocessor`.

    Args:
        feature_set: Key of ``MGUS2_FEATURE_SETS``: ``"all"`` (age, sex,
            dxyr, hgb, creat, mspike), ``"demographic"`` (age, sex, dxyr)
            or ``"laboratory"`` (hgb, creat, mspike).
        death_as_censoring: If True, a death without progression is labeled
            0 at the same time, which leaves progression as the only event.
        max_followup: Optional administrative censoring time in months. A
            sample with a longer time is censored at this time.

    Attributes:
        feature_set: The selected feature set name.
        death_as_censoring: Whether death is labeled as censoring.
        max_followup: The administrative censoring time in months, or None.
        feature_names: Covariate names in feature order.
        num_risks: Number of event types, 1 with ``death_as_censoring`` and
            2 otherwise.

    Raises:
        ValueError: If ``feature_set`` is unknown, or ``max_followup`` is not
            a positive finite number.

    Examples:
        >>> task = CompetingRisksMGUS2(feature_set="laboratory")
        >>> task.feature_names
        ('hgb', 'creat', 'mspike')
        >>> task.output_schema
        {'time': 'raw', 'event': 'raw'}
        >>> CompetingRisksMGUS2(death_as_censoring=True).num_risks
        1
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "CompetingRisksMGUS2"

    def __init__(
        self,
        feature_set: str = "all",
        death_as_censoring: bool = False,
        max_followup: float | None = None,
    ) -> None:
        """Set the schemas and store the task options."""
        if feature_set not in MGUS2_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {sorted(MGUS2_FEATURE_SETS)}, "
                f"got {feature_set!r}"
            )
        if max_followup is not None:
            max_followup = float(max_followup)
            if not math.isfinite(max_followup) or max_followup <= 0:
                raise ValueError("max_followup must be a positive finite number")
        self.input_schema = {"features": "raw", "missing_mask": "raw"}
        self.output_schema = {"time": "raw", "event": "raw"}
        self.feature_set = feature_set
        self.death_as_censoring = bool(death_as_censoring)
        self.max_followup = max_followup
        self.feature_names = MGUS2_FEATURE_SETS[feature_set]
        self.num_risks = 1 if self.death_as_censoring else 2
        super().__init__()

    def _first_event(self, row: Event) -> tuple[float, int]:
        """Derive the label of a patient and apply the task options.

        Args:
            row: The single MGUS2 event of a patient.

        Returns:
            The time in months and the event label.

        Raises:
            ValueError: If an indicator is not 0 or 1, a time is not positive
                and finite, or ``ptime`` is later than ``futime``.
        """
        progression_time = _months(row, "ptime")
        followup_time = _months(row, "futime")
        progressed = _indicator(row, "pstat")
        died = _indicator(row, "death")
        if progression_time > followup_time:
            raise ValueError(
                f"ptime {progression_time:g} is later than futime {followup_time:g}"
            )
        if progressed:
            time, event = progression_time, _PROGRESSION
        elif died:
            time, event = followup_time, _DEATH
        else:
            time, event = followup_time, _CENSORED
        if self.death_as_censoring and event == _DEATH:
            event = _CENSORED
        if self.max_followup is not None and time > self.max_followup:
            time, event = self.max_followup, _CENSORED
        return time, event

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Build the sample of one patient.

        Args:
            patient: Patient loaded by MGUS2Dataset.

        Returns:
            An empty list for a patient without an mgus2 event. Otherwise one
            sample with ``patient_id``, ``features``, ``missing_mask``,
            ``time`` and ``event``.

        Raises:
            ValueError: If the patient has more than one row, sex is neither
                F nor M, ``pstat`` or ``death`` is not 0 or 1, a time is not
                positive and finite, ``ptime`` is later than ``futime``, or a
                covariate is not a finite number.
        """
        rows = patient.get_events("mgus2")
        if not rows:
            return []
        if len(rows) > 1:
            raise ValueError(
                f"MGUS2 patient {patient.patient_id} has {len(rows)} rows, expected one"
            )
        try:
            features = [_covariate(rows[0], name) for name in self.feature_names]
            time, event = self._first_event(rows[0])
        except ValueError as error:
            raise ValueError(f"MGUS2 patient {patient.patient_id}: {error}") from error
        return [
            {
                "patient_id": patient.patient_id,
                "features": features,
                "missing_mask": [float(math.isnan(value)) for value in features],
                "time": time,
                "event": event,
            }
        ]
