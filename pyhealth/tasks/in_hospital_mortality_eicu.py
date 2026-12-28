"""In-hospital mortality from the first day of an ICU stay on eICU-CRD."""

from typing import Any, ClassVar

from .base_task import BaseTask

# stands for a kind of record the first day has none of
_NONE = "none_recorded"


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


class InHospitalMortality24hEICU(BaseTask):
    """Will the patient die during this hospitalization, from the first ICU day?

    Works with :class:`~pyhealth.datasets.eICUDataset` loaded with the
    ``diagnosis``, ``medication`` and ``physicalexam`` tables.

    Each hospitalization (``patienthealthsystemstayid``) gives at most one sample,
    from its first ICU stay. Only what is recorded up to 24 hours after ICU
    admission is used, and the label is the hospital discharge status. A stay is
    left out if the patient is under 18 or of unknown age, left the ICU (alive or
    dead) within 24 hours, has no known discharge status, or has none of the
    three kinds of record. A kind that is missing alone is not a reason to leave
    a stay out: many eICU hospitals do not report all three.

    Unlike :class:`~pyhealth.tasks.MortalityPredictionEICU`, which predicts death
    at the next ICU stay, this needs no ordering of hospitalizations, which eICU's
    year-only dates cannot give.

    Attributes:
        task_name (str): ``"InHospitalMortality24hEICU"``.
        input_schema (Dict[str, str]): ``conditions`` (diagnosis codes),
            ``procedures`` (physical exam paths) and ``drugs`` (drug names, without
            cancelled orders), each a sequence.
        output_schema (Dict[str, str]): ``mortality``, binary.

    Examples:
        >>> from pyhealth.datasets import eICUDataset
        >>> from pyhealth.tasks import InHospitalMortality24hEICU
        >>> dataset = eICUDataset(
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=["diagnosis", "medication", "physicalExam"],
        ... )
        >>> samples = dataset.set_task(InHospitalMortality24hEICU())
    """

    task_name: str = "InHospitalMortality24hEICU"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    WINDOW_MINUTES: ClassVar[int] = 24 * 60

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """One sample per eligible hospitalization of the patient."""
        first = {}
        for stay in patient.get_events(event_type="patient"):
            hospitalization = stay.attr_dict.get("patienthealthsystemstayid")
            number = _number(stay.attr_dict.get("unitvisitnumber"))
            number = float("inf") if number is None else number
            if hospitalization not in first or number < first[hospitalization][0]:
                first[hospitalization] = (number, stay.attr_dict)

        samples = []
        for _, stay in first.values():
            status = stay.get("hospitaldischargestatus")
            age = str(stay.get("age") or "").strip()
            adult = age.startswith(">") or (_number(age) or 0) >= 18
            left_icu = _number(stay.get("unitdischargeoffset"))
            if status not in ("Alive", "Expired") or not adult:
                continue
            if left_icu is None or left_icu < self.WINDOW_MINUTES:
                continue
            stay_id = str(stay.get("patientunitstayid"))
            conditions = self._first_day(patient, stay_id, "diagnosis", "diagnosisoffset", "icd9code")
            procedures = self._first_day(
                patient, stay_id, "physicalexam", "physicalexamoffset", "physicalexampath"
            )
            drugs = self._first_day(patient, stay_id, "medication", "drugstartoffset", "drugname")
            if not (conditions or procedures or drugs):
                continue
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": stay_id,
                    "conditions": conditions or [_NONE],
                    "procedures": procedures or [_NONE],
                    "drugs": drugs or [_NONE],
                    "mortality": int(status == "Expired"),
                }
            )
        return samples

    def _first_day(self, patient, stay_id, table, offset_column, value_column) -> list[str]:
        values = []
        for event in patient.get_events(event_type=table):
            attributes = event.attr_dict
            if str(attributes.get("patientunitstayid")) != stay_id:
                continue
            offset = _number(attributes.get(offset_column))
            value = str(attributes.get(value_column) or "").strip()
            cancelled = attributes.get("drugordercancelled") == "Yes"
            if offset is not None and offset <= self.WINDOW_MINUTES and value and not cancelled:
                values.append(value)
        return values


def _landmark(hours: int):
    """A mortality task from the first ``hours`` hours of the ICU stay (a landmark), see :class:`InHospitalMortality24hEICU`.

    Only what is recorded up to the landmark is used, the label is the hospital discharge status, and a stay that ends before the landmark
    is left out: every patient in the cohort is still in the ICU when the prediction is made. The same patient therefore appears at several
    landmarks with more information at each, which is how a bedside warning is updated.
    """
    name = f"InHospitalMortality{hours}hEICU"
    return type(
        name,
        (InHospitalMortality24hEICU,),
        {
            "task_name": name,
            "WINDOW_MINUTES": hours * 60,
            "__module__": __name__,
            "__doc__": f"In-hospital mortality from the first {hours} hours of the ICU stay (a landmark of the early-warning family).",
        },
    )


InHospitalMortality6hEICU = _landmark(6)
InHospitalMortality12hEICU = _landmark(12)
InHospitalMortality48hEICU = _landmark(48)
InHospitalMortality72hEICU = _landmark(72)
