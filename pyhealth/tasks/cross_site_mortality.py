"""One mortality task for MIMIC-IV and eICU, for external validation across them."""

import re
from functools import cache
from itertools import pairwise
from typing import Any, ClassVar

from .base_task import BaseTask


@cache
def _ccs(source: str):
    from pyhealth.medcode import CrossMap

    return CrossMap.load(source, "CCSCM")


def _number(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _decade(age: float) -> str:
    if age < 30:
        return "age:<30"
    if age >= 90:
        return "age:90+"
    low = int(age // 10) * 10
    return f"age:{low}-{low + 9}"


def _mimic_codes(code, version) -> list[str]:
    code = str(code or "").strip()
    if not code or str(version) not in ("9", "10"):
        return []
    return _ccs(f"ICD{version}CM").map(code)


def _is_icd9(code: str) -> bool:
    """Whether a later code of an eICU entry is ICD-9.

    Numeric codes are. So are E codes with three digits (ICD-10 E codes have two
    before the dot). A V code can be either, so it counts when ICD-9 knows it.
    """
    if code[0].isdigit() or re.match(r"E\d{3}", code):
        return True
    return code[0] == "V" and bool(_ccs("ICD9CM").map(code))


def _eicu_codes(value) -> list[str]:
    """CCS categories of eICU's ``icd9code`` field, such as ``"518.81, J96.00"``.

    The field gives a diagnosis in ICD-9, sometimes with several codes, and then in
    ICD-10: ``"038.9, 518.81, R65.20, J96.0"``. Every ICD-9 code is used. The ICD-10
    codes restate them, so they are used only when no ICD-9 code maps: adding both
    would count one diagnosis twice, often under two categories. A single code may
    be either version (``"E87.1"``, ``"401.9"``), so both are tried.
    """
    parts = [part.strip() for part in str(value or "").split(",") if part.strip()]
    if not parts:
        return []
    if len(parts) == 1:
        return _ccs("ICD10CM").map(parts[0]) or _ccs("ICD9CM").map(parts[0])
    nine = [parts[0], *(part for part in parts[1:] if _is_icd9(part))]
    ten = [part for part in parts[1:] if not _is_icd9(part)]
    categories = [c for part in nine for c in _ccs("ICD9CM").map(part)] or [
        c for part in ten for c in _ccs("ICD10CM").map(part)
    ]
    return list(dict.fromkeys(categories))


class CrossSiteNextAdmissionMortality(BaseTask):
    """Will the patient die during the next hospitalization? On MIMIC-IV and eICU.

    The same inputs and label from both databases, so a model trained on one can be
    tested on the other. Works with
    :class:`~pyhealth.datasets.MIMIC4EHRDataset` (tables ``patients``,
    ``admissions``, ``diagnoses_icd``), :class:`~pyhealth.datasets.eICUDataset`
    (table ``diagnosis``) or both pooled in
    :class:`~pyhealth.datasets.PooledDataset`.

    Each adult hospitalization with a following one and at least one diagnosis
    gives a sample. Diagnoses of both ICD versions are grouped into CCS categories.
    The inputs come from the current hospitalization and the label from the next
    one, so diagnosis codes assigned at discharge do not reveal it.

    eICU records only the year of a discharge, so there a pair is used only when the
    order is certain: one hospitalization in an earlier year and one in a later
    year, each the only one of its year. That is a small, selected part of eICU
    (a few thousand patients), which results on it should say.

    Attributes:
        task_name (str): ``"CrossSiteNextAdmissionMortality"``.
        input_schema (Dict[str, str]): ``conditions`` (CCS categories) and
            ``demographics`` (``sex:...`` and ``age:...`` tokens), both sequences.
        output_schema (Dict[str, str]): ``mortality``, binary.

    Samples also carry ``sex`` (``"F"``, ``"M"`` or ``"unknown"``), ``age`` and
    ``race`` (as recorded; eICU records it as ``ethnicity``, so the two sites'
    categories differ), for subgroup results.

    Examples:
        >>> from pyhealth.tasks import CrossSiteNextAdmissionMortality
        >>> CrossSiteNextAdmissionMortality().task_name
        'CrossSiteNextAdmissionMortality'
    """

    task_name: str = "CrossSiteNextAdmissionMortality"
    input_schema: ClassVar[dict[str, str]] = {"conditions": "sequence", "demographics": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"mortality": "binary"}

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """The patient's samples, from whichever database recorded them."""
        if patient.get_events(event_type="patients"):
            return self._mimic4(patient)
        return self._eicu(patient)

    def _sample(self, patient, visit, codes, age, sex, race, died):
        sex = {"F": "F", "M": "M", "Female": "F", "Male": "M"}.get(sex, "unknown")
        return {
            "patient_id": patient.patient_id,
            "visit_id": str(visit),
            "conditions": sorted(set(codes)),
            "demographics": [f"sex:{sex}", _decade(age)],
            "sex": sex,
            "age": age,
            "race": str(race or ""),
            "mortality": int(died),
        }

    def _mimic4(self, patient):
        person = patient.get_events(event_type="patients")[0].attr_dict
        anchor_age, anchor_year = _number(person.get("anchor_age")), _number(person.get("anchor_year"))
        if anchor_age is None or anchor_year is None:
            return []
        diagnoses = {}
        for event in patient.get_events(event_type="diagnoses_icd"):
            row = event.attr_dict
            diagnoses.setdefault(str(row.get("hadm_id")), []).extend(
                _mimic_codes(row.get("icd_code"), row.get("icd_version"))
            )
        admissions = patient.get_events(event_type="admissions")
        samples = []
        for current, following in pairwise(admissions):
            died = str(following.attr_dict.get("hospital_expire_flag"))
            age = anchor_age + current.timestamp.year - anchor_year
            codes = diagnoses.get(str(current.attr_dict.get("hadm_id")), [])
            if died not in ("0", "1") or age < 18 or not codes:
                continue
            samples.append(self._sample(
                patient, current.attr_dict.get("hadm_id"), codes, age,
                person.get("gender"), current.attr_dict.get("race"), died == "1",
            ))
        return samples

    def _eicu(self, patient):
        hospitalizations = {}
        for event in patient.get_events(event_type="patient"):
            row = event.attr_dict
            hospitalizations.setdefault(str(row.get("patienthealthsystemstayid")), []).append(row)
        by_year = {}
        for key, stays in hospitalizations.items():
            by_year.setdefault(_number(stays[0].get("hospitaldischargeyear")), []).append(key)
        if None in by_year:
            return []
        diagnoses = {}
        for event in patient.get_events(event_type="diagnosis"):
            row = event.attr_dict
            diagnoses.setdefault(str(row.get("patientunitstayid")), []).extend(
                _eicu_codes(row.get("icd9code"))
            )
        samples = []
        years = sorted(by_year)
        for earlier, later in pairwise(years):
            if len(by_year[earlier]) != 1 or len(by_year[later]) != 1:
                continue
            current = hospitalizations[by_year[earlier][0]]
            status = hospitalizations[by_year[later][0]][0].get("hospitaldischargestatus")
            age = str(current[0].get("age") or "").strip()
            age = 90.0 if age.startswith(">") else _number(age)
            codes = [c for stay in current for c in diagnoses.get(str(stay.get("patientunitstayid")), [])]
            if status not in ("Alive", "Expired") or age is None or age < 18 or not codes:
                continue
            samples.append(self._sample(
                patient, by_year[earlier][0], codes, age,
                current[0].get("gender"), current[0].get("ethnicity"), status == "Expired",
            ))
        return samples
