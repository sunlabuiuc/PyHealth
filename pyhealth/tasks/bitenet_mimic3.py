"""BiteNet supervised histories for MIMIC-III (Peng et al., ICDM 2020).

Paper https://arxiv.org/abs/2009.13252
Reference https://github.com/Xueping/BiteNet/blob/f9760e5/dataset/dataset_full.py
"""

from abc import abstractmethod
from collections import defaultdict
from datetime import datetime

from pyhealth.data import Event, Patient
from pyhealth.tasks.base_task import BaseTask


def _codes(patient, table, prefix):
    """Preserve source order within each admission and retain full ICD-9 codes."""
    grouped = defaultdict(list)
    for event in patient.get_events(event_type=table):
        if event.icd9_code and event.icd9_code.strip():
            grouped[event.hadm_id].append(prefix + event.icd9_code.strip())
    return grouped


class _BiteNetReadmissionMIMIC3(BaseTask):
    """Share visit selection and input construction across label definitions."""

    input_schema = {"codes": "nested_sequence", "interval": "tensor"}
    output_schema = {"readmission": "binary"}

    def __init__(self, include_procedures: bool = False) -> None:
        super().__init__()
        self.include_procedures = include_procedures

    @abstractmethod
    def _label(self, index: Event, target: Event) -> int | None:
        """Return the protocol's binary label or None for an ineligible pair."""

    def __call__(self, patient: Patient) -> list[dict]:
        """Withhold the last eligible visit. Missing follow-up yields no sample."""
        dx = _codes(patient, "diagnoses_icd", "DX:")
        visits = [
            v for v in patient.get_events(event_type="admissions")
            if v.timestamp is not None and v.hadm_id in dx
        ]
        if len(visits) < 2:
            return []
        history, target = visits[-11:-1], visits[-1]
        index = history[-1]
        label = self._label(index, target)
        if label is None:
            return []

        codes = [dx[v.hadm_id] for v in history]
        if self.include_procedures:
            tx = _codes(patient, "procedures_icd", "TX:")
            codes = [row + tx[v.hadm_id][:10] for row, v in zip(codes, history)]
        first = history[0].timestamp.date()
        return [{
            "patient_id": patient.patient_id,
            "visit_id": index.hadm_id,
            "codes": codes,
            "interval": [(v.timestamp.date() - first).days + 1 for v in history],
            "readmission": label,
        }]


class BiteNetOriginalReadmissionMIMIC3(_BiteNetReadmissionMIMIC3):
    """Follow the released BiteNet dataset_full.py readmission label.

    A return within 30 calendar days of the index admission is positive,
    including elective returns. Discharge time and admission type are unused.

    Args:
        include_procedures: Append up to ten procedures per history visit.
    """

    task_name = "BiteNetOriginalReadmissionMIMIC3"

    def _label(self, index: Event, target: Event) -> int:
        days = (target.timestamp.date() - index.timestamp.date()).days
        return int(days <= 30)


class BiteNetPaperReadmissionMIMIC3(_BiteNetReadmissionMIMIC3):
    """Approximate the unplanned return outcome in Peng et al., Section V-B.

    Count EMERGENCY and URGENT as unplanned within 30 calendar days of
    discharge. ELECTIVE returns are negative. Skip ambiguous in-window
    admission types and missing or inconsistent index discharge times.

    Args:
        include_procedures: Append up to ten procedures per history visit.
    """

    task_name = "BiteNetPaperReadmissionMIMIC3"

    def _label(self, index: Event, target: Event) -> int | None:
        try:
            discharge = datetime.fromisoformat(str(index.dischtime))
        except (AttributeError, ValueError):
            return None
        if not index.timestamp <= discharge <= target.timestamp:
            return None
        if (target.timestamp.date() - discharge.date()).days > 30:
            return 0
        kind = getattr(target, "admission_type", None)
        if kind in ("EMERGENCY", "URGENT"):
            return 1
        if kind == "ELECTIVE":
            return 0
        return None
