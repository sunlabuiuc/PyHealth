"""BiteNet supervised histories for MIMIC-III (Peng et al., ICDM 2020).

Paper https://arxiv.org/abs/2009.13252
Reference https://github.com/Xueping/BiteNet/blob/f9760e5/dataset/dataset_full.py
"""

import json
from abc import abstractmethod
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from pyhealth.data import Event, Patient
from pyhealth.tasks.base_task import BaseTask


def _codes(patient, table, prefix):
    """Preserve source order within each admission and retain full ICD-9 codes."""
    grouped = defaultdict(list)
    for event in patient.get_events(event_type=table):
        if event.icd9_code and event.icd9_code.strip():
            grouped[event.hadm_id].append(prefix + event.icd9_code.strip())
    return grouped


class _BiteNetMIMIC3(BaseTask):
    """Share visit selection and input construction across label definitions."""

    input_schema = {"codes": "nested_sequence", "interval": "tensor"}

    def __init__(self, include_procedures: bool = False) -> None:
        super().__init__()
        self.include_procedures = include_procedures

    @abstractmethod
    def _target(self, index: Event, target: Event, diagnoses: list[str]) -> dict | None:
        """Build the held-out outcome or skip an ineligible pair."""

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
        label = self._target(index, target, dx[target.hadm_id])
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
            **label,
        }]


class _BiteNetReadmissionMIMIC3(_BiteNetMIMIC3):
    output_schema = {"readmission": "binary"}

    def _target(self, index, target, diagnoses):
        label = self._label(index, target)
        return None if label is None else {"readmission": label}

    @abstractmethod
    def _label(self, index: Event, target: Event) -> int | None:
        """Return the protocol's binary label or None for an ineligible pair."""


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


class BiteNetDiagnosisMIMIC3(_BiteNetMIMIC3):
    """Predict distinct second-level ICD-9 categories at the final visit.

    Args:
        hierarchy_path: Path to the authors' utils/ontologies/codes_2L.json.
        include_procedures: Append up to ten procedures per history visit.
            Procedures never contribute to diagnosis labels.
    """

    task_name = "BiteNetDiagnosisMIMIC3"

    def __init__(self, hierarchy_path: str | Path, include_procedures: bool = False):
        super().__init__(include_procedures)
        # TODO: Consume the hierarchy processor's prepared output here. That
        # output should handle loading from disk or reusing an in-memory index.
        with Path(hierarchy_path).open(encoding="utf-8") as source:
            categories = [path[1]["code"] for path in json.load(source)]
        if not categories:
            raise ValueError("Expected second-level ICD-9 categories")
        self.output_schema = {"diagnoses": ("multilabel", {"labels": categories})}
        self._categories = {}
        for category in categories:
            start, _, end = category.partition("-")
            letter = start[0] if start[0] in "EV" else ""
            width = len(start) - len(letter)
            low = int(start.removeprefix(letter))
            high = int((end or start).removeprefix(letter))
            for number in range(low, high + 1):
                prefix = f"{letter}{number:0{width}d}"
                if prefix in self._categories:
                    raise ValueError(f"Overlapping ICD-9 categories at {prefix}")
                self._categories[prefix] = category

    def _category(self, code: str) -> str:
        """Match the authors' four-character E and three-character other prefixes."""
        # TODO: Delegate prefix resolution to the prepared mapping and verify
        # identical categories and label order for both storage paths.
        prefix = code[:4] if code.startswith("E") else code[:3]
        if prefix not in self._categories:
            raise ValueError("Unmapped ICD-9 target. Check the hierarchy and input codes.")
        return self._categories[prefix]

    def _target(self, index, target, diagnoses):
        categories = {self._category(code.removeprefix("DX:")) for code in diagnoses}
        return {"diagnoses": sorted(categories)}
