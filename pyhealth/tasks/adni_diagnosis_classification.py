"""
    Authors: Anna Clark (GTID: aclark339) and Ananya Kulkarni (GTID: akulkarni351)
    Paper: On the design of convolutional neural networks for automatic detection of Alzheimer's disease (Liu et al., 2019)
    Paper Link: https://arxiv.org/abs/1911.03740
    Description: Multiclass (CN/MCI/AD) diagnosis task from a single T1-weighted brain MRI
"""

from pyhealth.tasks import BaseTask
from pyhealth.data import Patient
from typing import Any, ClassVar, Dict, List

class AdniDiagnosisClassification(BaseTask):
    """Classify a T1-weighted brain MRI as Cognitive Normal (CN), mild cognitive impairment (MCI) or Alzheimer's Disease (AD).

    Label mapping:
        CN / SMC = CN
        MCI / EMCI / LMCI = MCI
        AD / DEMENTIA = AD

    Attributes:
        task_name: The name of the task.
        input_schema: The schema for the task input.
        output_schema: The schema for the task output.
        label_map: Mapping of raw ADNI diagnoses to target classes.

    Examples:
        >>> from pyhealth.tasks.adni_diagnosis_classification import AdniDiagnosisClassification
        >>> task = AdniDiagnosisClassification()
        >>> task.label_map["EMCI"]
        'MCI'
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "AdniDiagnosisClassification"
    input_schema: ClassVar[Dict[str, Any]] = {"nifti": ("nifti",{"canonical": False, "normalize": "mri"})}
    output_schema: ClassVar[Dict[str, Any]] = {"label": ("multiclass", {"labels": ["CN","MCI","AD"]},)}
    label_map = {"CN": "CN", "SMC":"CN", "MCI": "MCI", "EMCI": "MCI", "LMCI": "MCI", "AD": "AD", "DEMENTIA": "AD"}

    def __call__(self, patient: Patient) -> List[Dict[str, Any]]:
        """Build one sample per MRI scan event.

        Args:
            patient: A PyHealth Patient with 'scans' events.

        Returns:
            Sample dictionaries containing patient_id,
            visit_id, nifti, and label.
        """

        samples = []

        for event in patient.get_events(event_type="scans"):
            patient_id = patient.patient_id
            diagnosis = event.diagnosis
            session_id = event.session_id
            image = event.image_path

            if diagnosis is None:
                continue

            label = self.label_map.get(str(diagnosis).strip().upper())
            if label is None:
                continue

            samples.append({
                "patient_id": patient_id,
                "visit_id": session_id,
                "nifti": image,
                "label": label,
            })

        return samples
