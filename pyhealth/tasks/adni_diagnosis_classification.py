from pyhealth.tasks import BaseTask
from typing import Any, ClassVar, Dict, List

class AdniDiagnosisClassification(BaseTask):
    """Classify a T1-weighted brain MRI as Cognitive Normal (CN), mild cognitive impairment (MCI) or Alzheimer's Disease (AD).

    The task is from Liu et al (2019), "On the design of convolutional neural networks for automatic detection of Alzheimer's disease."

    Label mapping: Raw ADNI diagnoses were mapped with 'label_map' as CN / SMC = CN, MCI/EMCI/LMCI = MCI, and AD/DEMENTIA = AD.

    Attributes:
        task_name (str): The name of the task.
        input_schema (Dict[str, str]): The schema for the task input.
        output_schema (Dict[str, str]): The schema for the task output.
        disease (str): The disease label to classify.
    """

    task_name: str = "AdniDiagnosisClassification"
    input_schema: ClassVar[Dict[str, Any]] = {"nifti": ("nifti",{"canonical": False, "normalize": "mri"})}
    output_schema: ClassVar[Dict[str, Any]] = {"label": ("multiclass", {"labels": ["CN","MCI","AD"]},)}
    label_map = {"CN": "CN", "SMC":"CN", "MCI": "MCI", "EMCI": "MCI", "LMCI": "MCI", "AD": "AD", "DEMENTIA": "AD"}

    def __call__(self, patient) -> List[Dict[str, Any]]:
        """Build one sample per image event.

        Args:
            patient: A PyHealth 'Patient' with 'images' events (one
                group of identical images).

        Returns:
            Sample dicts with 'image', 'label'
        """
        samples = []

        # Need to add a dataset YAML config;
        for event in patient.get_events(event_type="scans"):
            patient_id = patient.patient_id
            diagnosis = event.diagnosis
            session_id = event.session_id
            image = event.image_path

            if diagnosis is None:
                continue

            label = self.label_map.get(str(diagnosis).upper())
            if label is None:
                continue

            samples.append({
                "patient_id": patient_id,
                "visit_id": session_id,
                "nifti": image,
                "label": label,
            })
        return samples
