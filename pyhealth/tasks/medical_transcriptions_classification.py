from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask


class MedicalTranscriptionsClassification(BaseTask):
    """Task for classifying medical transcriptions into medical specialties.

    Works with :class:`~pyhealth.datasets.MedicalTranscriptionsDataset`.

    This task takes medical transcription text as input and predicts the
    corresponding medical specialty. It processes patient records containing
    mtsamples events and extracts transcription and medical specialty
    information.

    Attributes:
        task_name (str): Name of the task
        input_schema (Dict[str, str]): Schema defining input features
        output_schema (Dict[str, str]): Schema defining output features

    Examples:
        >>> from pyhealth.datasets import MedicalTranscriptionsDataset
        >>> from pyhealth.tasks import MedicalTranscriptionsClassification
        >>> dataset = MedicalTranscriptionsDataset(
        ...     root="/path/to/medical_transcriptions",
        ... )
        >>> task = MedicalTranscriptionsClassification()
        >>> samples = dataset.set_task(task)
    """

    task_name: str = "MedicalTranscriptionsClassification"
    input_schema: ClassVar[dict[str, str]] = {"transcription": "text"}
    output_schema: ClassVar[dict[str, str]] = {"medical_specialty": "multiclass"}

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Process a patient record to extract medical transcription samples.

        Args:
            patient (Patient): Patient record containing medical
                transcription events

        Returns:
            List[Dict[str, Any]]: List of samples containing transcription
                and medical specialty
        """
        event = patient.get_events(event_type="mtsamples")
        # There should be only one event
        assert len(event) == 1
        event = event[0]

        transcription_valid = isinstance(event.transcription, str)
        specialty_valid = isinstance(event.medical_specialty, str)

        if transcription_valid and specialty_valid:
            sample = {
                "id": patient.patient_id,
                "transcription": event.transcription,
                "medical_specialty": event.medical_specialty,
            }
            return [sample]
        else:
            return []


SPECIALTIES = (
    "Surgery", "Cardiovascular / Pulmonary", "Orthopedic", "Radiology", "General Medicine", "Gastroenterology",
    "Neurology", "Obstetrics / Gynecology", "Urology", "ENT - Otolaryngology", "Neurosurgery", "Hematology - Oncology",
)


class MedicalTranscriptionsSpecialty(MedicalTranscriptionsClassification):
    """Medical specialty of a transcription, for the twelve clinical specialties with at least 90 reports.

    The 40 labels of MTSamples include note types that are not specialties (consultations, SOAP notes, discharge summaries, office
    notes, emergency room reports) and many classes of a handful of reports. This task keeps the twelve specialties with at least 90
    transcriptions (3,415 of the 4,999 reports, see ``SPECIALTIES``), drops empty transcriptions, strips the label and gives the sample
    its patient id so patient-level splits apply.

    It subclasses :class:`MedicalTranscriptionsClassification` on purpose, to reuse that task's event parsing and
    input and output schemas; only the sample filtering differs.

    Examples:
        >>> MedicalTranscriptionsSpecialty.task_name
        'MedicalTranscriptionsSpecialty'
    """

    task_name: str = "MedicalTranscriptionsSpecialty"

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        samples = []
        for sample in super().__call__(patient):
            label = str(sample["medical_specialty"]).strip()
            text = str(sample["transcription"] or "").strip()
            if label in SPECIALTIES and text:
                samples.append({"patient_id": patient.patient_id, "transcription": text, "medical_specialty": label})
        return samples
