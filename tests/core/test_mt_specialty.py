"""MedicalTranscriptionsSpecialty: twelve clinical specialties with a patient id."""

import types

from pyhealth.tasks import MedicalTranscriptionsSpecialty
from pyhealth.tasks.medical_transcriptions_classification import SPECIALTIES


def _patient(pid, specialty, text):
    event = types.SimpleNamespace(attr_dict={"transcription": text, "medical_specialty": specialty, "description": "d"}, transcription=text, medical_specialty=specialty)
    return types.SimpleNamespace(patient_id=pid, get_events=lambda event_type=None, **_: [event])


def test_keeps_a_clinical_specialty_with_the_patient_id_and_a_stripped_label():
    out = MedicalTranscriptionsSpecialty()(_patient("7", " Cardiovascular / Pulmonary", "Chest pain."))
    assert out == [{"patient_id": "7", "transcription": "Chest pain.", "medical_specialty": "Cardiovascular / Pulmonary"}]


def test_drops_note_types_rare_specialties_and_empty_text():
    task = MedicalTranscriptionsSpecialty()
    assert task(_patient("1", " Consult - History and Phy.", "text")) == []
    assert task(_patient("2", " Pain Management", "text")) == []
    assert task(_patient("3", " Surgery", "   ")) == []


def test_there_are_twelve_specialties_and_the_schema_is_inherited():
    assert len(SPECIALTIES) == 12 and len(set(SPECIALTIES)) == 12
    assert MedicalTranscriptionsSpecialty.input_schema == {"transcription": "text"}
    assert MedicalTranscriptionsSpecialty.output_schema == {"medical_specialty": "multiclass"}
