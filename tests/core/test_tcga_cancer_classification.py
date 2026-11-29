
import json

import numpy as np
import pytest

from pyhealth.tasks import TCGACancerClassification


class FakePatient:
    def __init__(self, patient_id: str, events: dict) -> None:
        self.patient_id = patient_id
        self._events = events

    def get_events(self, event_type: str):
        return self._events.get(event_type, [])


def make_patient(cohort="BRCA", embedding=None, n_events=1):
    if embedding is None:
        embedding = np.random.default_rng(0).standard_normal(256).astype(
            np.float32
        )

    event_attrs = {
        "cohort": f"TCGA-{cohort}",
        "embedding": json.dumps(np.asarray(embedding).tolist()),
    }

    events = [event_attrs] * n_events
    return FakePatient("test_patient", {"tcga_rna_seq": events})


def test_valid_patient():
    task = TCGACancerClassification()
    patient = make_patient()

    samples = task(patient)

    assert len(samples) == 1
    assert samples[0]["cancer_type"] == "BRCA"
    assert samples[0]["embedding"].shape == (256,)
    assert samples[0]["embedding"].dtype == np.float32


def test_unknown_cohort():
    task = TCGACancerClassification()
    patient = make_patient(cohort="TCGA-UNKNOWN")

    with pytest.raises(ValueError, match="Unknown TCGA cohort"):
        task(patient)


def test_invalid_embedding_shape():
    task = TCGACancerClassification()
    patient = make_patient(embedding=[0.1] * 100)

    with pytest.raises(ValueError, match="Embedding must be shape"):
        task(patient)


def test_non_finite_embedding():
    embedding = [0.1] * 256
    embedding[0] = float("nan")

    task = TCGACancerClassification()
    patient = make_patient(embedding=embedding)

    with pytest.raises(ValueError, match="non-finite"):
        task(patient)


def test_no_events():
    task = TCGACancerClassification()
    patient = make_patient(n_events=0)

    assert task(patient) == []


def test_multiple_events():
    task = TCGACancerClassification()
    patient = make_patient(n_events=2)

    with pytest.raises(ValueError, match="exactly one"):
        task(patient)


def test_task_produces_correctly_shaped_sample():
    task = TCGACancerClassification()
    samples = task(make_patient())

    assert len(samples) == 1
    assert samples[0]["patient_id"] == "test_patient"
    assert samples[0]["cancer_type"] == "BRCA"
    assert samples[0]["embedding"].shape == (256,)
