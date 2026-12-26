"""Novel-class task variants: the held-out class is marked by its patient id and can be held out by that prefix."""

import types

import numpy as np
import pytest

import pyhealth.tasks as tasks
from pyhealth.datasets import create_sample_dataset
from pyhealth.tasks.isic2019_classification import _ISIC8
from pyhealth.tasks.novelty import (
    COVID_CLASSES,
    ISIC_CLASSES,
    NOVELTY_TASKS,
    TUEV_CLASSES,
    NoveltyMixin,
)


def _patient(pid, label):
    event = types.SimpleNamespace(path=f"/img/{pid}.png", label=label)
    return types.SimpleNamespace(patient_id=pid, get_events=lambda event_type=None: [event])


def test_one_task_per_class_with_unique_names_exported_from_the_package():
    names = [t.__name__ for t in NOVELTY_TASKS]
    assert len(names) == len(set(names)) == 4 + 8 + 6
    for name in names:
        assert getattr(tasks, name).__name__ == name
    assert "COVID19CXRClassificationNovelViralPneumonia" in names
    assert "COVID19CXRClassificationNovelLungOpacity" in names
    assert "ISIC2019ClassificationNovelMEL" in names and "EEGEventsTUEVNovelGPED" in names


def test_task_name_matches_the_class_and_the_schema_is_inherited():
    for cls in NOVELTY_TASKS:
        assert cls.task_name == cls.__name__
        assert issubclass(cls, NoveltyMixin)
    covid = tasks.COVID19CXRClassificationNovelNormal
    assert covid.output_schema == tasks.COVID19CXRClassification.output_schema


def test_the_class_lists_match_the_base_tasks():
    assert tuple(name for name, _ in ISIC_CLASSES) == _ISIC8
    assert [v for _, v in TUEV_CLASSES] == list(range(6))
    assert [n for n, _ in COVID_CLASSES] == ["COVID", "Lung Opacity", "Normal", "Viral Pneumonia"]


def test_novel_samples_get_the_novel_prefix_and_a_known_placeholder_label():
    task = tasks.COVID19CXRClassificationNovelViralPneumonia()
    known = task(_patient("a", "Normal"))[0]
    novel = task(_patient("b", "Viral Pneumonia"))[0]
    assert known["patient_id"] == "known:a" and known["disease"] == "Normal"
    assert novel["patient_id"] == "novel:b"
    assert novel["disease"] == "COVID"                      # the first class that is not the novel one
    assert novel["image"] == "/img/b.png"


def test_the_placeholder_is_never_the_novel_class():
    for cls in NOVELTY_TASKS:
        assert cls.placeholder_label != cls.novel_label


def test_the_mixin_leaves_other_fields_alone():
    class Base:
        def __call__(self, patient):
            return [{"patient_id": patient, "disease": "A", "extra": 1}]

    class Task(NoveltyMixin, Base):
        label_key, novel_label, placeholder_label = "disease", "A", "B"

    out = Task()("z")[0]
    assert out == {"patient_id": "novel:z", "disease": "B", "extra": 1}


def test_the_novel_class_can_be_held_out_by_the_patient_id_prefix():
    task = tasks.COVID19CXRClassificationNovelViralPneumonia()
    names = ["COVID", "Lung Opacity", "Normal", "Viral Pneumonia"] * 3
    rows = [sample for i, name in enumerate(names) for sample in task(_patient(str(i), name))]
    samples = create_sample_dataset(rows, {"image": "raw"}, {"disease": "multiclass"}, in_memory=True)

    novel = [i for i, s in enumerate(samples) if s["patient_id"].startswith("novel:")]
    known = [i for i, s in enumerate(samples) if s["patient_id"].startswith("known:")]

    assert len(samples.subset(novel)) == 3 and len(samples.subset(known)) == 9
    assert samples.output_processors["disease"].size() == 3      # the novel class is not a label


def _isic_patient(pid, diagnosis):
    event = types.SimpleNamespace(path=f"/img/{pid}.jpg", diagnosis=diagnosis, split="train", image_id=pid, is_ham10000="0.0")
    return types.SimpleNamespace(patient_id=pid, get_events=lambda event_type=None: [event])


def test_isic_novel_samples_are_marked_through_the_base_task():
    task = tasks.ISIC2019ClassificationNovelAK()
    novel = task(_isic_patient("a", "AK"))[0]
    known = task(_isic_patient("b", "NV"))[0]
    assert (novel["patient_id"], novel["diagnosis"]) == ("novel:a", "MEL")
    assert (known["patient_id"], known["diagnosis"]) == ("known:b", "NV")
    assert task(_isic_patient("c", "UNK")) == []


def test_isic_with_merged_classes_rejects_the_tasks_that_could_mark_nothing():
    for name in ("MEL", "NV", "BCC"):
        task = getattr(tasks, f"ISIC2019ClassificationNovel{name}")(label_scheme="climb5")
        assert task(_isic_patient("a", name))[0]["patient_id"] == "novel:a"
        assert task(_isic_patient("b", "SCC"))[0]["diagnosis"] == "AKIEC"
    for name in ("AK", "BKL", "DF", "VASC", "SCC"):
        with pytest.raises(ValueError, match="is not a label"):
            getattr(tasks, f"ISIC2019ClassificationNovel{name}")(label_scheme="climb5")


def test_tuev_novel_events_are_marked_through_the_base_task(monkeypatch):
    base = tasks.EEGEventsTUEV
    monkeypatch.setattr(base, "readEDF", staticmethod(lambda *args, **kwargs: (np.zeros((16, 1000)), None, None, None)))
    monkeypatch.setattr(base, "convert_signals", staticmethod(lambda signals, raw: signals))
    # two events with the 1-based codes of the .rec file: 2 is GPED, 6 is BCKG
    events = (np.ones((2, 16, 1000)), np.zeros((2, 1)), np.array([[2.0], [6.0]]))
    monkeypatch.setattr(base, "BuildEvents", staticmethod(lambda signals, times, rec, rate: events))
    recording = types.SimpleNamespace(signal_file="/x.edf")
    patient = types.SimpleNamespace(patient_id="p", get_events=lambda split: [recording] if split == "train" else [])

    novel, known = tasks.EEGEventsTUEVNovelGPED(compute_stft=False)(patient)

    assert (novel["patient_id"], novel["label"]) == ("novel:p", 0)
    assert (known["patient_id"], known["label"]) == ("known:p", 5)
