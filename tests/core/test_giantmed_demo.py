"""Synthetic smoke test for the GiantMed example's offline CLI flow."""

import gzip
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from examples.drug_recommendation import giantmed_mimic3 as example


@pytest.mark.parametrize(
    ("mimic_version", "compressed"), [(3, True), (4, True), (4, False)]
)
def test_demo_refinement_runs_example_pipeline_offline(
    monkeypatch, capsys, tmp_path, mimic_version, compressed
):
    """Exercise CLI orchestration and the real refiner with a stub backbone."""
    raw = {
        name: {
            "patient_id": name,
            "visit_id": "visit-" + name,
            "conditions": [["diagnosis"]],
            "procedures": [["procedure"]],
            "drugs_hist": [[]],
            "drugs": ["A10A"],
        }
        for name in ("train", "validation", "test")
    }

    class Partition:
        def __init__(self, name):
            self.name = name
            self.patient_to_index = {name: [0]}
            self.output_processors = {
                "drugs": SimpleNamespace(label_vocab={"A10A": 0, "C03C": 1})
            }

        def __len__(self):
            return 1

    constructed = []

    class Dataset:
        def __init__(self, **kwargs):
            constructed.append(("dataset", mimic_version))

        def set_task(self, task, split):
            return tuple(Partition(name) for name in raw)

        def get_patient(self, patient_id):
            return raw[patient_id]

    class Task:
        def __init__(self, **kwargs):
            constructed.append(("task", mimic_version))

        def __call__(self, patient):
            return [patient]

    class Backbone:
        def __init__(self, dataset):
            self.ddi_adj_matrix = torch.zeros((2, 2)).numpy()

        def eval(self):
            pass

        def __call__(self, **batch):
            return {
                "y_prob": torch.tensor([[0.4, 0.6]]),
                "y_true": torch.tensor([[1, 0]]),
            }

    class Trainer:
        def __init__(self, **kwargs):
            pass

        def train(self, *args, **kwargs):
            assert kwargs["epochs"] == 1

    class Terminology:
        def __contains__(self, item):
            return False

    def dataloader(part, **kwargs):
        sample = raw[part.name]
        return [
            {"patient_id": [sample["patient_id"]], "visit_id": [sample["visit_id"]]}
        ]

    def forbid_network(*args, **kwargs):
        raise AssertionError("The demo responder must not make network requests")

    monkeypatch.setattr(
        example, "MIMIC3Dataset" if mimic_version == 3 else "MIMIC4EHRDataset", Dataset
    )
    monkeypatch.setattr(
        example,
        "DrugRecommendationMIMIC3"
        if mimic_version == 3
        else "DrugRecommendationMIMIC4",
        Task,
    )
    monkeypatch.setattr(example, "SafeDrug", Backbone)
    monkeypatch.setattr(example, "Trainer", Trainer)
    monkeypatch.setattr(example, "get_dataloader", dataloader)
    monkeypatch.setattr(
        example, "load_reference_ndc_atc3", lambda *args: {"ndc": "A10A"}
    )
    monkeypatch.setattr(example, "ATC", Terminology)
    monkeypatch.setattr(example, "ICD9CM", Terminology)
    monkeypatch.setattr(example, "ICD9PROC", Terminology)
    monkeypatch.setattr("urllib.request.urlopen", forbid_network)
    path = tmp_path / (
        "PRESCRIPTIONS.csv.gz" if mimic_version == 3 else "hosp/prescriptions.csv"
    )
    if mimic_version == 4 and compressed:
        path = path.with_suffix(".csv.gz")
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if compressed else open
    with opener(path, "wt") as stream:
        stream.write("ndc\nndc\nunknown\n")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "giantmed_mimic3.py",
            "--root",
            str(tmp_path),
            "--ndc-rxcui",
            "unused",
            "--ndc-atc",
            "unused",
            "--demo-refinement",
        ],
    )
    example.main(mimic_version=mimic_version)
    assert constructed == [("dataset", mimic_version), ("task", mimic_version)]
    out = capsys.readouterr().out
    assert "Reference label coverage: 1/2" in out
    assert "Using a fake LLM" in out
    assert "'complete': 1" in out
    assert "accepted 2/2 boundary scores; changed 2" in out
    assert "SafeDrug" in out and "GiantMed" in out


@pytest.mark.parametrize("as_module", [True, False])
def test_mimic4_entrypoint_supports_module_and_script(monkeypatch, as_module):
    calls = []
    monkeypatch.setattr(example, "main", lambda **kwargs: calls.append(kwargs))
    if as_module:
        runpy.run_module(
            "examples.drug_recommendation.giantmed_mimic4", run_name="__main__"
        )
    else:
        monkeypatch.setitem(sys.modules, "giantmed_mimic3", example)
        runpy.run_path(
            str(Path(example.__file__).with_name("giantmed_mimic4.py")),
            run_name="__main__",
        )
    assert calls == [{"mimic_version": 4}]
