"""Synthetic end-to-end checks for the paired GiantMed reproduction."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.reproductions.giantmed import run_giantmed_split
from pyhealth.reproductions.medication_metrics import paired_patient_bootstrap
from pyhealth.reproductions.predictions import (
    MedicationPredictions,
    load_prediction_cache,
    save_prediction_cache,
)


@pytest.fixture
def splits():
    samples = []
    for number, (patient, drug) in enumerate(
        (("p1", "A"), ("p2", "B"), ("p3", "A"), ("p4", "B"), ("p4", "A"))
    ):
        samples.append(
            {
                "patient_id": patient,
                "visit_id": f"v{number}",
                "conditions": [["diagnosis"]],
                "procedures": [["procedure"]],
                "drugs_hist": [[]],
                "drugs": [drug],
            }
        )
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={
            "conditions": "nested_sequence",
            "procedures": "nested_sequence",
            "drugs_hist": "nested_sequence",
        },
        output_schema={"drugs": "multilabel"},
        dataset_name="giantmed_reproduction_test",
    )
    return (
        dataset.subset([0, 1]),
        dataset.subset([2]),
        dataset.subset([3, 4]),
        samples[:2],
        samples[3:],
    )


class FakeModel(torch.nn.Module):
    def __init__(self, dataset, probs):
        super().__init__()
        self.dataset = dataset
        self.probs = torch.tensor(probs)
        self.ddi_adj_matrix = np.array([[0, 1], [1, 0]])

    def forward(self, **batch):
        return {"y_prob": self.probs[None, :], "y_true": batch["drugs"]}


def backbone(dataset):
    return FakeModel(dataset, [0.4, 0.6])


def baseline(dataset):
    return FakeModel(dataset, [0.8, 0.2])


def no_train(model, train, validation, **kwargs):
    assert {str(x) for x in train.patient_to_index}.isdisjoint(
        validation.patient_to_index
    )
    model.eval()
    return model


def fake_llm(prompt):
    assert "SECRET_TARGET" not in prompt
    candidates = json.loads(
        next(
            line.removeprefix("Candidates: ")
            for line in prompt.splitlines()
            if line.startswith("Candidates: ")
        )
    )
    return json.dumps({code: 0.8 for code in candidates})


def run(splits, **kwargs):
    train, val, test, raw_train, raw_test = splits
    return run_giantmed_split(
        train,
        val,
        test,
        raw_train=raw_train,
        raw_test=raw_test,
        generate=kwargs.pop("generate", fake_llm),
        run_kind="synthetic",
        seed=7,
        backbone_factory=backbone,
        baseline_factory=baseline,
        train_fn=no_train,
        bootstrap_replicates=25,
        **kwargs,
    )


def test_paired_pipeline_and_private_replay(splits, tmp_path):
    predictions, report = run(splits)
    assert report["split_patient_counts"] == [2, 1, 1]
    assert report["split_visit_counts"] == [2, 1, 2]
    assert report["refinement"]["statuses"] == {"complete": 2}
    assert report["refinement"]["changed_scores"] == 4
    assert set(report["scores"]) == {"safedrug", "giantmed", "gru"}
    assert report["scores"]["safedrug"] != report["scores"]["giantmed"]
    assert report["paper_comparable"] is False
    assert "patient_id" not in json.dumps(report)
    assert "p4" not in json.dumps(report)
    path = save_prediction_cache(tmp_path / "private" / "predictions.npz", predictions)
    replay = load_prediction_cache(path)
    assert np.array_equal(
        replay.probabilities["giantmed"], predictions.probabilities["giantmed"]
    )
    assert (
        paired_patient_bootstrap(replay, replicates=25, seed=7)
        == report["paired_patient_bootstrap_95pct"]
    )
    assert Path(path).exists()


def test_query_targets_are_not_sent_to_the_generator(splits):
    changed = list(splits)
    changed[4] = copy.deepcopy(changed[4])
    changed[4][0]["drugs"] = ["SECRET_TARGET"]
    before, _ = run(splits)
    after, _ = run(changed)
    assert np.array_equal(
        before.probabilities["giantmed"], after.probabilities["giantmed"]
    )


def test_evidence_filter_sees_training_neighbours_and_no_query_target(splits):
    calls = []

    def evidence(query, neighbour, drug):
        assert "drugs" not in query
        calls.append((neighbour["patient_id"], drug))
        return drug == "A"

    _, report = run(splits, evidence_filter=evidence)
    assert calls
    assert {patient for patient, _ in calls} <= {"p1", "p2"}
    assert report["configuration"]["medi_enabled"] is True


def test_patient_split_and_identity_mismatch_are_rejected(splits):
    train, val, test, raw_train, raw_test = splits
    with pytest.raises(ValueError, match="patient splits"):
        run((train, train, test, raw_train, raw_test))
    with pytest.raises(ValueError, match="identities"):
        run((train, val, test, raw_train, raw_test[:-1]))
    bad = copy.deepcopy(raw_test)
    bad.append(copy.deepcopy(bad[0]))
    with pytest.raises(ValueError, match="duplicate"):
        run((train, val, test, raw_train, bad))
    altered_val = copy.deepcopy(val)
    altered_val.input_processors["conditions"].code_vocab["different"] = 999
    with pytest.raises(ValueError, match="feature processor"):
        run((train, altered_val, test, raw_train, raw_test))


def test_full_mode_requires_fixed_vocabulary_and_evidence(splits):
    train, val, test, raw_train, raw_test = splits
    kwargs = {
        "raw_train": raw_train,
        "raw_test": raw_test,
        "generate": fake_llm,
        "run_kind": "full",
        "seed": 7,
        "backbone_factory": backbone,
        "baseline_factory": baseline,
        "train_fn": no_train,
    }
    with pytest.raises(ValueError, match="MEDI evidence"):
        run_giantmed_split(train, val, test, **kwargs)
    with pytest.raises(ValueError, match="fixed medication vocabulary"):
        run_giantmed_split(
            train,
            val,
            test,
            evidence_filter=lambda *args: True,
            token_counter=len,
            max_prompt_tokens=4096,
            **kwargs,
        )


def test_failed_llm_is_counted_and_retains_backbone(splits):
    def fail(_):
        raise RuntimeError("sensitive response text should not be logged")

    predictions, report = run(splits, generate=fail)
    assert report["refinement"]["statuses"] == {"error": 2}
    assert report["refinement"]["failed_visits"] == 2
    assert np.array_equal(
        predictions.probabilities["giantmed"], predictions.probabilities["safedrug"]
    )
    assert "sensitive" not in json.dumps(report)


def test_bootstrap_paired_contrast_and_zero_pairs():
    batch = MedicationPredictions(
        medication_codes=["A", "B"],
        ddi_medication_codes=["A", "B"],
        patient_ids=["p1", "p1", "p2"],
        visit_ids=["v1", "v2", "v3"],
        y_true=[[1, 0], [1, 0], [0, 1]],
        probabilities={
            "giantmed": [[0.8, 0.1], [0.8, 0.1], [0.1, 0.8]],
            "gru": [[0.1, 0.8], [0.1, 0.8], [0.8, 0.1]],
        },
        ddi_adj=[[0, 1], [1, 0]],
        seed=2,
    )
    result = paired_patient_bootstrap(batch, replicates=40, seed=2)
    assert result["jaccard"] == {"low": 1.0, "high": 1.0}
    assert result["ddi_rate"] == {"low": 0.0, "high": 0.0}
    assert result == paired_patient_bootstrap(batch, replicates=40, seed=2)
    with pytest.raises(ValueError):
        paired_patient_bootstrap(batch, replicates=1)


def test_replay_cli_exports_only_aggregate_results(splits, tmp_path):
    from examples.drug_recommendation.giantmed_reproduction import main

    predictions, original = run(splits)
    cache = save_prediction_cache(tmp_path / "private" / "predictions.npz", predictions)
    result_path = tmp_path / "result.json"
    main(
        [
            "--replay",
            str(cache),
            "--output",
            str(result_path),
            "--bootstrap-replicates",
            "25",
        ]
    )
    result = json.loads(result_path.read_text())
    assert result["source_run_kind"] == "synthetic"
    assert result["scores"] == original["scores"]
    assert (
        result["arm_patient_bootstrap_95pct"] == original["arm_patient_bootstrap_95pct"]
    )
    assert (
        result["safedrug_minus_gru_bootstrap_95pct"]
        == original["safedrug_minus_gru_bootstrap_95pct"]
    )
    assert result["paper_comparable"] is False
    assert "p4" not in result_path.read_text()
    with pytest.raises(FileExistsError):
        main(
            [
                "--replay",
                str(cache),
                "--output",
                str(result_path),
                "--bootstrap-replicates",
                "25",
            ]
        )


def test_full_mode_requires_local_model_and_medi(tmp_path):
    from examples.drug_recommendation.giantmed_reproduction import main

    with pytest.raises(SystemExit):
        main(
            [
                "--private-dir",
                str(tmp_path / "private"),
                "--output",
                str(tmp_path / "result.json"),
            ]
        )


def test_seed_summary_checks_provenance_and_does_not_claim_folds(splits):
    from examples.drug_recommendation.giantmed_reproduction import _summarize

    _, report = run(splits)
    report["run_kind"] = "demo"
    second = copy.deepcopy(report)
    second["seed"] = 8
    summary = _summarize([report, second])
    assert summary["seeds"] == [7, 8]
    assert summary["scores"]["giantmed"]["f1"]["std"] == 0
    assert summary["paper_comparable"] is False
    assert "folds" in summary["limitations"][0]
    with pytest.raises(ValueError, match="distinct"):
        _summarize([report, report])
    second["training"]["epochs"] += 1
    with pytest.raises(ValueError, match="configurations"):
        _summarize([report, second])


def test_study_protocol_matches_exported_paper_reference():
    import yaml

    from examples.drug_recommendation.giantmed_reproduction import PAPER

    root = Path(__file__).resolve().parents[2]
    path = root / "leaderboard/research/rq5/giantmed_mimic3_protocol.yaml"
    protocol = yaml.safe_load(path.read_text())
    assert protocol["paper"]["citation"] == PAPER["citation"]
    assert protocol["paper"]["reported"]["giantmed"] == PAPER["giantmed"]
    assert protocol["paper"]["reported"]["safedrug"] == PAPER["safedrug"]
    assert protocol["planned"]["threshold"] == 0.5
