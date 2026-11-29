"""Synthetic end-to-end tests for TCGA classification examples."""

import json
import sys

import torch

from examples import (
    tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier
    as finetuning_example,
)
from examples import (
    tcga_rna_seq_tcga_cancer_classification_mlp as mlp_example,
)


def test_finetuning_pipeline(monkeypatch, tmp_path):
    """Verify synthetic training and saved experiment artifacts."""
    output = tmp_path / "results"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--mode", "last_block",
            "--epochs", "1",
            "--seed", "42",
            "--output", str(output),
        ],
    )

    previous_threads = torch.get_num_threads()

    try:
        finetuning_example.main()
    finally:
        torch.set_num_threads(previous_threads)

    assert (output / "metrics.json").is_file()
    assert (output / "best.pt").is_file()
    assert (output / "splits.csv").is_file()

    metrics = json.loads(
        (output / "metrics.json").read_text()
    )

    assert metrics["synthetic"] is True
    assert metrics["epochs"] == 1
    assert len(metrics["history"]) == 1

    assert metrics["split_sizes"] == {
        "train": 28,
        "val": 4,
        "test": 8,
    }

    for metric in ("accuracy", "f1_macro", "f1_weighted"):
        assert 0.0 <= metrics["test"][metric] <= 1.0


def test_mlp_svm_pipeline(monkeypatch, capsys):
    """Verify synthetic MLP and SVM training and evaluation."""
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "example",
            "--epochs", "1",
            "--batch-size", "32",
            "--seed", "42",
        ],
    )

    previous_threads = torch.get_num_threads()

    try:
        torch.set_num_threads(1)
        mlp_example.main()
    finally:
        torch.set_num_threads(previous_threads)

    output = capsys.readouterr().out

    assert "Test results:" in output
    assert "SVM baseline results:" in output
    assert "accuracy:" in output
    assert "f1_macro:" in output
    assert "f1_weighted:" in output
