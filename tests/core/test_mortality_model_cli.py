"""Regression tests for the mortality pipeline's tokenizer and split APIs."""

import sys

import pytest
from transformers import AutoTokenizer, BertTokenizerFast

import mortality_features
import mortality_model


def test_cli_passes_tokenizer_and_pyhealth_subsets(monkeypatch, tmp_path):
    class ReachedTraining(Exception):
        pass

    tokenizer = object()
    samples = [{"visit_id": "synthetic-stay"}]
    splits = (samples, [], [])

    def load_tokenizer(name, *, use_fast):
        assert name == "synthetic-tokenizer"
        assert use_fast
        return tokenizer

    def build_samples(data_dir, loaded_tokenizer):
        assert data_dir == tmp_path
        assert loaded_tokenizer is tokenizer
        return samples

    def make_datasets(input_samples, *, seed):
        assert input_samples is samples
        assert seed == 42
        return (object(), *splits)

    def run_experiment(train, validation, test, **options):
        assert (train, validation, test) == splits
        raise ReachedTraining

    monkeypatch.setattr(
        sys,
        "argv",
        ["mortality_model.py", str(tmp_path), "--tokenizer", "synthetic-tokenizer"],
    )
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", load_tokenizer)
    monkeypatch.setattr(mortality_model, "build_samples", build_samples)
    monkeypatch.setattr(mortality_model, "make_pyhealth_datasets", make_datasets)
    monkeypatch.setattr(mortality_model, "run_mortality_experiment", run_experiment)

    with pytest.raises(ReachedTraining):
        mortality_model.main()


def test_note_chunks_reserve_special_token_positions(tmp_path):
    vocabulary = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nearly\nlate\n"
    (tmp_path / "vocab.txt").write_text(vocabulary, encoding="utf-8")
    tokenizer = BertTokenizerFast.from_pretrained(tmp_path, local_files_only=True)

    note = "early " + "late " * 510
    chunks = list(mortality_features.note_token_chunks([note], tokenizer))
    early = tokenizer.convert_tokens_to_ids("early")
    late = tokenizer.convert_tokens_to_ids("late")
    assert chunks == [
        [tokenizer.cls_token_id, *([late] * 510), tokenizer.sep_token_id],
        [tokenizer.cls_token_id, early, tokenizer.sep_token_id],
    ]
