"""Offline synthetic tests; no pretrained weights, real patients or network."""

import pytest
import torch
from torch.nn import functional as F

from examples.tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier import (
    TinyEncoder,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.bulk_rna_bert_classifier import BulkRNABertClassifier


@pytest.fixture
def dataset():
    return create_sample_dataset(
        samples=[{"patient_id": "p1", "input_ids": [0] * 12, "cancer_type": "A"},
                 {"patient_id": "p2", "input_ids": [1] * 12, "cancer_type": "B"}],
        input_schema={"input_ids": "tensor"},
        output_schema={"cancer_type": ("multiclass", {"labels": ["A", "B"]})},
    )


def test_last_block_gradients(dataset):
    model = BulkRNABertClassifier(dataset, encoder=TinyEncoder())
    out = model(input_ids=torch.ones(2, 12, dtype=torch.long),
                cancer_type=torch.tensor([0, 1]))
    assert out["logit"].shape == (2, 2)
    torch.testing.assert_close(out["y_prob"].sum(-1), torch.ones(2))
    assert torch.isfinite(out["loss"])
    out["loss"].backward()
    for name, parameter in model.encoder.named_parameters():
        trainable = name.startswith("transformer_layers.3.")
        assert parameter.requires_grad == trainable
        assert (parameter.grad is not None) == trainable
    assert all(p.grad is not None for p in model.head.parameters())
    assert not model.encoder.transformer_layers[0].training
    assert model.encoder.transformer_layers[3].training


def test_full_and_frozen_modes(dataset):
    for mode in ("full", "frozen"):
        model = BulkRNABertClassifier(dataset, finetune_mode=mode,
                                      encoder=TinyEncoder())
        for name, p in model.encoder.named_parameters():
            assert p.requires_grad == (mode == "full" and not name.startswith("lm_head"))


def test_sdpa_equivalence(dataset):
    model = BulkRNABertClassifier(dataset, encoder=TinyEncoder())
    attention = model.encoder.transformer_layers[0].mha
    x = torch.randn(2, 5, 8)
    q, k, v = (p(x).reshape(2, 5, 2, 4).transpose(1, 2)
               for p in (attention.w_q, attention.w_k, attention.w_v))
    weights = F.softmax(q @ k.transpose(-1, -2) / (4 ** 0.5), dim=-1)
    expected = attention.output((weights @ v).transpose(1, 2).reshape(2, 5, 8))
    actual = attention(x, x, x)["embeddings"]
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_invalid_shape(dataset):
    model = BulkRNABertClassifier(dataset, encoder=TinyEncoder())
    with pytest.raises(ValueError, match="Expected"):
        model(input_ids=torch.ones(1, 11, dtype=torch.long))
