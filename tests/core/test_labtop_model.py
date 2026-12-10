"""LabTOP model: GPT-2 decoder trained on collated LabTOP rows.

Covers the training step of the port: instantiation, forward-pass shapes,
the lab-only next-token loss, gradients, greedy value generation and the
per-token entropy used as an uncertainty score. Inputs are real collated rows
of the invented HiRID patient, on a tiny model.
"""

from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from pyhealth.models import LabTOP
from pyhealth.tasks.labtop import END, LabTOPHiRIDProcessor, collate_labtop
from tests.core.labtop_test_utils import (
    build_tokenizer,
    make_patient,
    write_variable_reference,
)


@pytest.fixture
def processor(labtop_tmp_path):
    tokenizer = build_tokenizer(labtop_tmp_path)
    reference = write_variable_reference(labtop_tmp_path / "reference.csv")
    processor = LabTOPHiRIDProcessor(tokenizer, reference, max_seq_len=256)
    processor.fit([make_patient("1")])
    return processor


@pytest.fixture
def tokenizer(processor):
    """The tokenizer after the processor added LabTOP's special tokens."""
    return processor.tokenizer


@pytest.fixture
def row(processor):
    (row,) = processor.preprocess(make_patient("1"))
    return row


@pytest.fixture
def batch(row):
    short = {key: row[key][:24] for key in ("tokens", "types")}
    return collate_labtop([row, short])


def tiny_model(tokenizer, lab_only=True):
    torch.manual_seed(0)
    return LabTOP(tokenizer, 256, 16, 1, 2, dropout=0.0, lab_only=lab_only)


def test_model_wraps_a_gpt2_of_the_requested_size(tokenizer):
    config = tiny_model(tokenizer).model.config
    assert (config.n_positions, config.n_embd, config.n_layer, config.n_head) == (
        256,
        16,
        1,
        2,
    )
    assert config.vocab_size == len(tokenizer)
    assert config.pad_token_id == 0


def test_forward_returns_logits_for_every_position(tokenizer, batch):
    ids, _, _ = batch
    result = tiny_model(tokenizer)(*batch)
    assert result["logits"].shape == (*ids.shape, len(tokenizer))
    assert result["loss"].ndim == 0 and torch.isfinite(result["loss"])


@pytest.mark.parametrize("lab_only", [True, False])
def test_loss_is_shifted_cross_entropy_on_supervised_tokens(
    tokenizer, batch, lab_only
):
    ids, types, _ = batch
    result = tiny_model(tokenizer, lab_only)(*batch)

    # Token t+1 is predicted from position t; padding (id 0) is never a target.
    keep = ids[:, 1:].ne(0)
    if lab_only:
        keep &= types[:, 1:].bool()
    expected = F.cross_entropy(result["logits"][:, :-1][keep], ids[:, 1:][keep])
    torch.testing.assert_close(result["loss"], expected)


def test_backward_reaches_every_parameter(tokenizer, batch):
    model = tiny_model(tokenizer)
    model(*batch)["loss"].backward()
    assert [n for n, p in model.named_parameters() if p.grad is None] == []


def test_generation_is_greedy_and_stops_at_end_of_event(tokenizer, row):
    model = tiny_model(tokenizer)
    end = tokenizer.convert_tokens_to_ids(END)
    value = tokenizer.convert_tokens_to_ids(["7", ".", "2"])
    prompt = torch.tensor(row["tokens"][:20])

    def fake_generate(inputs, **kwargs):
        assert kwargs["do_sample"] is False
        assert kwargs["eos_token_id"] == end
        return torch.cat([inputs, torch.tensor([[*value, end]])], dim=1)

    with patch.object(model.model, "generate", side_effect=fake_generate):
        assert model.predict_value_tokens(prompt, end, 8) == value  # end removed

    # A real (untrained) model never exceeds the requested budget.
    assert len(model.predict_value_tokens(prompt, end, 3)) <= 3


def test_generation_entropies_match_independent_forward_passes(tokenizer, row):
    model = tiny_model(tokenizer).eval()
    end = tokenizer.convert_tokens_to_ids(END)
    prompt = row["tokens"][:20]

    with torch.no_grad():
        plain = model.predict_value_tokens(prompt, end, 3)
        ids, entropies = model.predict_value_tokens(
            prompt, end, 3, return_entropies=True
        )
        assert ids == plain
        assert len(ids) == len(entropies)
        for step, (token, entropy) in enumerate(zip(ids, entropies)):
            logits = model.model(torch.tensor([prompt + ids[:step]])).logits[0, -1]
            assert token == logits.argmax().item()  # greedy
            expected = torch.distributions.Categorical(logits=logits).entropy()
            assert entropy == pytest.approx(expected.item(), abs=1e-5)
