"""Random, CPU-only HFEHR GPT-2 checks without a checkpoint or vocabulary file."""

from datetime import datetime

import pytest
import torch
from transformers import GPT2Config, GPT2Model

from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.ehr_fm import HFEHRFoundationModel, HFEHRTokenizer

T = datetime(2020, 1, 1)
WINDOWS = [(str(i), str(i), T) for i in range(20)]


def tiny():
    data = create_sample_dataset(
        [{"patient_id": str(i), "events": [], "label": i} for i in (0, 1)],
        input_schema={"events": "raw"},
        output_schema={"label": "binary"},
    )
    tok = HFEHRTokenizer([{"code": str(i), "type": "code"} for i in range(21)])
    cfg = GPT2Config(vocab_size=len(tok), n_positions=8, n_embd=8, n_head=2, n_layer=1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(95)
        return HFEHRFoundationModel(
            data, backbone=GPT2Model(cfg), tokenizer=tok, max_length=4
        ).eval()


def load(i):
    codes = ["20"] * (i % 7) + [str(i)]
    return {
        "patient_id": str(i),
        "window_id": str(i),
        "cutoff": T,
        "events": [(T, c, None, None) for c in codes],
    }


def view(model, loader=load, **kw):
    return FrozenReuse(model, WINDOWS, loader, lambda: b"synthetic", **kw)


def test_reuse():
    model = tiny()
    timelines = [model.tokenize(load(i)["events"]) for i in range(20)]
    tok = model.tokenizer
    for i, t in enumerate(timelines):
        assert (
            t.ids
            == ([tok.event_to_id("20")] * (i % 7) + [tok.event_to_id(str(i))])[-4:]
        )
    # Independent fixed-width left pad, including the most recent four tokens.
    ids = torch.full((20, 4), tok.pad_token_id, dtype=torch.long)
    for row, t in zip(ids, timelines, strict=True):
        row[-len(t.ids) :] = torch.tensor(t.ids)
    with torch.no_grad():
        ref = model.encoder(
            input_ids=ids,
            attention_mask=ids.ne(tok.pad_token_id).long(),
            position_ids=torch.arange(4).expand_as(ids),
        ).last_hidden_state[:, -1]
        single = torch.cat([model.encode([t]) for t in timelines])
    torch.testing.assert_close(single, ref, rtol=1e-5, atol=1e-6)
    calls = []
    reads = []

    def read(i):
        assert i in allowed
        reads.append(i)
        return load(i)

    def count(module, args, kwargs):
        calls.append(len(kwargs["input_ids"]))

    cache = view(model, read)
    seen = set()
    mapping = {p: [i] for i, (p, _, _) in enumerate(WINDOWS)}
    worst = (single - ref).abs().max().item()
    for seed, fraction, size in [
        (42, 0.25, 3),
        (42, 1.0, 7),
        (1337, 1.0, 4),
        (42, 0.25, 1),
    ]:
        split = LabelEfficiencySplit(seed=seed, fraction=fraction)
        selected = list(map(int, split.split_indices(mapping)[0]))
        allowed = set(selected)
        reads.clear()
        calls.clear()
        with model.encoder.register_forward_pre_hook(count, with_kwargs=True):
            batches = list(cache.training_batches(split, batch_size=size))
        assert reads == selected == [i for keys, _ in batches for i in keys]
        assert sum(calls) == len(allowed - seen)
        seen.update(allowed)
        assert len(cache._bank) == len(seen) and not model._memo
        for keys, z in batches:
            with torch.no_grad():
                direct = model.encode([timelines[i] for i in keys])
            for expected in (direct, ref[list(keys)]):
                torch.testing.assert_close(z, expected, rtol=1e-5, atol=1e-6)
                worst = max(worst, (z - expected).abs().max().item())
            assert not z.requires_grad
        print("selected", len(selected), "encoded", sum(calls), "max error", worst)


@pytest.mark.parametrize(
    "change",
    [
        "weight",
        "tokenizer",
        "train",
        "encoder_train",
        "grad",
        "disk",
        "memo",
        "other",
        "mode",
        "config",
    ],
)
def test_reject_changes(change):
    model = tiny()
    cache = view(model)
    split = LabelEfficiencySplit(seed=42, fraction=1.0)
    list(cache.training_batches(split))
    if change == "weight":
        with torch.no_grad():
            model.encoder.wte.weight[0, 0] += 1
    elif change == "tokenizer":
        model.tokenizer._codes["0"] = model.tokenizer._codes["1"]
    elif change == "train":
        model.train()
    elif change == "encoder_train":
        model.encoder.h[0].train()
    elif change == "grad":
        model.encoder.wte.weight.requires_grad_(True)
    elif change == "disk":
        model.cache_dir = "unused"
    elif change == "memo":
        model._memo["foreign"] = torch.zeros(8)
    elif change == "other":
        model._frozen[0] = torch.nn.Linear(8, 8).eval().requires_grad_(False)
        with pytest.raises(ValueError):
            view(model)
    elif change == "mode":
        model.fm_mode = "finetune"
    else:
        model.encoder.config.use_cache = False
    with pytest.raises(ValueError):
        next(cache.training_batches(split))


def test_tuple_output_counterexample():
    model = tiny()
    model.encoder.config.return_dict = False
    model.encoder.config.use_cache = True
    with pytest.raises(ValueError, match="named outputs"):
        view(model)


@pytest.mark.parametrize("flag", ["_takes_mask", "_takes_positions"])
def test_require_padding_inputs(flag):
    model = tiny()
    setattr(model, flag, False)
    with pytest.raises(ValueError, match="mask and positions"):
        view(model)


def test_zero_budget():
    model = tiny()
    cache = FrozenReuse(model, WINDOWS, load, lambda: b"synthetic", max_bytes=0)
    split = LabelEfficiencySplit(seed=42, fraction=0.25)
    for _ in range(2):
        assert list(cache.training_batches(split))
        assert not cache._bank and not model._memo
