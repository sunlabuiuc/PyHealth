# Zhaojie Chai (ZhaojieC)
"""Check example model selection with synthetic schemas and random weights."""

import pytest
from transformers import BertModel

from examples import demo_cross_seed_cache, trained_cache
from pyhealth.models.clmbr import CLMBR, CLMBRTransformer
from pyhealth.models.ehr_fm import HFEHRFoundationModel

FACTORIES = [
    (demo_cross_seed_cache, ()),
    (trained_cache, ("frozen",)),
    (trained_cache, ("finetune",)),
]


@pytest.mark.parametrize("module,args", FACTORIES)
@pytest.mark.parametrize("kind", ["GPT", "HFEHR_GPT", "HFEHR_BRET", "", None])
def test_bad_kind_before_construction(monkeypatch, module, args, kind):
    def unexpected(*args, **kwargs):
        pytest.fail("Invalid name reached construction")

    for name in ("create_sample_dataset", "CLMBR", "BertModel", "HFEHRFoundationModel"):
        monkeypatch.setattr(module, name, unexpected)
    with pytest.raises(ValueError, match="CLMBR or HFEHR_BERT"):
        module.model_for(kind, *args)


@pytest.mark.parametrize("module,args", FACTORIES)
@pytest.mark.parametrize(
    "kind,wrapper,encoder",
    [
        ("CLMBR", CLMBR, CLMBRTransformer),
        ("HFEHR_BERT", HFEHRFoundationModel, BertModel),
    ],
)
def test_supported_kind(module, args, kind, wrapper, encoder):
    model = module.model_for(kind, *args)
    assert isinstance(model, wrapper)
    assert isinstance(model.encoder, encoder)
    assert model.fm_mode == (args[0] if args else "frozen")
