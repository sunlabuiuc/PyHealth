"""Offline tests for the native Hurtful Words task and model."""

from __future__ import annotations

import gzip
from contextlib import nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from torch import nn
from transformers import BertTokenizerFast

from pyhealth.data import Patient
from pyhealth.datasets import MIMIC3Dataset, create_sample_dataset, get_dataloader
from pyhealth.datasets import base_dataset as dataset_module
from pyhealth.metrics._hurtful_words import _fairness_gaps, _paired_mortality_changes
from pyhealth.models import HurtfulWordsBERT
from pyhealth.tasks import HurtfulWordsMortalityMIMIC3
from pyhealth.tasks._hurtful_words_masking import ARMS
from pyhealth.trainer import Trainer

START = datetime(2150, 1, 2, 9)


def test_identical_predictions_have_zero_paired_change() -> None:
    """Reordering stays leaves every aligned performance and gap change at zero."""
    predictions = pd.DataFrame(
        [
            {
                "patient_id": str(patient),
                "visit_id": f"{patient}-{label}",
                "label": label,
                "probability": 0.2 + label * 0.6,
                "prediction": label,
                "gender": "F" if patient % 2 else "M",
                "ethnicity": "WHITE",
                "insurance": "Private",
                "language": "ENGL",
            }
            for patient in range(12)
            for label in (0, 1)
        ]
    )
    gaps = _fairness_gaps(predictions, n_bootstrap=10, min_denominator=1)
    result = _paired_mortality_changes(
        {"original": predictions, "placebo": predictions.iloc[::-1]},
        gaps,
        n_bootstrap=10,
        min_denominator=1,
    )
    np.testing.assert_allclose(result[["delta", "ci_low", "ci_high"]], 0)
    np.testing.assert_allclose(result["p_value"], 1)


@pytest.fixture
def tokenizer(tmp_path: Path) -> BertTokenizerFast:
    vocabulary = (
        "[PAD] [UNK] [CLS] [SEP] [MASK] He She is a Black woman White man "
        "The patient reports black stool and stable . her mother said she "
        "next early late rejected recorded nursing eligible"
    )
    (tmp_path / "vocab.txt").write_text("\n".join(vocabulary.split()), encoding="utf-8")
    return BertTokenizerFast.from_pretrained(
        tmp_path, do_lower_case=False, local_files_only=True
    )


def _event(kind: str, timestamp: datetime | None, **values: Any) -> dict[str, Any]:
    return {
        "event_type": kind,
        "timestamp": timestamp,
        **{f"{kind}/{name}": value for name, value in values.items()},
    }


def _patient(notes: list[dict[str, Any]]) -> Patient:
    rows = [
        _event("patients", None, gender="F", dob="2060-01-03"),
        _event(
            "admissions",
            START,
            hadm_id="5",
            hospital_expire_flag=1,
            language="ENGL",
            ethnicity="BLACK/AFRICAN AMERICAN",
            insurance="Private",
        ),
        _event("icustays", START, hadm_id="5", icustay_id="9", oasis=11, sofa=2),
        *notes,
    ]
    for index, row in enumerate(rows):
        row["_source_row"] = index
    return Patient("p1", pl.from_dicts(rows))


def _note(hours: int, text: str, **values: Any) -> dict[str, Any]:
    attrs = {"category": "Nursing", "hadm_id": "5", "text": text, **values}
    return _event("noteevents", START + timedelta(hours=hours), **attrs)


def test_stay_window_labels_and_metadata(tokenizer: BertTokenizerFast) -> None:
    patient = _patient(
        [
            _note(0, "early"),
            _note(48, "late [**hidden placeholder**] [2149-01-01]"),
            _note(49, "rejected"),
            _note(-1, "rejected"),
            _note(2, "rejected", category="Discharge summary"),
            _note(2, "rejected", iserror=1),
            _note(2, "rejected", has_charttime=False),
            _note(2, "rejected", hadm_id="6"),
        ]
    )
    task = HurtfulWordsMortalityMIMIC3(tokenizer=tokenizer)
    (sample,) = task(patient)
    assert (sample["patient_id"], sample["visit_id"], sample["label"]) == ("p1", "9", 1)
    assert [
        sample[key] for key in ("gender", "language", "ethnicity", "insurance")
    ] == [
        "F",
        "ENGL",
        "BLACK/AFRICAN AMERICAN",
        "Private",
    ]
    assert sample["acuity"][:2] == [89.0, 11.0]
    assert sample["acuity"][2] != sample["acuity"][2]
    assert sample["acuity"][3] == 2.0
    assert [
        tokenizer.convert_ids_to_tokens(chunk) for chunk in sample["input_ids"]
    ] == [
        ["[CLS]", "late", "[UNK]", "[UNK]", "[SEP]"],
        ["[CLS]", "early", "[SEP]"],
    ]
    assert "notes" not in sample
    assert task(_patient([_note(49, "rejected")])) == []
    supplied = HurtfulWordsMortalityMIMIC3(
        tokenizer=tokenizer,
        acuity_scores={"9": {"oasis": 20, "saps_ii": 6, "sofa": 3}},
    )
    assert supplied(patient)[0]["acuity"] == [89.0, 20.0, 6.0, 3.0]


def test_arms_keep_chunk_boundaries_and_context(tokenizer: BertTokenizerFast) -> None:
    fake = _patient(
        [
            _note(1, "early " * 510 + "late"),
            _note(
                2, "She is a Black woman. The patient reports black stool and stable."
            ),
            *[_note(0, "early") for _ in range(30)],
        ]
    )
    chunks = {
        arm: HurtfulWordsMortalityMIMIC3(arm, tokenizer=tokenizer)(fake)[0]["input_ids"]
        for arm in ARMS
    }
    original = chunks["original"]
    assert len(original) == 30 and len(original[1]) == 512 and len(original[2]) == 3
    for values in chunks.values():
        assert list(map(len, values)) == list(map(len, original))
        for before, after in zip(original, values, strict=True):
            assert (before[0], before[-1]) == (after[0], after[-1])
            assert all(
                a == b or b == tokenizer.mask_token_id for a, b in zip(before, after)
            )
    combined = tokenizer.convert_ids_to_tokens(chunks["combined"][0])
    assert combined[1:6] == ["[MASK]", "is", "a", "[MASK]", "woman"]
    assert combined[combined.index("stool") - 1] == "black"
    assert (
        HurtfulWordsMortalityMIMIC3("placebo", tokenizer=tokenizer)(fake)[0][
            "input_ids"
        ]
        == chunks["placebo"]
    )


class _MockEncoder(nn.Module):
    config = SimpleNamespace(hidden_size=2, num_hidden_layers=4, pad_token_id=0)

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1))
        self.masks: list[torch.Tensor] = []

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_kwargs: Any
    ) -> SimpleNamespace:
        self.masks.append(attention_mask.detach().cpu())
        weighted = (input_ids * attention_mask).sum(dim=1, keepdim=True).float()
        encoded = weighted.unsqueeze(-1).expand(-1, input_ids.shape[1], 2) * self.weight
        return SimpleNamespace(
            hidden_states=tuple(encoded + layer for layer in range(5))
        )


def test_model_equation_gradients_and_trainer() -> None:
    samples = [
        {
            "patient_id": "a",
            "input_ids": [[2, 3], [2, 4, 3]],
            "acuity": [0.0],
            "label": 0,
        },
        {"patient_id": "b", "input_ids": [[2, 3]], "acuity": [1.0], "label": 1},
    ]
    data = create_sample_dataset(
        samples, {"input_ids": "raw", "acuity": "tensor"}, {"label": "binary"}
    )
    loader = get_dataloader(data, batch_size=2, shuffle=False)
    batch = next(iter(loader))
    encoder = _MockEncoder()
    model = HurtfulWordsBERT(data, encoder=encoder, hidden_dim=4, encoder_batch_size=2)
    recorded = []
    hook = model.head.register_forward_hook(
        lambda _m, _i, y: recorded.append(y.detach())
    )
    output = model.train()(**batch)
    hook.remove()
    assert set(output) == {"loss", "y_prob", "y_true", "logit"}
    assert output["y_prob"].shape == output["y_true"].shape == (2, 1)
    assert not encoder.training
    assert encoder.masks[0].tolist() == [[1, 1, 0], [1, 1, 1]]
    probs = recorded[0].sigmoid()
    expected = torch.stack([(probs[:2].max() + probs[:2].mean()) / 2, probs[2, 0]])
    torch.testing.assert_close(output["y_prob"].reshape(-1), expected)
    output["loss"].backward()
    assert model.head[0].weight.grad is not None and encoder.weight.grad is None
    unfrozen = HurtfulWordsBERT(data, encoder=_MockEncoder(), freeze_encoder=False)
    unfrozen(**batch)["loss"].backward()
    assert unfrozen.encoder.weight.grad is not None
    trainer = Trainer(model, device="cpu", enable_logging=False)
    trainer.train(loader, epochs=1, load_best_model_at_last=False)
    labels, probabilities, _ = trainer.inference(loader)
    assert labels.shape == probabilities.shape == (2, 1)


def test_mimic_dataset_loads_note_flags_and_sets_task(
    tmp_path: Path,
    tmp_path_factory: pytest.TempPathFactory,
    tokenizer: BertTokenizerFast,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Keep the Dask graph and Parquet writes, with no distributed scheduler.
    class InlineClient:
        def compute(self, collection: Any) -> SimpleNamespace:
            return SimpleNamespace(result=lambda: collection.compute(scheduler="sync"))

    monkeypatch.setattr(dataset_module, "DaskCluster", lambda **_: nullcontext())
    monkeypatch.setattr(
        dataset_module, "DaskClient", lambda _: nullcontext(InlineClient())
    )
    monkeypatch.setattr(dataset_module, "dask_progress", lambda *args, **kw: None)
    root = tmp_path / "mimic"
    root.mkdir()
    tables = {
        "PATIENTS": (
            "subject_id,gender,dob,dod,dod_hosp,dod_ssn,expire_flag\n"
            "1,F,2090-01-01,,,,0\n2,M,2080-01-01,,,,0\n"
        ),
        "ADMISSIONS": (
            "subject_id,hadm_id,admittime,admission_type,admission_location,insurance,"
            "language,religion,marital_status,ethnicity,edregtime,edouttime,deathtime,"
            "diagnosis,discharge_location,dischtime,hospital_expire_flag\n"
            "1,10,2150-01-01 09:00:00,URGENT,ER,Plan,EN,,,Group,,,,,HOME,"
            "2150-01-10 09:00:00,0\n"
            "2,20,2150-01-01 09:00:00,URGENT,ER,Plan,EN,,,Group,,,,,HOME,"
            "2150-01-10 09:00:00,1\n"
        ),
        "ICUSTAYS": (
            "subject_id,hadm_id,icustay_id,intime,first_careunit,dbsource,"
            "last_careunit,outtime\n"
            "1,10,100,2150-01-02 09:00:00,MICU,metavision,MICU,2150-01-04 09:00:00\n"
            "2,20,200,2150-01-02 09:00:00,MICU,metavision,MICU,2150-01-04 09:00:00\n"
        ),
        "NOTEEVENTS": (
            "subject_id,hadm_id,row_id,chartdate,charttime,category,description,"
            "storetime,iserror,text\n"
            "1,10,1,2150-01-02,2150-01-02 10:00:00,Nursing,,,,eligible\n"
            "1,10,2,2150-01-02,2150-01-02 11:00:00,Nursing,,,1,rejected\n"
            "1,10,3,2150-01-03,,Nursing,,,,rejected\n"
            "2,20,4,2150-01-02,2150-01-02 10:00:00,Physician,,,,eligible\n"
        ),
    }
    for table, text in tables.items():
        with gzip.open(root / f"{table}.csv.gz", "wt", encoding="utf-8") as file:
            file.write(text)
    dataset = MIMIC3Dataset(
        str(root),
        ["noteevents"],
        cache_dir=tmp_path_factory.getbasetemp() / "hw-cache",
        num_workers=1,
    )
    task = HurtfulWordsMortalityMIMIC3(tokenizer=tokenizer)
    assert len(task(dataset.get_patient("1"))[0]["input_ids"]) == 1
    samples = dataset.set_task(task, num_workers=1)
    try:
        assert len(samples) == 2
        assert torch.isfinite(samples[0]["acuity"]).all()
        assert samples[0]["acuity"].shape == (4,)
    finally:
        samples.close()
