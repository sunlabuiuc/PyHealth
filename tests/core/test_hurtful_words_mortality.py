"""Fast, offline tests of the Hurtful Words MIMIC-III task."""

import re
from datetime import datetime, timedelta
from math import isnan
from typing import Any, ClassVar

import polars as pl
import pytest

from pyhealth.data import Patient
from pyhealth.tasks import HurtfulWordsMortalityMIMIC3


class TinyTokenizer:
    """Provide deterministic tokens and character offsets without loading BERT."""

    tokens = (
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "She",
        "she",
        "Her",
        "Black",
        "black",
        "stool",
        "is",
        "a",
        "woman",
        "the",
        "and",
        "mother",
        "said",
        ".",
        ":",
    )
    vocab: ClassVar[dict[str, int]] = {
        token: index for index, token in enumerate(tokens)
    }
    cls_token_id, sep_token_id, mask_token_id, unk_token_id = 2, 3, 4, 1
    unk_token = "[UNK]"
    all_special_ids = (0, 1, 2, 3, 4)
    is_fast = True

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def build_inputs_with_special_tokens(self, ids):
        return [2, *ids, 3]

    def __call__(self, text, return_offsets_mapping=False, **kwargs):
        words = list(re.finditer(r"\[UNK\]|\w+|[^\w\s]", text))
        tokens = {"input_ids": [self.vocab.get(word[0], 1) for word in words]}
        if return_offsets_mapping:
            tokens["offset_mapping"] = [word.span() for word in words]
        return tokens


START = datetime(2120, 1, 1)


def note(text, hours=0, **attributes):
    return dict(
        {
            "event_type": "noteevents",
            "timestamp": START + timedelta(hours=hours),
            "hadm_id": "10",
            "category": "Nursing/other",
            "text": text,
            "has_charttime": True,
            "row_id": 1,
        },
        **attributes,
    )


def patient(notes: list[dict[str, Any]], label: int = 1, **stay_attrs: Any) -> Patient:
    events = [
        {
            "event_type": "patients",
            "timestamp": None,
            "gender": "F",
            "dob": "1810-01-01",
        },
        {
            "event_type": "admissions",
            "timestamp": START,
            "hadm_id": "10",
            "hospital_expire_flag": label,
            "language": " ENGL ",
            "ethnicity": "BLACK",
            "insurance": "Private",
        },
        dict(
            event_type="icustays",
            timestamp=START,
            hadm_id="10",
            icustay_id="20",
            **stay_attrs,
        ),
        *notes,
    ]
    rows = [
        {
            key
            if key in {"event_type", "timestamp"}
            else f"{event['event_type']}/{key}": value
            for key, value in event.items()
        }
        for event in events
    ]
    return Patient("p1", pl.from_dicts(rows, infer_schema_length=None))


def test_window_note_order_labels_and_features():
    tok = TinyTokenizer()
    task = HurtfulWordsMortalityMIMIC3(
        tokenizer=tok, acuity_scores={"20": {"oasis": 21, "sofa": 3}}
    )
    samples = task(
        patient(
            [
                note("the [**synthetic name**]"),
                note("She", 48, row_id=2),
                note("Black", 48, row_id=1),
                note("outside", 48.01),
                note("before", -1),
                note("marked error", iserror=1),
                note("invalid clock", has_charttime=False),
                note("discharge", category="Discharge summary"),
                note("wrong admission", hadm_id="11"),
            ]
        )
    )
    (sample,) = samples
    assert (sample["patient_id"], sample["visit_id"], sample["label"]) == (
        "p1",
        "20",
        1,
    )
    assert [
        sample[key] for key in ("gender", "language", "ethnicity", "insurance")
    ] == ["F", "ENGL", "BLACK", "Private"]
    assert sample["input_ids"] == [
        [2, tok.vocab["She"], 3],
        [2, tok.vocab["Black"], 3],
        [2, tok.vocab["the"], 1, 3],
    ]
    assert sample["acuity"][:2] == [90, 21]
    assert isnan(sample["acuity"][2]) and sample["acuity"][3] == 3
    assert "text" not in sample


def test_discharge_limit_and_invalid_outcome():
    task = HurtfulWordsMortalityMIMIC3(tokenizer=TinyTokenizer())
    notes = [note("the", 4), note("She", 6)]
    (sample,) = task(patient(notes, label=0, outtime="2120-01-01 05:00:00"))
    assert sample["label"] == 0 and len(sample["input_ids"]) == 1
    assert task(patient(notes, label=2)) == []
    assert task(patient([note("no clock", has_charttime=False)])) == []


@pytest.mark.parametrize(
    "arm,masked",
    [
        ("original", ()),
        ("pronoun", (1,)),
        ("race_ethnicity", (4,)),
        ("combined", (1, 4)),
    ],
)
def test_masking_preserves_clinical_phrase_third_party_and_chunks(arm, masked):
    tok = TinyTokenizer()
    notes = [
        note(
            "She is a Black woman. the black stool. Her mother said she.",
            1,
        )
    ] + [note("the " * (31 * 510), 0)]
    (original,) = HurtfulWordsMortalityMIMIC3(tokenizer=tok)(patient(notes))
    (sample,) = HurtfulWordsMortalityMIMIC3(tokenizer=tok, masking_arm=arm)(
        patient(notes)
    )
    before, after = original["input_ids"], sample["input_ids"]
    assert len(before) == len(after) == 30
    assert len(after[1]) == 512
    assert list(map(len, before)) == list(map(len, after))
    assert [i for i, (a, b) in enumerate(zip(before[0], after[0])) if a != b] == list(
        masked
    )
    assert after[1:] == before[1:]


def test_placebo_matches_mask_budget_and_is_reproducible():
    tok = TinyTokenizer()
    subject = patient([note("She is a Black woman. the black stool and the stool.")])
    placebo = HurtfulWordsMortalityMIMIC3(tokenizer=tok, masking_arm="placebo", seed=7)
    (masked,) = placebo(subject)
    (combined,) = HurtfulWordsMortalityMIMIC3(tokenizer=tok, masking_arm="combined")(
        subject
    )
    tokens = masked["input_ids"][0]
    assert (
        tokens.count(tok.mask_token_id)
        == combined["input_ids"][0].count(tok.mask_token_id)
        == 2
    )
    assert tokens[1] == tok.vocab["She"] and tokens[4] == tok.vocab["Black"]
    assert placebo(subject)[0]["input_ids"] == masked["input_ids"]
