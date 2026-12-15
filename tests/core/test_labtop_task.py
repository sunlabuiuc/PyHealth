"""LabTOP task: HiRID Patient -> LabTOP training rows and test prompts.

Covers the two task steps of the port: ``preprocess`` (training and
validation sequences) and ``make_inference_dataset`` (held-out lab prompts),
plus the training collator. All patients come from ``labtop_test_utils``.
"""

import pytest
import torch

from pyhealth.tasks.labtop import (
    END,
    LabTOPHiRIDProcessor,
    collate_labtop,
    collate_labtop_prompts,
)
from tests.core.labtop_test_utils import (
    PATIENT_1_EVENTS,
    build_tokenizer,
    make_patient,
    write_variable_reference,
)


@pytest.fixture
def tokenizer(labtop_tmp_path):
    return build_tokenizer(labtop_tmp_path)


@pytest.fixture
def make_processor(labtop_tmp_path, tokenizer):
    reference = write_variable_reference(labtop_tmp_path / "reference.csv")

    def make(max_seq_len=512):
        return LabTOPHiRIDProcessor(tokenizer, reference, max_seq_len=max_seq_len)

    return make


def split_events(tokenizer, ids, types=None):
    """Split a token sequence at each end-of-event marker."""
    tokens = tokenizer.convert_ids_to_tokens(ids)
    types = types if types is not None else [0] * len(ids)
    events, current = [], []
    for token, kind in zip(tokens, types):
        current.append((token, kind))
        if token == END:
            events.append(current)
            current = []
    assert not current, "sequence must end with a complete event"
    return events


def expected_event(context, supervised):
    """Return (token, mask) pairs for one expected PATIENT_1_EVENTS entry."""
    return [(t, 0) for t in context.split()] + [(t, 1) for t in supervised.split()]


# ---------------------------------------------------------------- preprocess


def test_preprocess_serializes_events_like_labtop(tokenizer, make_processor):
    processor = make_processor()
    processor.fit([make_patient("1")])
    (row,) = processor.preprocess(make_patient("1"))

    events = split_events(tokenizer, row["tokens"])
    expected = [
        expected_event(context, supervised)
        for context, supervised in PATIENT_1_EVENTS
    ]
    assert [[t for t, _ in e] for e in events] == [[t for t, _ in e] for e in expected]
    assert row["patient_id"] == row["icu_id"] == "1"


def test_preprocess_supervises_only_lab_value_unit_and_end(tokenizer, make_processor):
    processor = make_processor()
    processor.fit([make_patient("1")])
    (row,) = processor.preprocess(make_patient("1"), lab_only=True)

    events = split_events(tokenizer, row["tokens"], row["types"])
    expected = [
        expected_event(context, supervised)
        for context, supervised in PATIENT_1_EVENTS
    ]
    assert events == expected


def test_short_stays_and_invalid_rows_are_excluded(tokenizer, make_processor):
    processor = make_processor()
    processor.fit([make_patient("1"), make_patient("3")])

    # Patient 2 stays three hours, below the six-hour minimum.
    assert processor.preprocess(make_patient("2")) == []

    # Patient 3 keeps only in-stay rows whose code is in the reference.
    (row,) = processor.preprocess(make_patient("3"))
    events = split_events(tokenizer, row["tokens"])
    stamps = [" ".join(t for t, _ in e[:4]) for e in events]
    assert stamps == [
        "[DAY_1] [SUN] [23h] [00m]",  # sodium without a numeric result
        "[DAY_2] [MON] [06h] [00m]",
        "[DAY_2] [MON] [06h] [30m]",  # heparin
        "[DAY_2] [MON] [07h] [00m]",
    ]


def test_items_are_selected_from_fit_patients_only(tokenizer, make_processor):
    processor = make_processor()
    # Patient 3 has glucose and sodium but no potassium.
    processor.fit([make_patient("3")])
    (row,) = processor.preprocess(make_patient("1"))

    tokens = tokenizer.convert_ids_to_tokens(row["tokens"])
    assert "potassium" not in tokens
    assert {"glucose", "sodium", "heparin"} <= set(tokens)


def test_long_stay_is_cut_at_a_whole_event(tokenizer, make_processor):
    full = make_processor()
    full.fit([make_patient("1")])
    (complete,) = full.preprocess(make_patient("1"))

    short = make_processor(max_seq_len=60)
    short.fit([make_patient("1")])
    (row,) = short.preprocess(make_patient("1"))

    assert len(row["tokens"]) <= 60
    assert row["tokens"] == complete["tokens"][: len(row["tokens"])]
    assert tokenizer.convert_ids_to_tokens(row["tokens"][-1]) == END



# ----------------------------------------------------------------- collate


def test_collate_pads_and_shuffles_only_within_time_bins(tokenizer, make_processor):
    processor = make_processor()
    processor.fit([make_patient("1")])
    (row,) = processor.preprocess(make_patient("1"), lab_only=True)
    short = {key: row[key][:24] for key in ("tokens", "types")}

    torch.manual_seed(0)
    ids, types, positions = processor.collate_train([row, short])

    length = len(row["tokens"])
    assert ids.shape == types.shape == positions.shape == (2, length)
    assert ids[1, 24:].eq(0).all() and types[1, 24:].eq(0).all()
    assert positions[0].tolist() == list(range(length))

    def bins(ids_, types_):
        events = split_events(tokenizer, ids_, types_)
        grouped = {}
        for event in events:
            stamp = tuple(t for t, _ in event[:4])
            grouped.setdefault(stamp, []).append(event)
        return list(grouped), {k: sorted(v) for k, v in grouped.items()}

    original_order, original = bins(row["tokens"], row["types"])
    shuffled_order, shuffled = bins(ids[0].tolist(), types[0].tolist())
    # Bins keep their order; events (with their masks) only move inside a bin.
    assert shuffled_order == original_order
    assert shuffled == original


def test_collate_labtop_right_pads_rows():
    rows = [{"tokens": [5, 6, 7], "types": [0, 1, 1]}, {"tokens": [8], "types": [1]}]
    ids, types, positions = collate_labtop(rows)
    assert ids.tolist() == [[5, 6, 7], [8, 0, 0]]
    assert types.tolist() == [[0, 1, 1], [1, 0, 0]]
    assert positions.tolist() == [[0, 1, 2], [0, 0, 0]]


# ----------------------------------------------------------- test prompts


@pytest.fixture
def prompts(make_processor):
    processor = make_processor()
    processor.fit([make_patient("1")])
    (row,) = processor.preprocess(make_patient("1"))
    return row, list(processor.make_inference_dataset(make_patient("1")))


def test_prompts_target_numeric_labs_with_history(prompts):
    _, rows = prompts
    # The first time bin has no history, so its three labs are not targets.
    # The heparin dose is context, never a target.
    assert [(r["item"].split(" [")[0], r["lab_value"]) for r in rows] == [
        ("glucose", 6.8),
        ("glucose", 8.1),
        ("sodium", 139.0),
        ("potassium", 3.9),
    ]
    assert all(r["unit"] == "mmol/l" for r in rows)


def test_prompts_use_only_whole_earlier_time_bins(tokenizer, prompts):
    row, rows = prompts
    events = split_events(tokenizer, row["tokens"])
    lengths = [len(e) for e in events]
    starts = [sum(lengths[:i]) for i in range(len(lengths) + 1)]

    # Day-2 sodium shares its bin with day-2 glucose (event 5), which is
    # excluded: the prompt is exactly the first five events.
    sodium = rows[2]
    assert sodium["prompt_tokens"] == row["tokens"][: starts[5]]
    # The target event itself is the sixth event of the training sequence.
    assert sodium["lab_tokens"] == row["tokens"][starts[6] : starts[7]]

    prefix, labels, _, _ = collate_labtop_prompts([sodium])
    prefix_tokens = tokenizer.convert_ids_to_tokens(prefix[0].tolist())
    item = tokenizer.tokenize("sodium [moles/volume] in blood")
    assert prefix_tokens[-len(item) :] == item
    # The answer (value, unit, end marker) is a label, never model input.
    assert tokenizer.convert_ids_to_tokens(labels[0].tolist()) == tokenizer.tokenize(
        f"139.0 mmol/l {END}"
    )


def test_prompts_carry_last_value_and_history_mean(tokenizer, prompts):
    row, rows = prompts
    lengths = [len(e) for e in split_events(tokenizer, row["tokens"])]
    starts = [sum(lengths[:i]) for i in range(len(lengths) + 1)]

    def event(i):
        return row["tokens"][starts[i] : starts[i + 1]]

    # Last value: the previous same-item event without its end marker.
    # History mean: the running mean of earlier values, rounded to 2 places.
    previous = [0, 4, 1, 2]  # glucose, glucose, sodium, potassium
    assert [r["previous_value_tokens"] for r in rows] == [
        event(i)[:-1] for i in previous
    ]
    assert [r["mean_previous_values"] for r in rows] == [7.2, 7.0, 141.0, 4.1]


def test_prompt_context_is_trimmed_to_recent_whole_events(tokenizer, make_processor):
    processor = make_processor(max_seq_len=64)
    processor.fit([make_patient("1")])
    rows = list(processor.make_inference_dataset(make_patient("1")))

    assert rows
    budget = min(50, 64 // 4)  # generation space reserved after the prompt
    for r in rows:
        prefix = r["prompt_tokens"] + r["lab_tokens"][: r["value_start"]]
        assert len(prefix) + budget <= 64
        first = tokenizer.convert_ids_to_tokens(r["prompt_tokens"][0])
        assert first.startswith("[DAY_")
        split_events(tokenizer, r["prompt_tokens"])  # only complete events
