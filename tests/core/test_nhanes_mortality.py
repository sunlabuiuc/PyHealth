"""Tests for the NHANES60MonthMortality task and its NHANESDataset integration."""

from collections.abc import Sequence
from datetime import time
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.testing import assert_close

from pyhealth.data import Event, Patient
from pyhealth.datasets import NHANESDataset, SubjectSplit, get_dataloader
from pyhealth.datasets.nhanes import (
    ALIVE_AT_FOLLOW_UP,
    DECEASED,
    ELIGIBLE,
    FEMALE,
    INCOME_REFUSED,
    INELIGIBLE,
    INVALID_READING,
    MALE,
    MISSING_CATEGORY,
    UNCALIBRATED,
    ActivityMinute,
)
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.models import MotionAgeRiskModel
from pyhealth.tasks import NHANES60MonthMortality
from tests.core.dataset_test_utils import threaded_event_loading


@pytest.mark.parametrize(
    ("age", "eligibility", "mortality_status", "follow_up_months", "expected_label"),
    [
        pytest.param(18, ELIGIBLE, DECEASED, 60, 1, id="death at horizon"),
        pytest.param(18, ELIGIBLE, DECEASED, 61, 0, id="death after horizon"),
        pytest.param(18, ELIGIBLE, ALIVE_AT_FOLLOW_UP, 60, 0, id="alive at horizon"),
        pytest.param(
            18, ELIGIBLE, ALIVE_AT_FOLLOW_UP, 59, None, id="alive but follow up short"
        ),
        pytest.param(18, ELIGIBLE, DECEASED, None, None, id="missing follow up"),
        pytest.param(18, INELIGIBLE, DECEASED, 59, None, id="ineligible for linkage"),
        pytest.param(18, None, None, None, None, id="no mortality record"),
        pytest.param(
            17, ELIGIBLE, ALIVE_AT_FOLLOW_UP, 60, None, id="below minimum age"
        ),
        pytest.param(None, ELIGIBLE, ALIVE_AT_FOLLOW_UP, 60, None, id="missing age"),
    ],
)
def test_60_month_label(
    age: int | None,
    eligibility: int | None,
    mortality_status: int | None,
    follow_up_months: int | None,
    expected_label: int | None,
) -> None:
    event = Event(
        "participants",
        ridageyr=age,
        eligstat=eligibility,
        mortstat=mortality_status,
        permth_int=follow_up_months,
    )
    assert NHANES60MonthMortality.label(event) == expected_label


@pytest.mark.parametrize(
    ("recording_minutes", "spike_indices", "invalid_indices", "nonwear_indices"),
    [
        pytest.param(89, [], [], (), id="zero counts for 89 minutes"),
        pytest.param(90, [], [], range(90), id="zero counts for 90 minutes"),
        pytest.param(
            90, [30], [], range(90), id="spike after 30 minutes of zero counts"
        ),
        pytest.param(90, [29], [], (), id="spike after 29 minutes of zero counts"),
        pytest.param(92, [30, 61], [], range(92), id="spikes 31 minutes apart"),
        pytest.param(92, [30, 60], [], (), id="spikes 30 minutes apart"),
        pytest.param(100, [], [49], (), id="invalid minute interrupts zero counts"),
        pytest.param(
            200, [99, 100], [], range(101, 200), id="zero counts after adjacent spikes"
        ),
    ],
)
def test_choi_non_wear_positions(
    recording_minutes: int,
    spike_indices: list[int],
    invalid_indices: list[int],
    nonwear_indices: Sequence[int],
) -> None:
    counts = np.zeros(recording_minutes)
    counts[spike_indices] = 100  # Largest activity spike that can be part of non-wear
    valid = np.ones(recording_minutes, dtype=bool)
    valid[invalid_indices] = False
    mask = NHANES60MonthMortality.not_worn_mask(counts, valid)
    np.testing.assert_array_equal(np.flatnonzero(mask), nonwear_indices)


@pytest.mark.parametrize(
    "weight", [0.0, -1.0, float("nan"), float("inf"), "auto", True]
)
def test_invalid_positive_weight_raises_at_construction(weight) -> None:
    with pytest.raises(ValueError, match="pos_weight"):
        NHANES60MonthMortality(pos_weight=weight)


def test_intensity_normalization_uses_worn_training_epochs() -> None:
    task = NHANES60MonthMortality(seq_len=3, normalize_intensity=True)
    train = {
        "patient_id": "train",
        "intensity": [1.0, 900.0, 4.0],
        "wear_mask": [True, False, True],
    }
    held_out = {
        "patient_id": "held_out",
        "intensity": [100.0, 0.0, 50.0],
        "wear_mask": [True, False, True],
    }
    builder = SampleBuilder({"intensity": task.input_schema["intensity"]}, {})
    builder.fit([train, held_out], split=SubjectSplit((["train"], ["held_out"])))

    worn_intensity = torch.tensor(train["intensity"])[torch.tensor(train["wear_mask"])]
    std, mean = torch.std_mean(worn_intensity, correction=0)
    # The training scale applies to all held-out epochs, including masked ones.
    expected = (torch.tensor(held_out["intensity"]) - mean) / std
    actual = builder.input_processors["intensity"].process(held_out["intensity"])
    assert_close(actual, expected)


def test_baseline_numeric_preprocessing_uses_only_training_participants() -> None:
    task = NHANES60MonthMortality(features="routine")
    samples = [
        {"patient_id": "train-a", "baseline_numeric": [40, 20, 80, 110, 70]},
        {"patient_id": "train-b", "baseline_numeric": [60, 30, 100, 130, 90]},
        {"patient_id": "test", "baseline_numeric": [70, np.nan, 90, 120, 80]},
    ]
    builder = SampleBuilder(
        {"baseline_numeric": task.input_schema["baseline_numeric"]}, {}
    )
    builder.fit(samples, split=SubjectSplit((["train-a", "train-b"], ["test"])))
    processed = builder.input_processors["baseline_numeric"].process(
        samples[2]["baseline_numeric"]
    )
    assert_close(processed, torch.tensor([2.0, 0, 0, 0, 0, 0, 1, 0, 0, 0]))


def test_feature_modes_and_missing_routine_values() -> None:
    participant_age = 42
    event = Event(
        "participants",
        ridageyr=participant_age,
        riagendr=MALE,
        indhhinc=INCOME_REFUSED,
        bmxbmi=23,
        bmxwaist=None,
        bpxsy1=120,
        bpxsy2=122,
        bpxsy3=None,
        bpxsy4=124,
        bpxdi1=60,
        bpxdi2=64,
        bpxdi3=None,
        bpxdi4=68,
    )
    wearable = NHANES60MonthMortality()
    age = NHANES60MonthMortality(features="age")
    routine = NHANES60MonthMortality(features="routine")

    assert set(wearable.input_schema) == {"intensity", "hour", "day", "wear_mask"}
    assert wearable.baseline_features(event) == {}
    assert set(age.input_schema) == set(wearable.input_schema) | {"baseline_numeric"}
    assert age.baseline_features(event) == {"baseline_numeric": [participant_age]}
    assert set(routine.input_schema) == set(age.input_schema) | {"baseline_categorical"}

    features = routine.baseline_features(event)
    np.testing.assert_allclose(
        features["baseline_numeric"], [participant_age, 23, np.nan, 122, 64]
    )
    assert features["baseline_categorical"] == [MALE, MISSING_CATEGORY]


def test_window_stride_and_wear_filter(tmp_path: Path) -> None:
    participant_id = "100"
    path = tmp_path / "activity.parquet"
    # One reading per five-minute epoch, going from midnight on day 7 to day 1
    minutes = pd.DataFrame(
        [
            ActivityMinute.row(minute_number=1, day=7, t=time(23, 55), counts=20),
            ActivityMinute.row(
                minute_number=6,
                day=1,
                t=time(0, 0),
                counts=999,
                status=INVALID_READING,
            ),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=30),
            ActivityMinute.row(minute_number=16, day=1, t=time(0, 10), counts=40),
            ActivityMinute.row(minute_number=21, day=1, t=time(0, 15), counts=50),
        ]
    )
    minutes.to_parquet(path)
    frame = pl.DataFrame(
        {
            "event_type": ["participants"],
            "timestamp": [None],
            "participants/activity_file": [str(path)],
            "participants/ridageyr": [42],
            "participants/eligstat": [ELIGIBLE],
            "participants/mortstat": [DECEASED],
            "participants/permth_int": [60],
        }
    )

    # Three-epoch windows overlap by one epoch and allow one invalid epoch
    task = NHANES60MonthMortality(seq_len=3, stride=2, window_coverage=2 / 3)
    patient = Patient(participant_id, frame)
    samples = task(patient)
    assert samples == [
        {
            "patient_id": participant_id,
            "mortality_60m": 1,
            "window_start": 0,
            "intensity": [20, 0, 30],
            "hour": [23, 0, 0],
            "day": [6, 0, 0],
            "wear_mask": [True, False, True],
        },
        {
            "patient_id": participant_id,
            "mortality_60m": 1,
            "window_start": 2,
            "intensity": [30, 40, 50],
            "hour": [0, 0, 0],
            "day": [0, 0, 0],
            "wear_mask": [True, True, True],
        },
    ]

    death_after_horizon = frame.with_columns(
        pl.lit(61).alias("participants/permth_int")
    )
    assert task(Patient(participant_id, death_after_horizon)) == [
        dict(sample, mortality_60m=0) for sample in samples
    ]

    younger_participant = Patient(
        participant_id, frame.with_columns(pl.lit(17).alias("participants/ridageyr"))
    )
    lower_min_age = NHANES60MonthMortality(
        seq_len=3, stride=2, window_coverage=2 / 3, min_age=17
    )
    assert lower_min_age(younger_participant) == samples

    full_wear = NHANES60MonthMortality(seq_len=3, stride=2, window_coverage=1)
    assert full_wear(patient) == samples[1:]

    # The recording spans five epochs, one short of the requested window
    six_epoch_window = NHANES60MonthMortality(seq_len=6)
    assert six_epoch_window(patient) == []

    # The source still has five epochs, but all minutes are invalid
    minutes.assign(PAXSTAT=INVALID_READING).to_parquet(path)
    assert task(patient) == []


@threaded_event_loading()
@pytest.mark.parametrize("normalize", [False, True], ids=["raw", "train-fitted"])
def test_nhanes_to_typed_batches(tmp_path: Path, normalize: bool) -> None:
    cycle = tmp_path / "raw" / "2003-2004"
    cycle.mkdir(parents=True)
    mortality = tmp_path / "raw" / "mortality"
    mortality.mkdir()

    death_at_horizon = "100"
    test_survivor = "101"
    short_follow_up = "102"
    train_survivor = "103"
    test_death = "104"
    age_at_interview = 42

    (mortality / "NHANES_2003_2004_MORT_2019_PUBLIC.dat").write_text(
        NHANESDataset.mortality_row(
            int(death_at_horizon), status=DECEASED, follow_up_months=60
        )
        + NHANESDataset.mortality_row(
            int(test_survivor), status=ALIVE_AT_FOLLOW_UP, follow_up_months=70
        )
        + NHANESDataset.mortality_row(
            int(short_follow_up), status=ALIVE_AT_FOLLOW_UP, follow_up_months=59
        )
        + NHANESDataset.mortality_row(
            int(train_survivor), status=ALIVE_AT_FOLLOW_UP, follow_up_months=70
        )
        + NHANESDataset.mortality_row(
            int(test_death), status=DECEASED, follow_up_months=30
        )
    )
    pd.DataFrame(
        [
            {"SEQN": death_at_horizon, "RIDAGEYR": age_at_interview, "RIAGENDR": MALE},
            {"SEQN": test_survivor, "RIDAGEYR": 65, "RIAGENDR": FEMALE},
            {"SEQN": short_follow_up, "RIDAGEYR": 55, "RIAGENDR": MALE},
            {"SEQN": train_survivor, "RIDAGEYR": 60, "RIAGENDR": FEMALE},
            {"SEQN": test_death, "RIDAGEYR": 63, "RIAGENDR": MALE},
        ]
    ).to_csv(cycle / "DEMO_C.csv", index=False)

    recordings = {
        death_at_horizon: [
            # Both readings in the first epoch contribute to its average: (20 + 0) / 2
            ActivityMinute.row(minute_number=1, day=7, t=time(23, 55), counts=20),
            ActivityMinute.row(minute_number=2, day=7, t=time(23, 56), counts=0),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=30),
        ],
        test_survivor: [
            # The first epoch is missing so the uncalibrated reading is discarded
            ActivityMinute.row(
                minute_number=6,
                day=1,
                t=time(0, 0),
                counts=500,
                calibration=UNCALIBRATED,
            ),
            ActivityMinute.row(minute_number=7, day=1, t=time(0, 1), counts=50),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=50),
        ],
        short_follow_up: [
            ActivityMinute.row(minute_number=1, day=7, t=time(23, 55), counts=100),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=100),
        ],
        train_survivor: [
            ActivityMinute.row(minute_number=1, day=7, t=time(23, 55), counts=60),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=80),
            ActivityMinute.row(minute_number=16, day=1, t=time(0, 10), counts=100),
            ActivityMinute.row(minute_number=26, day=1, t=time(0, 20), counts=120),
        ],
        test_death: [
            ActivityMinute.row(minute_number=1, day=7, t=time(23, 55), counts=450),
            ActivityMinute.row(minute_number=11, day=1, t=time(0, 5), counts=550),
        ],
    }
    pd.DataFrame(
        [
            {"SEQN": participant_id, **reading}
            for participant_id, readings in recordings.items()
            for reading in readings
        ]
    ).to_csv(cycle / "PAXRAW_C.csv", index=False)

    prepared = NHANESDataset.prepare(
        tmp_path / "raw", tmp_path / "prepared", cycles=["2003-2004"]
    )
    dataset = NHANESDataset(root=prepared, cache_dir=tmp_path / "cache")
    assert set(dataset.unique_patient_ids) == set(recordings)

    events = dataset.get_patient(death_at_horizon).get_events("participants")
    assert isinstance(events, list)

    event = events[0]
    assert event.event_type == "participants"
    assert event.timestamp is None
    assert event.ridageyr == age_at_interview
    assert (
        Path(event.activity_file)
        == prepared / "activity" / f"{death_at_horizon}.parquet"
    )

    window_epochs = 3
    task = NHANES60MonthMortality(
        seq_len=window_epochs,
        window_coverage=2 / window_epochs,
        normalize_intensity=normalize,
        pos_weight="balanced" if normalize else None,
    )
    splits = dataset.set_task(
        task,
        split=SubjectSplit(
            (
                [death_at_horizon, train_survivor],
                [test_survivor, short_follow_up, test_death],
            )
        ),
    )
    assert isinstance(splits, tuple)
    train, test = splits

    assert set(train.patient_to_index) == {death_at_horizon, train_survivor}
    assert set(test.patient_to_index) == {test_survivor, test_death}
    assert (len(train), len(test)) == (3, 2)

    train_batch = next(iter(get_dataloader(train, batch_size=3, shuffle=False)))
    test_batch = next(iter(get_dataloader(test, batch_size=2, shuffle=False)))
    std, mean = torch.std_mean(
        torch.tensor([10.0, 30.0, 60.0, 80.0, 100.0, 120.0]), correction=0
    )
    expected_samples = [
        (train_batch, death_at_horizon, [10, 0, 30], [True, False, True], 1),
        (test_batch, test_survivor, [0, 50, 50], [False, True, True], 0),
    ]

    for batch, participant_id, intensity, wear_mask, label in expected_samples:
        index = batch["patient_id"].index(participant_id)
        assert batch["mortality_60m"][index].item() == label

        expected: dict[str, tuple[Sequence[int | bool], torch.dtype]] = {
            "intensity": (intensity, torch.float32),
            "wear_mask": (wear_mask, torch.bool),
            "hour": ([23, 0, 0], torch.long),
            "day": ([6, 0, 0], torch.long),
        }
        for field, (values, dtype) in expected.items():
            assert batch[field].shape == (len(batch["patient_id"]), window_epochs)
            want = torch.tensor(values, dtype=dtype)
            if field == "intensity" and normalize:
                want = (want - mean) / std
            assert_close(batch[field][index], want)

    model = MotionAgeRiskModel(train, hidden_size=4, dropout=0).eval()
    with torch.inference_mode():
        output = model(**test_batch)

    # The training split has two negative windows and one positive. The
    # balanced held-out split would give weight 1 if it leaked into fitting.
    expected_loss = binary_cross_entropy_with_logits(
        output["logit"],
        test_batch["mortality_60m"].reshape_as(output["logit"]),
        pos_weight=torch.tensor(2.0 if normalize else 1.0),
    )
    assert_close(output["loss"], expected_loss)
