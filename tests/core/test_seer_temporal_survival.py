"""Synthetic tests for the SEER task with a split by diagnosis year.

Contributors:
    Howard Liu (yl140).

Paper:
    Reproducible Survival Prediction with SEER Cancer Data.
    https://proceedings.mlr.press/v85/hegselmann18a.html
"""

from pathlib import Path

import pytest

from pyhealth.datasets import SEERDataset, SubjectSplit
from pyhealth.tasks import SEERSurvivalPrediction, SEERTemporalSurvivalPrediction

FIXTURE = Path(__file__).resolve().parents[2] / "test-resources" / "core" / "seer"
# Diagnosis years in the fixture: patient 00001 has tumors in 2004 and 2007,
# 00002 in 2005 and 2009, 00003 in 2008 and 00004 in 2009.


@pytest.fixture
def seer_dataset(tmp_path: Path) -> SEERDataset:
    """Load the synthetic export and build its event cache."""
    dataset = SEERDataset(FIXTURE, cache_dir=tmp_path, num_workers=1)
    dataset.global_event_df  # noqa: B018 - builds the event cache
    return dataset


def test_samples_keep_one_period_per_patient(seer_dataset: SEERDataset) -> None:
    task = SEERTemporalSurvivalPrediction()
    assert issubclass(SEERTemporalSurvivalPrediction, SEERSurvivalPrediction)
    assert task.output_schema == {"label": "binary"}
    patient = seer_dataset.get_patient("00001")
    assert task(patient) == SEERSurvivalPrediction()(patient)
    # 00002 has a labeled tumor in 2009, but also a tumor in 2005.
    assert [s["label"] for s in SEERSurvivalPrediction()(
        seer_dataset.get_patient("00002")
    )] == [1]
    assert task(seer_dataset.get_patient("00002")) == []


def test_drops_tumors_outside_both_periods(seer_dataset: SEERDataset) -> None:
    task = SEERTemporalSurvivalPrediction(
        train_years=(2004, 2005), test_years=(2008, 2009)
    )
    samples = task(seer_dataset.get_patient("00001"))
    assert [sample["features"]["diagnosis_year"] for sample in samples] == [2004]
    assert [sample["label"] for sample in samples] == [0]


def test_temporal_split_and_set_task(seer_dataset: SEERDataset) -> None:
    task = SEERTemporalSurvivalPrediction(
        train_years=(2004, 2008), test_years=(2009, 2009)
    )
    split = task.temporal_split(seer_dataset, seed=1)
    assert isinstance(split, SubjectSplit)
    train, validation, test = split.subjects
    assert sorted(train + validation) == ["00001", "00003"]
    assert len(train) == len(validation) == 1
    assert test == ("00004",)
    assert task.temporal_split(seer_dataset, seed=1) == split



def test_set_task_tests_on_the_later_period(tmp_path: Path) -> None:
    lines = (FIXTURE / "seer_export.txt").read_text(encoding="ascii").splitlines()
    # Add a patient diagnosed only in 2009 who survived 18 months, and one
    # diagnosed only in 2004 who died of the cancer after 8 months.
    lines.append(lines[4].replace("00002,02", "00005,01", 1))
    lines.append(lines[1].replace("00001,01", "00006,01", 1))
    (tmp_path / "seer_export.txt").write_text("\n".join(lines) + "\n", "ascii")
    dataset = SEERDataset(tmp_path, cache_dir=tmp_path / "cache", num_workers=1)
    task = SEERTemporalSurvivalPrediction(
        train_years=(2004, 2008), test_years=(2009, 2009), encoding="one_hot"
    )
    split = task.temporal_split(dataset)
    assert split.subjects[2] == ("00004", "00005")
    train, validation, test = dataset.set_task(task, split=split)
    try:
        # 00003 has an unknown cause of death and 00004 unknown survival.
        assert len(train) + len(validation) == 3
        assert [sample["patient_id"] for sample in test] == ["00005"]
        assert test[0]["label"].item() == 1
        # The year 2009 is standardized with the statistics of 2004-2008.
        processor = train.input_processors["features"]
        year = processor.field_slices["diagnosis_year"]
        assert test[0]["features"][year][0].item() > 1
    finally:
        for part in (train, validation, test):
            part.close()


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"train_years": (2007, 2004)}, "not ordered"),
        ({"train_years": (2004, 2008)}, "overlap"),
        ({"test_years": (2008,)}, "two whole years"),
        ({"train_years": (2004.0, 2007.0)}, "two whole years"),
        ({"horizon_months": 0}, "positive integer"),
    ],
)
def test_rejects_invalid_periods(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        SEERTemporalSurvivalPrediction(**kwargs)


@pytest.mark.parametrize(
    ("years", "val_ratio", "message"),
    [
        (((2004, 2008), (2009, 2009)), 0, "val_ratio"),
        (((2004, 2008), (2009, 2009)), 1, "val_ratio"),
        (((2004, 2007), (2008, 2009)), 0.1, "needs at least two patients"),
        (((2004, 2008), (2010, 2011)), 0.1, "needs at least two patients"),
    ],
)
def test_temporal_split_rejects_unusable_input(
    seer_dataset: SEERDataset, years: tuple, val_ratio: float, message: str
) -> None:
    task = SEERTemporalSurvivalPrediction(train_years=years[0], test_years=years[1])
    with pytest.raises(ValueError, match=message):
        task.temporal_split(seer_dataset, val_ratio=val_ratio)
