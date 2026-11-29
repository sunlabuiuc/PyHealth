"""HiRID dataset: raw-stage files -> PyHealth Patients -> LabTOP rows.

The invented admissions from ``labtop_test_utils`` are written in HiRID's
raw-stage layout and loaded once through the real ``HIRIDDataset``. Dask runs
threaded, as in a notebook, to keep the single event-cache build fast.
"""

from datetime import datetime
from unittest.mock import patch

import pytest

from pyhealth.datasets import HIRIDDataset
from pyhealth.tasks.labtop import LabTOPHiRIDProcessor
from tests.core.labtop_test_utils import (
    GLUCOSE,
    build_tokenizer,
    make_patient,
    write_hirid_root,
)

TABLES = ["general_table", "observation_tables", "pharma_records"]


@pytest.fixture(scope="module")
def dataset(tmp_path_factory):
    root = write_hirid_root(tmp_path_factory.mktemp("hirid"))
    with patch("pyhealth.datasets.base_dataset.in_notebook", return_value=True):
        dataset = HIRIDDataset(root, TABLES, cache_dir=root / "cache")
        _ = dataset.global_event_df  # build the event cache once
    return dataset


def test_loads_one_patient_per_admission(dataset):
    assert sorted(dataset.unique_patient_ids) == ["1", "2", "3"]

    (admission,) = dataset.get_patient("1").get_events("general_table")
    assert admission.timestamp == datetime(2150, 1, 5, 8, 0)
    assert (admission.sex, admission.age) == ("F", "65")


def test_parses_observation_and_medication_events(dataset):
    patient = dataset.get_patient("1")
    observations = patient.get_events("observation_tables")
    (heparin,) = patient.get_events("pharma_records")

    assert len(observations) == 7
    first = observations[0]
    assert (first.timestamp, first.variableid, first.value) == (
        datetime(2150, 1, 5, 8, 13),
        GLUCOSE,
        7.2,
    )
    assert (heparin.givendose, heparin.doseunit) == (5000.0, "IE")


def test_drops_duplicate_and_untimed_rows(dataset):
    glucose = [
        event
        for event in dataset.get_patient("1").get_events("observation_tables")
        if event.variableid == GLUCOSE
    ]
    # The raw files also hold a later duplicate at 08:13 (99.0) and an
    # untimed glucose (50.0); only the first timed row of each is kept.
    assert [event.value for event in glucose] == [7.2, 6.8, 8.1]


def test_loaded_patients_feed_the_labtop_task(dataset, tmp_path):
    tokenizer = build_tokenizer(tmp_path)
    processor = LabTOPHiRIDProcessor(tokenizer, dataset.variable_reference_path)
    processor.fit([dataset.get_patient("1"), dataset.get_patient("3")])

    for patient_id in ("1", "2", "3"):
        loaded = dataset.get_patient(patient_id)
        # The fast fixtures used by the task tests match the real loader.
        assert processor.preprocess(loaded) == processor.preprocess(
            make_patient(patient_id)
        )
    assert processor.preprocess(dataset.get_patient("2")) == []


def test_canonicalizes_table_order(tmp_path):
    write_hirid_root(tmp_path)
    dataset = HIRIDDataset(tmp_path, TABLES[::-1], cache_dir=tmp_path / "cache")
    assert dataset.tables == TABLES
    assert dataset.variable_reference_path == (
        tmp_path / "hirid_variable_reference.csv"
    )


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        (["general_table", "observation_tables"], "missing: pharma_records"),
        ([*TABLES, "merged_stage"], "Unsupported HiRID table"),
        ([], "at least one"),
    ],
)
def test_rejects_tables_labtop_cannot_use(tmp_path, tables, message):
    with pytest.raises(ValueError, match=message):
        HIRIDDataset(tmp_path, tables)
