"""HiRID dataset: raw-stage files -> PyHealth Patients -> LabTOP rows.

The invented admissions from ``labtop_test_utils`` are written in HiRID's
raw-stage layout and loaded once through the real ``HIRIDDataset``. Dask runs
threaded, as in a notebook, to keep the single event-cache build fast.

This test file provides coverage for both the dataset and the preprocessing task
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
def dataset(hirid_tmp_root):
    root = write_hirid_root(hirid_tmp_root)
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


def test_loaded_patients_feed_the_labtop_task(dataset, labtop_tmp_path):
    tokenizer = build_tokenizer(labtop_tmp_path)
    processor = LabTOPHiRIDProcessor(tokenizer, dataset.variable_reference_path)
    processor.fit([dataset.get_patient("1"), dataset.get_patient("3")])

    for patient_id in ("1", "2", "3"):
        loaded = dataset.get_patient(patient_id)
        # The fast fixtures used by the task tests match the real loader.
        assert processor.preprocess(loaded) == processor.preprocess(
            make_patient(patient_id)
        )
    assert processor.preprocess(dataset.get_patient("2")) == []


def test_canonicalizes_table_order(labtop_tmp_path):
    write_hirid_root(labtop_tmp_path)
    dataset = HIRIDDataset(labtop_tmp_path, TABLES[::-1], cache_dir=labtop_tmp_path / "cache")
    assert dataset.tables == TABLES
    assert dataset.variable_reference_path == (
        labtop_tmp_path / "hirid_variable_reference.csv"
    )


@pytest.mark.parametrize(
    ("tables", "message"),
    [
        (["general_table", "observation_tables"], "missing: pharma_records"),
        ([*TABLES, "merged_stage"], "Unsupported HiRID table"),
        ([], "at least one"),
    ],
)
def test_rejects_tables_labtop_cannot_use(labtop_tmp_path, tables, message):
    with pytest.raises(ValueError, match=message):
        HIRIDDataset(labtop_tmp_path, tables, cache_dir=labtop_tmp_path / "cache")

def test_labtop_set_task_matches_direct_stays_and_batches(labtop_tmp_path):
    from pathlib import Path

    import torch
    from transformers import BertTokenizerFast

    from pyhealth.datasets.hirid import REQUIRED_TABLES
    from pyhealth.tasks.labtop import LabTOPHiRIDProcessor, LabTOPHiRIDTask, collate_labtop

    root = Path(__file__).resolve().parents[2] / "test-resources/core/hirid-demo"
    dataset = HIRIDDataset(root, list(REQUIRED_TABLES), cache_dir=labtop_tmp_path)
    vocab = labtop_tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nheart\nrate\nglucose\n")
    tokenizer = BertTokenizerFast.from_pretrained(labtop_tmp_path)
    processor = LabTOPHiRIDProcessor(tokenizer, dataset.variable_reference_path)
    train_ids, valid_ids = ["1", "3", "5"], ["2"]  # seeded split of the fixture
    processor.fit(dataset.get_patient(pid) for pid in train_ids)
    assert ("observation_tables", "glucose") in processor.selected_items
    assert ("observation_tables", "lactate") not in processor.selected_items

    expected = {
        pid: processor.preprocess(dataset.get_patient(pid), lab_only=True)
        for pid in train_ids + valid_ids
    }
    assert not expected["5"]  # two-hour stay
    task = LabTOPHiRIDTask(processor, train_ids + valid_ids)
    for _ in range(2):  # cold build and warm read
        samples = dataset.set_task(task)
        assert set(samples.patient_to_index) == {"1", "2", "3"}
        for ids, collate in [(train_ids, processor.collate_train), (valid_ids, collate_labtop)]:
            direct = [row for pid in ids for row in expected[pid]]
            cached = [samples[i] for pid in ids for i in samples.patient_to_index.get(pid, ())]
            assert cached == direct
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                old_batch = collate(direct)
                torch.manual_seed(42)
                new_batch = collate(cached)
            assert all(torch.equal(a, b) for a, b in zip(old_batch, new_batch, strict=True))
