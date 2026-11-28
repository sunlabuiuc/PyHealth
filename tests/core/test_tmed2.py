import csv
from pathlib import Path

import pytest
import torch
from PIL import Image

from pyhealth.datasets import TMED2Dataset, get_dataloader
from pyhealth.datasets.tmed2 import TMED2Split
from pyhealth.models import SAMIL


def write_csv(path: Path, rows: list[tuple]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)


@pytest.fixture
def tmed2_files(tmp_path):
    metadata = tmp_path / "metadata"
    splits = metadata / "DataPartition/seed0/DEV479/FullyLabeledSet_studies"
    splits.mkdir(parents=True)
    for part, studies in (
        ("train", ("101s1", "101s2", "102s1")),
        ("val", ("103s1",)),
        ("test", ("104s1",)),
    ):
        write_csv(
            splits / f"{part}_studies.csv", [("study",), *((s,) for s in studies)]
        )
    write_csv(
        metadata / "TMED2SummaryTable.csv",
        [
            ("patient_study", "diagnosis_label"),
            ("101s1", "no_AS"),
            ("101s2", "mildtomod_AS"),
            ("102s1", "moderate_AS"),
            ("103s1", "mild_AS"),
            ("104s1", "severe_AS"),
        ],
    )
    release = tmp_path / "raw" / "view_and_diagnosis_labeled_set" / "structured"
    for study in ("101s1", "101s2", "102s1", "103s1", "104s1"):
        folder = release / "labeled" / study
        folder.mkdir(parents=True)
        Image.new("L", (112, 112), color=120).save(folder / "a.png")
    extra = release / "unlabeled" / "101s1"
    extra.mkdir(parents=True)
    Image.new("L", (112, 112), color=12).save(extra / "b.png")
    flat = release / "labeled"
    (flat / "102s1" / "a.png").rename(flat / "102s1_a.png")
    scores = tmp_path / "scores.csv"
    write_csv(scores, [("study", "image", "relevance"), ("101s1", "a.png", 0.65)])
    return tmp_path / "raw", metadata, tmp_path / "cache", scores


def test_tmed2_partition_and_collation(tmed2_files):
    root, metadata, cache, scores = tmed2_files
    dataset = TMED2Dataset(root, metadata, cache, relevance_csv=scores)
    patient = dataset.get_patient("101")
    assert len(patient.get_events(event_type="tmed2_images")) == 3
    samples = dataset.default_task(patient)
    assert [(s["record_id"], s["severity"]) for s in samples] == [
        ("101s1", 0),
        ("101s2", 1),
    ]
    assert [score for _, score in samples[0]["image_bag"]] == [0.65, -1.0]
    train, val, test = dataset.set_task(split=dataset.official_split)
    try:
        assert [len(split) for split in (train, val, test)] == [3, 1, 1]
        assert [set(split.patient_to_index) for split in (train, val, test)] == [
            {"101", "102"},
            {"103"},
            {"104"},
        ]
        batch = next(iter(get_dataloader(train, 3)))
        images, mask, relevance = batch["image_bag"]
        assert images.shape == (3, 2, 3, 112, 112)
        assert sorted(mask.sum(dim=1).tolist()) == [1, 1, 2]
        assert (relevance[~mask] == -1).all()
        assert sorted(batch["severity"].tolist()) == [0, 1, 2]
        model = SAMIL(train, attention_weight=0, channels=(2, 2, 3, 4), embedding_dim=8)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        initial = model.classifier[0].bias.detach().clone()
        model(**batch)["loss"].backward()
        optimizer.step()
        assert not torch.equal(initial, model.classifier[0].bias)
        model.eval()
        with torch.inference_mode():
            heldout = model(**next(iter(get_dataloader(test, 1))))
        assert heldout["y_prob"].shape == (1, 3)
        assert heldout["y_true"].tolist() == [2]
    finally:
        for split in (train, val, test):
            split.close()


def test_tmed2_rejects_patient_overlap():
    with pytest.raises(ValueError, match="crosses partitions"):
        TMED2Split({"train": ["101s1"], "val": ["101s2"], "test": ["102s1"]})


def test_tmed2_rejects_missing_study_frames(tmed2_files):
    root, metadata, cache, _ = tmed2_files
    image = next(root.glob("**/104s1/a.png"))
    image.unlink()
    with pytest.raises(FileNotFoundError, match="104s1"):
        TMED2Dataset(root, metadata, cache)
