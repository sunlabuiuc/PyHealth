# Anish Cheraku (cheraku2) and Dev A. Patel (devap3)
# Agarwal et al., Representing visual classification as a linear combination of words
# https://proceedings.mlr.press/v225/agarwal23a.html
"""Check the embedding task using three synthetic ISIC patients."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from pyhealth.datasets import ISIC2020Dataset, SubjectSplit
from pyhealth.tasks import ISIC2020Embeddings
from tests.core.test_isic2020_dataset import make_isic2020_root


def test_embedding_pipeline(tmp_path: Path) -> None:
    """Check loader, duplicate removal, feature joins and patient isolation."""
    root = tmp_path / "isic"
    make_isic2020_root(root)
    base = ISIC2020Dataset(str(root), cache_dir=str(tmp_path / "cache"))
    vectors = {f"ISIC_{i:07d}": [i, -i] for i in (1, 2, 3, 5, 7, 8)}
    train, test = base.set_task(
        ISIC2020Embeddings(vectors),
        split=SubjectSplit((["IP_1", "IP_2"], ["IP_3"])),
    )
    try:
        assert (len(train), len(test)) == (4, 2)
        samples = [ds[i] for ds in (train, test) for i in range(len(ds))]
        assert {s["image_id"] for s in samples} == set(vectors)
        assert {s["patient_id"] for s in samples[:4]} == {"IP_1", "IP_2"}
        assert {s["patient_id"] for s in samples[4:]} == {"IP_3"}
        for row in samples:
            key = row["image_id"]
            assert torch.equal(row["embedding"], torch.Tensor(vectors[key]))
            assert row["malignant"].item() == (int(key[-1]) in {2, 5, 7})
    finally:
        train.close()
        test.close()


@pytest.mark.parametrize(
    "bad",
    [
        {},
        {"": [1]},
        {"a": []},
        {"a": [[1]]},
        {"a": [float("nan")]},
        {"a": [1], "b": [1, 2]},
    ],
)
def test_invalid_cache(bad: dict) -> None:
    with pytest.raises(ValueError):
        ISIC2020Embeddings(bad)


def test_bad_events_and_subset() -> None:
    row = SimpleNamespace(image_id="a", target=0)
    events = [row]
    patient = SimpleNamespace(patient_id="p", get_events=lambda event_type: events)
    assert not ISIC2020Embeddings({"b": [1]}, subset=True)(patient)
    with pytest.raises(KeyError):
        ISIC2020Embeddings({"b": [1]})(patient)
    task = ISIC2020Embeddings({"a": [1]})
    row.target = 0.5
    with pytest.raises(ValueError, match="Nonbinary"):
        task(patient)
    row.target = 1
    events.append(row)
    with pytest.raises(ValueError, match="Repeated"):
        task(patient)
    events.clear()
    assert task(patient) == []
