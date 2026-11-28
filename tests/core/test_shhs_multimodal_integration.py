"""End-to-end check of actual PyHealth dataset/processors, synthetic only."""

import torch

from pyhealth.datasets import NSRRSleepDataset, get_dataloader
from pyhealth.tasks import SHHSMultimodalSleepStaging
from pyhealth.tasks.shhs_multimodal_masking import apply_modality_mask
from tests.core.test_shhs_multimodal_task import write_fixture


def test_nsrr_event_index_and_processors(tmp_path):
    data = tmp_path / "data"
    write_fixture(data, missing_abd=True)
    dataset = NSRRSleepDataset(str(data), cache_dir=str(tmp_path / "cache"))
    samples = dataset.set_task(SHHSMultimodalSleepStaging())
    assert len(samples) == 6
    batch = next(iter(get_dataloader(samples, batch_size=2, shuffle=False)))
    masked = apply_modality_mask(batch, "eval", requested_subset=("ecg", "thx"))
    assert masked["ecg"].shape == (2, 1024)
    assert masked["label"].shape == (2,)
    assert masked["availability_mask"].dtype == torch.bool
    assert masked["input_mask"].tolist() == [[True, False, True]] * 2
    assert samples.output_processors["label"].size() == 4

def test_multiple_patients(tmp_path):
    data = tmp_path / "data"

    for patient_id in range(1, 11):
        write_fixture(data, patient_id=patient_id)

    dataset = NSRRSleepDataset(
        str(data),
        cache_dir=str(tmp_path / "cache"),
    )

    samples = dataset.set_task(SHHSMultimodalSleepStaging())

    assert len(samples) == 60

    batch = next(iter(
        get_dataloader(samples, batch_size=16, shuffle=False)
    ))

    assert batch["ecg"].shape == (16, 1024)
    assert batch["abd"].shape == (16, 256)
    assert batch["thx"].shape == (16, 256)
    assert batch["availability_mask"].shape == (16, 3)
    assert batch["label"].shape == (16,)

def test_model_training_step(tmp_path):
    from pyhealth.tasks.shhs_multimodal_masking import (
        collate_shhs_epochs,
    )

    task = SHHSMultimodalSleepStaging()
    samples = []

    for patient_id in range(1, 11):
        edf, xml = write_fixture(
            tmp_path,
            patient_id=patient_id,
        )
        samples.extend(task.load_recording(edf, xml))

    assert len(samples) == 60

    batch = collate_shhs_epochs(samples)

    masked = apply_modality_mask(
        batch,
        "eval",
        requested_subset=("ecg", "thx"),
    )

    x = torch.cat([
        masked["ecg"],
        masked["abd"],
        masked["thx"],
        masked["input_mask"].float(),
    ], dim=1)

    assert x.shape == (60, 1539)

    model = torch.nn.Linear(1539, 4)
    optimizer = torch.optim.Adam(model.parameters())

    optimizer.zero_grad()

    logits = model(x)
    assert logits.shape == (60, 4)

    loss = torch.nn.functional.cross_entropy(
        logits, masked["label"]
    )

    assert torch.isfinite(loss)

    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()

    optimizer.step()
