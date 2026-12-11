"""Fast deterministic tests; no restricted SHHS data, synthetic only."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import pandas as pd

from pyhealth.tasks.shhs_multimodal_sleep_staging import (
    SHHSMultimodalSleepStaging,
    _read_stage_codes,
    prepare_shhs_metadata,
)
from pyhealth.tasks.shhs_multimodal_sleep_staging import SHHSMultimodalSleepStaging, _read_stage_codes
from pyhealth.tasks.shhs_multimodal_masking import apply_modality_mask, collate_shhs_epochs, sample_input_mask


def write_fixture(root: Path, missing_abd: bool = False, patient_id: int = 1) -> tuple[Path, Path]:
    """Write 7 tiny epochs at mixed sampling rates and interval annotations."""
    root.mkdir(parents=True, exist_ok=True)
    channels = [("ECG", 125), ("THOR RES", 10)]
    if not missing_abd:
        channels.append(("ABDO RES", 10))
    edf = root / f"shhs1-{patient_id:06d}.edf"
    xml = root / f"shhs1-{patient_id:06d}-nsrr.xml"
    n, duration = len(channels), 210

    def field(value, width):
        return str(value).ljust(width).encode("ascii")

    fixed = b"".join(field(v, w) for v, w in [
        (0, 8), ("synthetic", 80), ("synthetic", 80), ("01.01.00", 8),
        ("00.00.00", 8), (256 * (n + 1), 8), ("", 44), (duration, 8),
        (1, 8), (n, 4),
    ])
    fields = [([c[0] for c in channels], 16), ([""] * n, 80),
              (["uV"] * n, 8), ([-100] * n, 8), ([100] * n, 8),
              ([-32768] * n, 8), ([32767] * n, 8), ([""] * n, 80),
              ([c[1] for c in channels], 8), ([""] * n, 32)]
    header = b"".join(field(v, w) for values, w in fields for v in values)
    arrays = []
    for _, rate in channels:
        t = np.arange(duration * rate) / rate
        # Distinct epoch offsets make temporal misalignment observable.
        x = 1000 * np.sin(2 * np.pi * 0.6 * t) + 2500 * (t // 30)
        arrays.append(x.astype("<i2").reshape(duration, rate))
    edf.write_bytes(fixed + header + np.concatenate(arrays, axis=1).tobytes())
    events = [(0, 30, 0), (30, 60, 2), (90, 30, 4), (120, 30, 5),
              (150, 30, 9), (180, 30, 1)]
    body = "".join(
        "<ScoredEvent><EventType>Stages|Stages</EventType>"
        f"<EventConcept>Stage|{code}</EventConcept><Start>{start}</Start>"
        f"<Duration>{length}</Duration></ScoredEvent>"
        for start, length, code in events
    )
    xml.write_text("<PSGAnnotation><EpochLength>30</EpochLength>"
                   f"<ScoredEvents>{body}</ScoredEvents></PSGAnnotation>")
    return edf, xml


def test_xml_and_alignment(tmp_path):
    edf, xml = write_fixture(tmp_path)
    assert _read_stage_codes(str(xml)).tolist() == [0, 2, 2, 4, 5, 9, 1]
    samples = SHHSMultimodalSleepStaging().load_recording(edf, xml)
    assert [s["label"] for s in samples] == [0, 1, 1, 2, 3, 1]
    assert [s["epoch_index"] for s in samples] == [0, 1, 2, 3, 4, 6]
    for s in samples:
        assert s["availability_mask"].tolist() == [True, True, True]
        for m, size in [("ecg", 1024), ("abd", 256), ("thx", 256)]:
            assert s[m].shape == (size,) and s[m].dtype == np.float32
            assert np.isfinite(s[m]).all()
    for m in ("ecg", "abd", "thx"):
        means = [float(s[m].mean()) for s in samples]
        assert all(a < b for a, b in zip(means, means[1:]))
    second = SHHSMultimodalSleepStaging().load_recording(edf, xml)
    assert np.array_equal(second[0]["ecg"], samples[0]["ecg"])


def test_metadata_overwrite(tmp_path):
    (tmp_path / "shhs1-000001.edf").touch()
    (tmp_path / "shhs1-000001-nsrr.xml").touch()

    metadata = prepare_shhs_metadata(tmp_path)

    assert metadata.exists()

    original = metadata.read_bytes()

    with pytest.raises(FileExistsError, match="Metadata already exists"):
        prepare_shhs_metadata(tmp_path)

    assert metadata.read_bytes() == original

    # Add another recording and regenerate metadata.
    (tmp_path / "shhs1-000002.edf").touch()
    (tmp_path / "shhs1-000002-nsrr.xml").touch()

    prepare_shhs_metadata(tmp_path, overwrite=True)

    rows = pd.read_csv(metadata, dtype={"patient_id": str})

    assert len(rows) == 2
    assert set(rows["patient_id"]) == {"000001", "000002"}


def test_metadata_shhs1_filter(tmp_path):
    (tmp_path / "shhs1-000001.edf").touch()
    (tmp_path / "shhs1-000001-nsrr.xml").touch()

    (tmp_path / "shhs2-000002.edf").touch()
    (tmp_path / "shhs2-000002-nsrr.xml").touch()

    metadata = prepare_shhs_metadata(tmp_path)
    rows = pd.read_csv(metadata, dtype={"patient_id": str})

    assert len(rows) == 1
    assert rows.iloc[0]["patient_id"] == "000001"
    assert rows.iloc[0]["visit"] == "shhs1"


def test_metadata_duplicate_annotation(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "second"

    first.mkdir()
    second.mkdir()

    (tmp_path / "shhs1-000001.edf").touch()

    (first / "shhs1-000001-nsrr.xml").touch()
    (second / "shhs1-000001-nsrr.xml").touch()

    with pytest.raises(
        ValueError,
        match="Duplicate annotation filename",
    ):
        prepare_shhs_metadata(tmp_path)


def test_metadata_missing_annotation(tmp_path, caplog):
    (tmp_path / "shhs1-000001.edf").touch()
    (tmp_path / "shhs1-000001-nsrr.xml").touch()

    # This recording intentionally has no XML annotation.
    (tmp_path / "shhs1-000002.edf").touch()

    with caplog.at_level("WARNING"):
        metadata = prepare_shhs_metadata(tmp_path)

    rows = pd.read_csv(metadata, dtype={"patient_id": str})

    assert len(rows) == 1
    assert rows.iloc[0]["patient_id"] == "000001"

    assert "No annotation found" in caplog.text
    assert "shhs1-000002.edf" in caplog.text


def test_metadata_no_matching_recordings(tmp_path):
    (tmp_path / "shhs1-000001.edf").touch()

    with pytest.raises(
        ValueError,
        match="No matching SHHS1 recordings",
    ):
        prepare_shhs_metadata(tmp_path)


def test_metadata_profusion_preference(tmp_path):
    (tmp_path / "shhs1-000001.edf").touch()

    nsrr = tmp_path / "shhs1-000001-nsrr.xml"
    profusion = tmp_path / "shhs1-000001-profusion.xml"

    nsrr.touch()
    profusion.touch()

    metadata = prepare_shhs_metadata(tmp_path)
    rows = pd.read_csv(metadata)

    assert len(rows) == 1
    assert rows.iloc[0]["label_file"] == str(profusion.resolve())


def test_missing_channel_and_subset(tmp_path):
    edf, xml = write_fixture(tmp_path, missing_abd=True)
    sample = SHHSMultimodalSleepStaging().load_recording(edf, xml)[0]
    assert sample["availability_mask"].tolist() == [True, False, True]
    assert not sample["abd"].any()
    restricted = SHHSMultimodalSleepStaging(("thx",)).load_recording(edf, xml)[0]
    assert restricted["availability_mask"].tolist() == [False, False, True]
    with pytest.raises(ValueError, match="No usable"):
        SHHSMultimodalSleepStaging(("abd",)).load_recording(edf, xml)


def test_invalid_intervals(tmp_path):
    edf, xml = write_fixture(tmp_path)
    xml.write_text(xml.read_text().replace("<Start>30</Start>", "<Start>60</Start>"))
    with pytest.raises(ValueError, match="misaligned"):
        _read_stage_codes(str(xml))


def test_invalid_recording_pair(tmp_path):
    edf1, xml1 = write_fixture(tmp_path, patient_id=1)
    edf2, xml2 = write_fixture(tmp_path, patient_id=2)

    task = SHHSMultimodalSleepStaging()

    # Correctly matched recordings should load.
    assert len(task.load_recording(edf1, xml1)) == 6
    assert len(task.load_recording(edf2, xml2)) == 6

    # Incorrectly matched recordings should be rejected.
    with pytest.raises(ValueError, match="identifiers"):
        task.load_recording(edf1, xml2)

    with pytest.raises(ValueError, match="identifiers"):
        task.load_recording(edf2, xml1)


def test_patient_interface(tmp_path):
    edf, xml = write_fixture(tmp_path)
    event = SimpleNamespace(signal_file=str(edf), label_file=str(xml))
    patient = SimpleNamespace(patient_id="000001", get_events=lambda: [event])
    samples = SHHSMultimodalSleepStaging()(patient)
    assert len(samples) == 6 and samples[0]["patient_id"] == "000001"


@pytest.mark.parametrize("policy", ["none", "paper", "balanced"])
def test_mask_invariants(policy):
    rng = np.random.default_rng(25)
    available = np.array([True, False, True])
    for _ in range(50):
        mask = sample_input_mask(available, policy, rng)
        assert mask.any() and not (mask & ~available).any()
        if policy == "none":
            assert np.array_equal(mask, available)
    with pytest.raises(ValueError, match="no available"):
        sample_input_mask(available, "eval", requested_subset=("abd",))


def test_balanced_and_paper_distribution():
    available = np.ones(3, dtype=bool)
    for policy in ("balanced", "paper"):
        rng = np.random.default_rng(123)
        masks = np.array([
            sample_input_mask(available, policy, rng) for _ in range(4000)
        ])
        assert len(np.unique(masks, axis=0)) == 7
        freq = masks.mean(axis=0)
        if policy == "balanced":
            assert np.allclose(freq, 4 / 7, atol=0.035)
        else:
            assert np.allclose(freq, np.array([.5, .3, .3]) / .755, atol=.035)
        rng2 = np.random.default_rng(123)
        assert np.array_equal(masks[0], sample_input_mask(available, policy, rng2))


def test_batch_and_no_mutation(tmp_path):
    edf, xml = write_fixture(tmp_path, missing_abd=True)
    samples = SHHSMultimodalSleepStaging().load_recording(edf, xml)[:2]
    batch = collate_shhs_epochs(samples)
    masked = apply_modality_mask(batch, "eval", requested_subset=("ecg",))
    assert masked["label"].dtype == torch.int64
    assert masked["input_mask"].tolist() == [[True, False, False]] * 2
    assert masked["ecg"].shape == (2, 1024)
    assert not masked["thx"].any() and batch["thx"].any()
    assert "input_mask" not in batch
    assert torch.equal(batch["availability_mask"], masked["availability_mask"])
    assert batch["availability_mask"].dtype == torch.bool


def test_all_label_codes(tmp_path):
    edf, xml = write_fixture(tmp_path)
    body = "".join(f"<SleepStage>{c}</SleepStage>" for c in range(7))
    xml.write_text(f"<Root><EpochLength>30</EpochLength>{body}</Root>")
    samples = SHHSMultimodalSleepStaging().load_recording(edf, xml)
    assert [s["label"] for s in samples] == [0, 1, 1, 2, 2, 3]
    assert [s["epoch_index"] for s in samples] == list(range(6))


def test_constant_and_nonfinite_channels(tmp_path, monkeypatch):
    import pyhealth.tasks.shhs_multimodal_sleep_staging as module

    edf, xml = write_fixture(tmp_path)
    duration = 210
    channels = {
        "ecg": (np.ones(duration * 125, dtype=np.float32), 125),
        "abdo res": (np.full(duration * 10, np.nan, dtype=np.float32), 10),
        "thor res": (np.sin(np.arange(duration * 10)), 10),
    }
    monkeypatch.setattr(module, "_read_edf_channels", lambda *args: channels)
    samples = module.SHHSMultimodalSleepStaging().load_recording(edf, xml)
    assert samples[0]["availability_mask"].tolist() == [False, False, True]
    assert not samples[0]["ecg"].any() and not samples[0]["abd"].any()
    assert np.isfinite(samples[0]["thx"]).all()


def test_invalid_masks():
    for mask in ([False, False, False], [True, False], [1, 1, 1]):
        with pytest.raises(ValueError, match="availability"):
            sample_input_mask(mask, "none")
    with pytest.raises(ValueError, match="RNG"):
        sample_input_mask([True, False, True], "paper")
    with pytest.raises(ValueError, match="eval requires"):
        sample_input_mask([True, False, True], "eval", requested_subset=("ppg",))


@pytest.mark.parametrize(
    "failure",
    ["invalid_pair", "missing_xml", "malformed_xml"],
)
def test_skip_invalid_recording(tmp_path, caplog, failure):
    bad_edf, bad_xml = write_fixture(tmp_path, patient_id=1)
    good_edf, good_xml = write_fixture(tmp_path, patient_id=2)

    if failure == "invalid_pair":
        bad_xml = good_xml
    elif failure == "missing_xml":
        bad_xml.unlink()
    elif failure == "malformed_xml":
        bad_xml.write_text("<InvalidXML>")

    events = [
        SimpleNamespace(
            signal_file=str(bad_edf),
            label_file=str(bad_xml),
        ),
        SimpleNamespace(
            signal_file=str(good_edf),
            label_file=str(good_xml),
        ),
    ]

    patient = SimpleNamespace(
        patient_id="000001",
        get_events=lambda: events,
    )

    task = SHHSMultimodalSleepStaging()

    with caplog.at_level("WARNING"):
        samples = task(patient)

    assert len(samples) == 6

    assert all(
        s["recording_id"] == good_edf.stem
        for s in samples
    )

    assert "Skipping SHHS recording" in caplog.text
    assert bad_edf.name in caplog.text


def test_all_recordings_invalid(tmp_path, caplog):
    edf, xml = write_fixture(tmp_path)
    xml.unlink()

    event = SimpleNamespace(
        signal_file=str(edf),
        label_file=str(xml),
    )

    patient = SimpleNamespace(
        patient_id="000001",
        get_events=lambda: [event],
    )

    with caplog.at_level("WARNING"):
        samples = SHHSMultimodalSleepStaging()(patient)

    assert samples == []
    assert "Skipping SHHS recording" in caplog.text
