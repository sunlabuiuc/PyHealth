"""Tests for MESADataset and MultiSignalSleepStaging.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign

All data is synthetic: tiny EDF and NSRR XML files written to a temporary
directory.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from pyhealth.datasets import MESADataset, mesa
from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.datasets.configs.config import load_yaml_config
from pyhealth.tasks import MultiSignalSleepStaging
from pyhealth.tasks.multi_signal_sleep_staging import (
    read_edf_channels,
    read_nsrr_stages,
)

N_EPOCHS = 4
RATES = {"EKG": 256, "Pleth": 256, "Thor": 32, "Abdo": 32, "EEG1": 256}
SAMPLES_PER_EPOCH = {"ecg": 64, "ppg": 64, "abd": 16, "thx": 16}


def _write_edf(path: Path, signals: dict[str, np.ndarray], rates: dict[str, int]):
    """Writes a minimal EDF with 1 s data records."""
    names = list(signals)
    n_records = len(signals[names[0]]) // rates[names[0]]
    ns = len(names)

    def fields(values, width):
        return "".join(str(v)[:width].ljust(width) for v in values)

    header = (
        "0".ljust(8)
        + "synthetic".ljust(80)
        + "synthetic".ljust(80)
        + "01.01.85"
        + "20.00.00"
        + str(256 * (ns + 1)).ljust(8)
        + "".ljust(44)
        + str(n_records).ljust(8)
        + "1".ljust(8)
        + str(ns).ljust(4)
    )
    header += (
        fields(names, 16)
        + fields([""] * ns, 80)
        + fields(["uV"] * ns, 8)
        + fields([-3276.8] * ns, 8)
        + fields([3276.7] * ns, 8)
        + fields([-32768] * ns, 8)
        + fields([32767] * ns, 8)
        + fields([""] * ns, 80)
        + fields([rates[n] for n in names], 8)
        + fields([""] * ns, 32)
    )
    records = []
    for r in range(n_records):
        for n in names:
            chunk = signals[n][r * rates[n] : (r + 1) * rates[n]]
            records.append(np.round(chunk * 10).astype("<i2"))
    with open(path, "wb") as f:
        f.write(header.encode("latin-1"))
        f.write(np.concatenate(records).tobytes())


def _write_xml(path: Path, stages: list[tuple[str, float, float]]):
    """Writes an NSRR XML file with (concept, start, duration) stage events."""
    events = "".join(
        "<ScoredEvent><EventType>Stages|Stages</EventType>"
        f"<EventConcept>{concept}</EventConcept><Start>{start}</Start>"
        f"<Duration>{duration}</Duration></ScoredEvent>"
        for concept, start, duration in stages
    )
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><PSGAnnotation>'
        "<EpochLength>30</EpochLength><ScoredEvents>"
        "<ScoredEvent><EventConcept>Recording Start Time</EventConcept>"
        "<Start>0</Start><Duration>120</Duration></ScoredEvent>"
        "<ScoredEvent><EventType>Respiratory|Respiratory</EventType>"
        "<EventConcept>SpO2 desaturation|SpO2 desaturation</EventConcept>"
        "<Start>35</Start><Duration>10</Duration></ScoredEvent>"
        f"{events}</ScoredEvents></PSGAnnotation>"
    )


STAGES = [
    ("Wake|0", 0.0, 30.0),
    ("Stage 2 sleep|2", 30.0, 30.0),
    ("Stage 4 sleep|4", 60.0, 30.0),
    ("Unsure|Unsure", 90.0, 30.0),
]


def _night(rng, channels=("EKG", "Pleth", "Thor", "Abdo", "EEG1")):
    seconds = N_EPOCHS * 30
    return {c: rng.standard_normal(seconds * RATES[c]) * 100 for c in channels}


def _write_root(root: Path, n_nights: int = 3) -> None:
    rng = np.random.default_rng(0)
    edf_dir = root / "polysomnography" / "edfs"
    xml_dir = root / "polysomnography" / "annotations-events-nsrr"
    edf_dir.mkdir(parents=True)
    xml_dir.mkdir(parents=True)
    for i in range(1, n_nights + 1):
        _write_edf(edf_dir / f"mesa-sleep-{i:04d}.edf", _night(rng), RATES)
        _write_xml(xml_dir / f"mesa-sleep-{i:04d}-nsrr.xml", STAGES)


class TestMESADataset(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def _metadata(self):
        dataset = MESADataset.__new__(MESADataset)
        dataset.root = str(self.root)
        dataset.prepare_metadata()
        return pd.read_csv(self.root / "mesa-pyhealth.csv", dtype=str)

    def test_metadata_pairs_edf_and_xml(self):
        _write_root(self.root, n_nights=2)
        df = self._metadata()
        self.assertEqual(df["patient_id"].tolist(), ["0001", "0002"])
        self.assertEqual(
            df["record_id"].tolist(), ["mesa-sleep-0001", "mesa-sleep-0002"]
        )
        self.assertTrue(df["signal_file"].iloc[0].endswith("mesa-sleep-0001.edf"))
        self.assertTrue(df["label_file"].iloc[0].endswith("mesa-sleep-0001-nsrr.xml"))

    def test_nights_missing_a_file_are_left_out_with_a_warning(self):
        _write_root(self.root, n_nights=2)
        xml_dir = self.root / "polysomnography" / "annotations-events-nsrr"
        (xml_dir / "mesa-sleep-0002-nsrr.xml").unlink()
        with self.assertLogs("pyhealth.datasets.mesa", "WARNING"):
            df = self._metadata()
        self.assertEqual(df["record_id"].tolist(), ["mesa-sleep-0001"])

    def test_missing_folders_and_empty_download_raise(self):
        with self.assertRaises(FileNotFoundError):
            self._metadata()
        (self.root / "polysomnography" / "edfs").mkdir(parents=True)
        (self.root / "polysomnography" / "annotations-events-nsrr").mkdir()
        with self.assertRaises(ValueError):
            self._metadata()

    def test_init_hands_the_metadata_to_base_dataset(self):
        _write_root(self.root, n_nights=2)
        with patch.object(BaseDataset, "__init__", return_value=None) as base:
            dataset = MESADataset(root=str(self.root), dev=True)
        kwargs = base.call_args.kwargs
        self.assertEqual(kwargs["root"], str(self.root))
        self.assertEqual(kwargs["tables"], ["polysomnography"])
        self.assertEqual(kwargs["dataset_name"], "mesa")
        self.assertTrue(kwargs["dev"])
        self.assertTrue((self.root / "mesa-pyhealth.csv").exists())
        self.assertIsInstance(dataset.default_task, MultiSignalSleepStaging)

    def test_config_describes_the_metadata_columns(self):
        _write_root(self.root, n_nights=1)
        df = self._metadata()
        config = load_yaml_config(
            str(Path(mesa.__file__).parent / "configs" / "mesa.yaml")
        )
        table = config.tables["polysomnography"]
        self.assertEqual(table.file_path, "mesa-pyhealth.csv")
        self.assertEqual(table.patient_id, "patient_id")
        self.assertTrue(set(table.attributes) <= set(df.columns))


class TestMultiSignalSleepStaging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        _write_root(cls.root, n_nights=1)
        cls.edf = cls.root / "polysomnography" / "edfs" / "mesa-sleep-0001.edf"
        cls.xml = (
            cls.root
            / "polysomnography"
            / "annotations-events-nsrr"
            / "mesa-sleep-0001-nsrr.xml"
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _patient(self, edf=None):
        event = SimpleNamespace(
            record_id="mesa-sleep-0001",
            signal_file=str(edf or self.edf),
            label_file=str(self.xml),
        )
        return SimpleNamespace(patient_id="0001", get_events=lambda: [event])

    def _task(self, **kwargs):
        kwargs.setdefault("samples_per_epoch", SAMPLES_PER_EPOCH)
        kwargs.setdefault("max_epochs", 6)
        return MultiSignalSleepStaging(**kwargs)

    def test_read_edf_channels_keeps_each_rate(self):
        channels = read_edf_channels(self.edf, ["EKG", "Thor", "Missing"])
        self.assertEqual(set(channels), {"EKG", "Thor"})
        self.assertEqual(channels["EKG"][1], 256.0)
        self.assertEqual(channels["Thor"][1], 32.0)
        self.assertEqual(len(channels["Thor"][0]), N_EPOCHS * 30 * 32)

    def test_read_edf_channels_rejects_truncated_file(self):
        truncated = self.root / "truncated.edf"
        truncated.write_bytes(self.edf.read_bytes()[:-1000])
        with self.assertRaises(ValueError):
            read_edf_channels(truncated, ["EKG"])

    def test_read_nsrr_stages_merges_n3_and_n4_and_skips_other_events(self):
        stages = read_nsrr_stages(self.xml, N_EPOCHS + 1)
        self.assertEqual(stages.tolist(), [0, 2, 3, -1, -1])

    def test_sample_shapes_and_padding(self):
        samples = self._task()(self._patient())
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["ecg"].shape, (6, 64))
        self.assertEqual(sample["thx"].shape, (6, 16))
        self.assertEqual(sample["ecg"].dtype, np.float32)
        recorded = sample["ecg"][:N_EPOCHS]
        self.assertAlmostEqual(float(recorded.mean()), 0.0, places=4)
        self.assertAlmostEqual(float(recorded.std()), 1.0, places=3)
        self.assertTrue((sample["ecg"][N_EPOCHS:] == 0).all())

    def test_four_and_five_class_labels(self):
        four = self._task()(self._patient())[0]["label"]
        self.assertEqual(four.tolist(), [0, 1, 2, -1, -1, -1])
        five = self._task(n_classes=5)(self._patient())[0]["label"]
        self.assertEqual(five.tolist(), [0, 2, 3, -1, -1, -1])

    def test_nights_are_cut_to_max_epochs(self):
        sample = self._task(max_epochs=2)(self._patient())[0]
        self.assertEqual(sample["abd"].shape, (2, 16))
        self.assertEqual(sample["label"].tolist(), [0, 1])

    def test_missing_and_flat_channels_are_nan(self):
        rng = np.random.default_rng(1)
        night = _night(rng, channels=("EKG", "Thor"))
        night["Thor"][:] = 0.0
        edf = self.root / "partial.edf"
        _write_edf(edf, night, RATES)
        sample = self._task()(self._patient(edf))[0]
        self.assertTrue(np.isfinite(sample["ecg"]).all())
        for signal in ("ppg", "abd", "thx"):
            self.assertTrue(np.isnan(sample[signal]).all(), signal)

    def test_night_without_signals_or_scores_is_skipped(self):
        rng = np.random.default_rng(2)
        edf = self.root / "eeg_only.edf"
        _write_edf(edf, _night(rng, channels=("EEG1",)), RATES)
        with self.assertLogs("pyhealth.tasks.multi_signal_sleep_staging", "WARNING"):
            self.assertEqual(self._task()(self._patient(edf)), [])
        with self.assertLogs("pyhealth.tasks.multi_signal_sleep_staging", "WARNING"):
            samples = self._task(min_scored_epochs=4)(self._patient())
        self.assertEqual(samples, [])

    def test_schema_follows_signals(self):
        task = self._task(signals=("ecg", "thx"))
        self.assertEqual(task.input_schema, {"ecg": "tensor", "thx": "tensor"})
        sample = task(self._patient())[0]
        self.assertNotIn("ppg", sample)

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            MultiSignalSleepStaging(signals=())
        with self.assertRaises(ValueError):
            MultiSignalSleepStaging(n_classes=3)
        with self.assertRaises(ValueError):
            MultiSignalSleepStaging(signals=("eog",))


if __name__ == "__main__":
    unittest.main()
