"""Tests for MultiSignalSleepStaging on NSRRSleepDataset.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign

All data is synthetic: tiny EDF and NSRR XML files, in the MESA layout,
written to a temporary directory.
"""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from pyhealth.datasets import NSRRSleepDataset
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


def _write_profusion(path: Path, codes: list[int]):
    """Writes a profusion XML file with one stage code per epoch."""
    stages = "".join(f"<SleepStage>{c}</SleepStage>" for c in codes)
    path.write_text(
        '<?xml version="1.0" encoding="UTF-8"?><CMPStudyConfig>'
        "<EpochLength>30</EpochLength><ScoredEvents></ScoredEvents>"
        f"<SleepStages>{stages}</SleepStages></CMPStudyConfig>"
    )


def _write_nsrr(path: Path, stages: list[tuple[str, float, float]]):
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


CODES = [0, 2, 4, 9]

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
    xml_dir = root / "polysomnography" / "annotations-events-profusion"
    edf_dir.mkdir(parents=True)
    xml_dir.mkdir(parents=True)
    for i in range(1, n_nights + 1):
        _write_edf(edf_dir / f"mesa-sleep-{i:04d}.edf", _night(rng), RATES)
        _write_profusion(xml_dir / f"mesa-sleep-{i:04d}-profusion.xml", CODES)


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
            / "annotations-events-profusion"
            / "mesa-sleep-0001-profusion.xml"
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _patient(self, edf=None):
        event = SimpleNamespace(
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

    def test_read_profusion_stages_merges_n3_and_n4_and_skips_unscored(self):
        stages = read_nsrr_stages(self.xml, N_EPOCHS + 1)
        self.assertEqual(stages.tolist(), [0, 2, 3, -1, -1])

    def test_read_nsrr_stages_merges_n3_and_n4_and_skips_other_events(self):
        xml = self.root / "mesa-sleep-0001-nsrr.xml"
        _write_nsrr(xml, STAGES)
        stages = read_nsrr_stages(xml, N_EPOCHS + 1)
        self.assertEqual(stages.tolist(), [0, 2, 3, -1, -1])

    def test_sample_shapes_and_padding(self):
        samples = self._task()(self._patient())
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["record_id"], "mesa-sleep-0001")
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

    def test_unreadable_nights_are_skipped_with_a_warning(self):
        truncated = self.root / "truncated_night.edf"
        truncated.write_bytes(self.edf.read_bytes()[:-1000])
        malformed = self.root / "malformed.xml"
        malformed.write_text("<CMPStudyConfig><SleepStages>")
        good = SimpleNamespace(signal_file=str(self.edf), label_file=str(self.xml))
        bad = [
            SimpleNamespace(signal_file=str(truncated), label_file=str(self.xml)),
            SimpleNamespace(signal_file=str(self.edf), label_file=str(malformed)),
            SimpleNamespace(
                signal_file=str(self.root / "absent.edf"), label_file=str(self.xml)
            ),
        ]
        patient = SimpleNamespace(patient_id="0001", get_events=lambda: [*bad, good])
        with self.assertLogs(
            "pyhealth.tasks.multi_signal_sleep_staging", "WARNING"
        ) as logs:
            samples = self._task()(patient)
        self.assertEqual(len(samples), 1)
        self.assertEqual(sum("Skipping" in m for m in logs.output), 3)

    def test_unknown_record_count_is_read_from_the_file_size(self):
        edf = self.root / "unknown_count.edf"
        data = bytearray(self.edf.read_bytes())
        data[236:244] = b"-1      "
        edf.write_bytes(bytes(data))
        channels = read_edf_channels(edf, ["Thor"])
        self.assertEqual(len(channels["Thor"][0]), N_EPOCHS * 30 * 32)

    def test_stage_files_with_other_epoch_lengths_are_rejected(self):
        xml = self.root / "epoch20-profusion.xml"
        xml.write_text(
            "<CMPStudyConfig><EpochLength>20</EpochLength>"
            "<SleepStages><SleepStage>0</SleepStage></SleepStages>"
            "</CMPStudyConfig>"
        )
        with self.assertRaises(ValueError):
            read_nsrr_stages(xml, N_EPOCHS)

    def test_night_whose_signals_are_all_flat_is_skipped_with_a_warning(self):
        night = {"EKG": np.zeros(N_EPOCHS * 30 * RATES["EKG"])}
        edf = self.root / "flat.edf"
        _write_edf(edf, night, RATES)
        with self.assertLogs("pyhealth.tasks.multi_signal_sleep_staging", "WARNING"):
            self.assertEqual(self._task()(self._patient(edf)), [])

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
        with self.assertRaises(ValueError):
            MultiSignalSleepStaging(min_scored_epochs=0)


class TestOnNSRRSleepDataset(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.root = Path(self._tmp.name)
        _write_root(self.root, n_nights=2)

    def tearDown(self):
        self._tmp.cleanup()

    def test_task_runs_on_nsrr_sleep_dataset(self):
        dataset = NSRRSleepDataset(
            root=str(self.root),
            cohort="mesa",
            cache_dir=str(self.root / "cache"),
        )
        task = MultiSignalSleepStaging(
            samples_per_epoch=SAMPLES_PER_EPOCH, max_epochs=6
        )
        samples = dataset.set_task(task)
        self.assertEqual(len(samples), 2)
        self.assertEqual(tuple(samples[0]["ecg"].shape), (6, 64))
        self.assertEqual(samples[0]["label"].tolist(), [0, 1, 2, -1, -1, -1])


if __name__ == "__main__":
    unittest.main()
