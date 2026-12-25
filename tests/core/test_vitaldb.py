"""Offline tests of the VitalDB dataset and hypotension task; no real records.

Contributor: Md Ahsan Karim.
Three synthetic cases of two subjects are written as ``.vital`` files at test
time. Their arterial pressure is scripted, so every label is known in advance.
"""

from __future__ import annotations

import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import pyhealth.datasets.vitaldb as vitaldb_module
from pyhealth.datasets import VitalDBDataset
from pyhealth.tasks import IntraoperativeHypotensionPrediction
from pyhealth.tasks.intraoperative_hypotension import (
    CASE_START,
    find_hypotensive_events,
)

FS = 100
DURATION = 620
WAVE_START = 5  # like real recordings, no track starts exactly at the case start
PLETH = "SNUADC/PLETH"
MBP = "Solar8000/ART_MBP"
CONFIG = Path(vitaldb_module.__file__).parent / "configs" / "vitaldb.yaml"
# Short windows keep the synthetic recordings small.
TASK_ARGS = {"window": 10, "stride": 30, "horizon": 120, "target_fs": 50}


def _pressure() -> np.ndarray:
    """MAP every 2 s: 80 mmHg, except 55 mmHg from 300 s to 400 s."""
    times = np.arange(0, DURATION, 2.0)
    return np.where((times >= 300) & (times <= 400), 55.0, 80.0)


def _write_case(path: Path, pressure: np.ndarray | None) -> None:
    from vitaldb import VitalFile

    recording = VitalFile()
    recording.dtstart = CASE_START
    wave = 40 + 10 * np.sin(2 * np.pi * np.arange(DURATION * FS) / FS)
    recording.add_track(
        PLETH,
        [
            {
                "dt": CASE_START + s,
                "val": wave[s * FS : (s + 1) * FS].astype(np.float32),
            }
            for s in range(WAVE_START, DURATION)
        ],
        srate=FS,
    )
    if pressure is not None:
        recording.add_track(
            MBP,
            [
                {"dt": CASE_START + 2.0 * i, "val": float(v)}
                for i, v in enumerate(pressure)
                if 2.0 * i >= WAVE_START
            ],
        )
    recording.to_vital(str(path))


class TestFindHypotensiveEvents(unittest.TestCase):
    def test_short_dips_are_not_events(self):
        times = np.arange(0, 200, 2.0)
        values = np.where((times >= 50) & (times < 100), 60.0, 80.0)
        self.assertEqual(find_hypotensive_events(times, values), [])
        self.assertEqual(
            find_hypotensive_events(times, values, min_duration=40), [(50.0, 98.0)]
        )

    def test_threshold_is_exclusive(self):
        times = np.arange(0, 200, 2.0)
        self.assertEqual(find_hypotensive_events(times, np.full(100, 65.0)), [])

    def test_missing_readings_end_an_event(self):
        times = np.concatenate([np.arange(0, 50, 2.0), np.arange(80, 130, 2.0)])
        values = np.full(len(times), 50.0)
        self.assertEqual(find_hypotensive_events(times, values), [])
        self.assertEqual(
            find_hypotensive_events(times, values, max_gap=40), [(0.0, 128.0)]
        )

    def test_no_readings(self):
        self.assertEqual(find_hypotensive_events(np.array([]), np.array([])), [])


class TestTaskConfig(unittest.TestCase):
    def test_rejects_bad_arguments(self):
        for kwargs in (
            {"signal_tracks": []},
            {"signal_tracks": PLETH},
            {"window": 0},
            {"horizon": -1},
            {"min_coverage": 0},
            {"min_coverage": 1.1},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                IntraoperativeHypotensionPrediction(**kwargs)


@unittest.skipUnless(
    importlib.util.find_spec("vitaldb"),
    "vitaldb not installed; run `pip install vitaldb`",
)
class TestVitalDBDatasetAndTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.root = cls.tmp / "vitaldb"
        (cls.root / "vital_files").mkdir(parents=True)

        # Subject 10 has cases 1 and 2, subject 20 has cases 3 and 4. Case 2 has
        # no arterial line; the recording of case 4 is not downloaded.
        columns = yaml.safe_load(CONFIG.read_text())["tables"]["cases"]["attributes"]
        cases = pd.DataFrame(
            {"caseid": [1, 2, 3, 4], "subjectid": [10, 10, 20, 20], "age": "50"}
        )
        cases["age"] = ["50", "51", ">89", ">89"]
        cases["opstart"], cases["opend"] = 0, DURATION
        for column in columns:
            if column not in cases and column != "vital_file":
                cases[column] = ""
        # The real file starts with a byte order mark.
        cases.to_csv(cls.root / "clinical_data.csv", index=False, encoding="utf-8-sig")

        _write_case(cls.root / "vital_files" / "0001.vital", _pressure())
        _write_case(cls.root / "vital_files" / "0002.vital", None)
        _write_case(cls.root / "vital_files" / "0003.vital", np.full(310, 80.0))

        cls.dataset = VitalDBDataset(root=cls.root, cache_dir=cls.tmp / "cache")
        # Pays one-time import and indexing costs here, not in the first test.
        cls.samples = IntraoperativeHypotensionPrediction(**TASK_ARGS)(
            cls.dataset.get_patient("10")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _samples_for(self, pressure: np.ndarray, **kwargs) -> dict[float, int]:
        """Labels by prediction time for a case with the given MAP readings."""
        path = self.tmp / f"{self.id()}.vital"
        _write_case(path, pressure)
        event = {"vital_file": str(path), "caseid": "9", "opstart": 0}
        event["opend"] = DURATION
        task = IntraoperativeHypotensionPrediction(**{**TASK_ARGS, **kwargs})
        return {s["prediction_time"]: s["label"] for s in task._process_case(event)}

    def test_missing_clinical_data_raises(self):
        with self.assertRaises(FileNotFoundError):
            VitalDBDataset(root=self.root / "vital_files", cache_dir=self.tmp / "c")

    def test_operations_are_grouped_by_subject(self):
        self.assertEqual(sorted(self.dataset.unique_patient_ids), ["10", "20"])
        events = self.dataset.get_patient("20").get_events(event_type="cases")
        self.assertEqual([str(e["caseid"]) for e in events], ["3", "4"])
        self.assertEqual(events[0]["age"], ">89")
        self.assertTrue(events[0]["vital_file"].endswith("0003.vital"))
        self.assertIsNone(events[1]["vital_file"])

    def test_new_recordings_get_a_new_cache(self):
        root = self.tmp / "grown"
        shutil.copytree(self.root, root)
        before = VitalDBDataset(root=root, cache_dir=self.tmp / "c2")
        shutil.copy(
            root / "vital_files" / "0003.vital", root / "vital_files" / "0004.vital"
        )
        after = VitalDBDataset(root=root, cache_dir=self.tmp / "c2")
        self.assertNotEqual(before.cache_dir, after.cache_dir)
        events = after.get_patient("20").get_events(event_type="cases")
        self.assertIsNotNone(events[1]["vital_file"])

    def test_labels_follow_the_scripted_event(self):
        labels = {s["prediction_time"]: s["label"] for s in self.samples}
        # Windows end at 10, 40, ... The first lacks half of its waveform. The
        # event starts at 300 s, so it is within 120 s of the windows ending at
        # 190 to 280. Those ending at 310 to 400 are already hypotensive, and
        # from 520 the horizon passes the end of the recording.
        expected = {t: 0 for t in (40, 70, 100, 130, 160, 430, 460, 490)}
        expected.update({t: 1 for t in (190, 220, 250, 280)})
        self.assertEqual(labels, expected)

    def test_sample_contents(self):
        sample = self.samples[0]
        self.assertEqual(sample["signal"].shape, (500, 1))
        self.assertEqual(sample["signal"].dtype, np.float32)
        self.assertEqual((sample["patient_id"], sample["case_id"]), ("10", "1"))
        self.assertEqual(sample["current_map"], 80.0)
        # The 1 Hz test wave survives resampling, including at the edges.
        times = np.arange(500) / 50
        np.testing.assert_allclose(
            sample["signal"][:, 0], 40 + 10 * np.sin(2 * np.pi * times), atol=0.5
        )

    def test_implausible_pressure_is_ignored(self):
        pressure = _pressure()
        pressure[100:104] = -50.0  # zeroing the arterial line
        self.assertEqual(
            self._samples_for(pressure),
            {s["prediction_time"]: s["label"] for s in self.samples},
        )

    def test_windows_without_enough_pressure_are_skipped(self):
        pressure = np.full(310, 80.0)
        pressure[100:150] = 0.0  # no valid MAP from 200 s to 298 s
        times = set(self._samples_for(pressure))
        # Skipped: horizons that overlap the gap by more than 12 s, and
        # prediction times inside the gap.
        self.assertEqual(times, {40, 70, 310, 340, 370, 400, 430, 460, 490})

    def test_unreadable_recording_is_skipped_with_a_warning(self):
        path = self.tmp / "damaged.vital"
        path.write_bytes(b"not a gzip file at all")
        event = {"vital_file": str(path), "caseid": "9", "opstart": 0, "opend": 600}
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        with self.assertLogs("pyhealth.tasks.intraoperative_hypotension", "WARNING"):
            self.assertEqual(task._process_case(event), [])

    def test_missing_operation_times_give_no_samples(self):
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        path = self.root / "vital_files" / "0001.vital"
        for start, end in ((float("nan"), 600), (0, float("nan")), (0, float("inf"))):
            event = {
                "vital_file": str(path),
                "caseid": "1",
                "opstart": start,
                "opend": end,
            }
            with self.subTest(start=start, end=end):
                self.assertEqual(task._process_case(event), [])

    def test_missing_track_gives_no_samples(self):
        self.assertEqual({s["case_id"] for s in self.samples}, {"1"})
        task = IntraoperativeHypotensionPrediction(["SNUADC/ART"], **TASK_ARGS)
        self.assertEqual(task(self.dataset.get_patient("10")), [])

    def test_set_task(self):
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        samples = self.dataset.set_task(task)
        self.assertEqual(
            {samples[i]["patient_id"] for i in range(len(samples))}, {"10", "20"}
        )
        self.assertEqual(tuple(samples[0]["signal"].shape), (500, 1))
        self.assertEqual(sum(int(s["label"]) for s in samples), 4)


if __name__ == "__main__":
    unittest.main()
