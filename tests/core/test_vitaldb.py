"""Offline tests of the VitalDB dataset and hypotension task; no real records.

Contributor: Md Ahsan Karim.
Three synthetic cases of two subjects are written at test time, with scripted
arterial pressure, so every label is known in advance. The same checks run
twice: once against a small stand-in for the reader, which needs nothing
installed, and once against the real ``vitaldb`` package, which parses the
recording format itself. The stand-in covers the logic of this module; only the
second pair of runs covers the file format.
"""

from __future__ import annotations

import contextlib
import importlib.util
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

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


class _FakeTrack:
    """One track of the stand-in reader: its records and its sampling rate."""

    def __init__(self, recs: list[dict], srate: float | None) -> None:
        self.recs = recs
        self.srate = srate


class _FakeVitalFile:
    """A stand-in for ``vitaldb.VitalFile`` over a plain ``.npz`` file.

    It implements only what this module asks of a recording: the tracks with
    their records and rates, and ``to_numpy``, which samples one track at a
    fixed interval from ``dtstart`` and leaves gaps as NaN. The on-disk layout
    is not the real ``.vital`` format, so it proves nothing about parsing; it
    exercises the windowing, labelling and resampling around it.
    """

    def __init__(self, path: str | None = None, track_names=None) -> None:
        self.dtstart = 0.0
        self.trks: dict[str, _FakeTrack] = {}
        if path is None:
            return
        with np.load(path) as data:
            self.dtstart = float(data["dtstart"])
            for i, name in enumerate(str(n) for n in data["tracks"]):
                if track_names is not None and name not in track_names:
                    continue
                rate = float(data[f"t{i}|srate"])
                self.trks[name] = _FakeTrack(
                    [
                        {"dt": float(t), "val": v if rate else float(v)}
                        for t, v in zip(data[f"t{i}|dt"], data[f"t{i}|val"])
                    ],
                    rate or None,
                )

    def add_track(self, name: str, recs: list[dict], srate: float | None = None):
        """Adds one track, like the real reader's method of the same name."""
        self.trks[name] = _FakeTrack(recs, srate)

    def to_vital(self, path: str) -> None:
        """Writes the tracks to ``path``, whatever its extension."""
        arrays: dict[str, np.ndarray] = {
            "dtstart": np.array(self.dtstart),
            "tracks": np.array(list(self.trks)),
        }
        for i, track in enumerate(self.trks.values()):
            arrays[f"t{i}|dt"] = np.array([r["dt"] for r in track.recs], dtype=float)
            arrays[f"t{i}|val"] = np.array([r["val"] for r in track.recs])
            arrays[f"t{i}|srate"] = np.array(float(track.srate or 0.0))
        # A file object, because np.savez would otherwise append ".npz".
        with open(path, "wb") as handle:
            np.savez(handle, **arrays)

    def to_numpy(self, track_names, interval: float) -> np.ndarray:
        """Samples one track at ``interval`` seconds, with NaN where it is silent."""
        track = self.trks[track_names[0]]
        rate = track.srate or 1.0
        ends = [
            r["dt"] + np.atleast_1d(r["val"]).size / rate - self.dtstart
            for r in track.recs
        ]
        out = np.full((int(np.ceil(max(ends) / interval)), 1), np.nan)
        for record in track.recs:
            values = np.atleast_1d(record["val"]).astype(float)
            start = round((record["dt"] - self.dtstart) / interval)
            room = max(0, min(len(values), len(out) - start))
            out[start : start + room, 0] = values[:room]
        return out


@contextlib.contextmanager
def _fake_reader():
    """Makes ``from vitaldb import VitalFile`` give the stand-in instead."""
    module = types.ModuleType("vitaldb")
    module.VitalFile = _FakeVitalFile
    with mock.patch.dict(sys.modules, {"vitaldb": module}):
        yield


def _pressure() -> np.ndarray:
    """MAP every 2 s: 80 mmHg, except 55 mmHg from 300 s to 400 s."""
    times = np.arange(0, DURATION, 2.0)
    return np.where((times >= 300) & (times <= 400), 55.0, 80.0)


def _write_case(path: Path, pressure: np.ndarray | None, reader=None) -> None:
    if reader is None:
        from vitaldb import VitalFile

        reader = VitalFile
    recording = reader()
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
            {"min_map_coverage": -0.1},
            {"min_map_coverage": 1.1},
        ):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                IntraoperativeHypotensionPrediction(**kwargs)


class _DatasetAndTaskTests:
    """The checks that read a recording, run against whichever reader is set.

    ``reader`` is the class that writes and reads the synthetic cases, and
    ``context`` is what makes the task import it.
    """

    reader: type | None = None
    context = staticmethod(contextlib.nullcontext)

    @classmethod
    def setUpClass(cls):
        cls.enter = cls.context()
        cls.enter.__enter__()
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

        files = cls.root / "vital_files"
        _write_case(files / "0001.vital", _pressure(), cls.reader)
        _write_case(files / "0002.vital", None, cls.reader)
        _write_case(files / "0003.vital", np.full(310, 80.0), cls.reader)

        cls.dataset = VitalDBDataset(root=cls.root, cache_dir=cls.tmp / "cache")
        # Pays one-time import and indexing costs here, not in the first test.
        cls.samples = IntraoperativeHypotensionPrediction(**TASK_ARGS)(
            cls.dataset.get_patient("10")
        )

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)
        cls.enter.__exit__(None, None, None)

    def _samples_for(self, pressure: np.ndarray, **kwargs) -> dict[float, int]:
        """Labels by prediction time for a case with the given MAP readings."""
        path = self.tmp / f"{self.id()}.vital"
        _write_case(path, pressure, self.reader)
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

    def test_horizon_coverage_rule_can_be_turned_off(self):
        pressure = _pressure()
        pressure[165:310] = 0.0  # the event is cut off at 330 s, then no MAP
        # The rule drops windows with over 12 s of the gap in their horizon.
        self.assertEqual(
            self._samples_for(pressure, min_duration=20),
            {40: 0, 70: 0, 100: 0, 130: 0, 160: 0, 190: 1, 220: 1},
        )
        self.assertEqual(
            self._samples_for(pressure, min_duration=20, min_map_coverage=0),
            {40: 0, 70: 0, 100: 0, 130: 0, 160: 0, 190: 1, 220: 1, 250: 1, 280: 1},
        )
        # Too short to count once it is cut off, so the event is labeled 0.
        hidden = self._samples_for(pressure, min_map_coverage=0)
        self.assertEqual(hidden[280], 0)

    def test_events_after_the_operation_count(self):
        event = {
            "vital_file": str(self.root / "vital_files" / "0001.vital"),
            "caseid": "1",
            "opstart": 0,
            "opend": 250,
        }
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        labels = {s["prediction_time"]: s["label"] for s in task._process_case(event)}
        # The event starts at 300 s, 50 s after the end of the operation.
        self.assertEqual(max(labels), 220)
        self.assertEqual(labels[220], 1)

    def test_no_pressure_during_the_operation_warns(self):
        event = {
            "vital_file": str(self.root / "vital_files" / "0001.vital"),
            "caseid": "1",
            "opstart": DURATION + 1000,
            "opend": DURATION + 2000,
        }
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        with self.assertLogs(
            "pyhealth.tasks.intraoperative_hypotension", "WARNING"
        ) as logs:
            self.assertEqual(task._process_case(event), [])
        self.assertIn("CASE_START", logs.output[0])

    def test_unreadable_recording_is_skipped_with_a_warning(self):
        if self.reader is not None:
            self.skipTest("the stand-in reader does not parse the recording format")
        path = self.tmp / "damaged.vital"
        path.write_bytes(b"not a gzip file at all")
        event = {"vital_file": str(path), "caseid": "9", "opstart": 0, "opend": 600}
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        with self.assertLogs("pyhealth.tasks.intraoperative_hypotension", "WARNING"):
            self.assertEqual(task._process_case(event), [])

    def test_missing_operation_times_give_no_samples(self):
        task = IntraoperativeHypotensionPrediction(**TASK_ARGS)
        path = self.root / "vital_files" / "0001.vital"
        for start, end in (
            (float("nan"), 600),
            (0, float("nan")),
            (0, float("inf")),
            (None, 600),
            (0, None),
            ("", 600),
        ):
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


class TestWithStandInReader(_DatasetAndTaskTests, unittest.TestCase):
    """Runs everywhere: the logic of this module, without the real format."""

    reader = _FakeVitalFile
    context = staticmethod(_fake_reader)


@unittest.skipUnless(
    importlib.util.find_spec("vitaldb"),
    "vitaldb not installed; run `pip install vitaldb`",
)
class TestWithRealReader(_DatasetAndTaskTests, unittest.TestCase):
    """Runs the same checks through the real reader and the real format."""


if __name__ == "__main__":
    unittest.main()
