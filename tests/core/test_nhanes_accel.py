"""Tests for NHANESAccelDataset.

Contributors:
    Srihas Rao (NetID: srao57)
    Deepak Salian (NetID: dsali5)
    Arjit Bose (NetID: arjit2)

Paper (reproduced):
    Song, Yin, et al. "MotionAge: A Deep Learning Framework for Biological
    Age Prediction from Wearable Activity." MLHC 2026.
    https://openreview.net/pdf?id=xGw1o9acWa

All data is synthetic: small arrays built in memory, CSV and zipped XPORT
files, and a fixed-width mortality file for a handful of made-up
participants, written to a temporary folder. No real NHANES file is read.
"""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from pyhealth.datasets import NHANESAccelDataset
from pyhealth.datasets import nhanes_accel as na

MINUTES_PER_DAY = 1440
ZIP_FIXTURES = Path(__file__).resolve().parents[2] / "test-resources/core/nhanes-accel"


def _minute_rows(
    seqn: int,
    counts: list[float] | np.ndarray,
    paxday: int = 1,
    first_paxn: int = 1,
    paxstat: int | np.ndarray = 1,
    paxcal: int | np.ndarray = 1,
) -> pd.DataFrame:
    """Builds PAXRAW-style rows for one participant, starting at midnight."""
    counts = np.asarray(counts, dtype=float)
    paxn = np.arange(first_paxn, first_paxn + counts.size)
    clock = paxn - 1  # Minutes since midnight of ``paxday`` (PAXN 1 = 00:00).
    return pd.DataFrame(
        {
            "SEQN": seqn,
            "PAXSTAT": paxstat,
            "PAXCAL": paxcal,
            "PAXDAY": (paxday - 1 + clock // MINUTES_PER_DAY) % 7 + 1,
            "PAXN": paxn,
            "PAXHOUR": (clock % MINUTES_PER_DAY) // 60,
            "PAXMINUT": clock % 60,
            "PAXINTEN": counts,
        }
    )


def _mortality_line(
    seqn: int, eligstat: int, mortstat: int | None, permth: int | None
) -> str:
    """Formats one line of the NCHS fixed-width linked mortality file."""
    mort = "." if mortstat is None else str(mortstat)
    months = "  ." if permth is None else f"{permth:>3}"
    line = f"{seqn:<14}{eligstat}{mort}"
    return line.ljust(42) + months + months


def _active_day(seed: int) -> np.ndarray:
    """One day of counts with a 2-hour zero block (non-wear) at 01:00."""
    rng = np.random.default_rng(seed)
    counts = rng.integers(200, 2000, MINUTES_PER_DAY).astype(float)
    counts[60:180] = 0.0
    return counts


def write_synthetic_nhanes(root: Path, cycles: tuple[str, ...] = ("c",)) -> None:
    """Writes tiny raw NHANES files (CSV plus mortality .dat) under ``root``.

    For each cycle, participants (``SEQN`` offset by 10000 for cycle D):

    * 1001: age 65, male, worn all day except a 2-hour non-wear block;
      died at 30 months.
    * 1002: age 45, female, no BMI, one questionable minute; alive.
    * 1003: age 12, dropped (too young).
    * 1004: age 50, ineligible for mortality linkage, dropped.
    * 1005: age 70, no accelerometer rows, dropped.
    * 1006: age 30, every minute out of calibration, dropped.
    """
    for suffix in cycles:
        base = 0 if suffix == "c" else 10000
        years = "2003_2004" if suffix == "c" else "2005_2006"
        ids = [base + i for i in range(1001, 1007)]
        pd.DataFrame(
            {
                "SEQN": ids,
                "RIDAGEYR": [65, 45, 12, 50, 70, 30],
                "RIAGENDR": [1, 2, 1, 2, 1, 2],
                "RIDRETH1": [3, 3, 1, 4, 3, 2],  # An extra column, ignored.
            }
        ).to_csv(root / f"DEMO_{suffix.upper()}.csv", index=False)
        pd.DataFrame(
            {"SEQN": ids, "BMXBMI": [27.5, None, 18.0, 31.2, 24.0, 22.1]}
        ).to_csv(root / f"bmx_{suffix}.csv", index=False)

        stat_1002 = np.ones(MINUTES_PER_DAY, dtype=int)
        stat_1002[600] = 2
        rows = [
            _minute_rows(ids[0], _active_day(1)),
            _minute_rows(ids[1], _active_day(2), paxday=3, paxstat=stat_1002),
            _minute_rows(ids[2], _active_day(3)),
            _minute_rows(ids[3], _active_day(4)),
            _minute_rows(ids[5], _active_day(6), paxcal=2),
        ]
        pd.concat(rows, ignore_index=True).to_csv(
            root / f"PAXRAW_{suffix.upper()}.csv", index=False
        )

        lines = [
            _mortality_line(ids[0], 1, 1, 30),
            _mortality_line(ids[1], 1, 0, 180),
            _mortality_line(ids[2], 3, None, None),
            _mortality_line(ids[3], 3, None, None),
            _mortality_line(ids[4], 1, 0, 170),
            _mortality_line(ids[5], 1, 0, 175),
        ]
        (root / f"NHANES_{years}_MORT_2019_PUBLIC.dat").write_text(
            "\n".join(lines) + "\n"
        )


class TestChoiNonwear(unittest.TestCase):
    """The Choi et al. (2011) non-wear rule."""

    def test_long_zero_run_is_nonwear(self) -> None:
        counts = np.r_[np.full(10, 50.0), np.zeros(120), np.full(10, 50.0)]
        flags = na._choi_nonwear(counts)
        self.assertTrue(flags[10:130].all())
        self.assertFalse(flags[:10].any() or flags[130:].any())

    def test_short_zero_run_is_worn(self) -> None:
        counts = np.r_[np.full(5, 50.0), np.zeros(89), np.full(5, 50.0)]
        self.assertFalse(na._choi_nonwear(counts).any())

    def test_threshold_is_a_parameter(self) -> None:
        counts = np.r_[np.full(5, 50.0), np.zeros(60), np.full(5, 50.0)]
        self.assertFalse(na._choi_nonwear(counts).any())
        self.assertTrue(na._choi_nonwear(counts, min_minutes=60)[5:65].all())

    def test_allowed_interruption_stays_nonwear(self) -> None:
        counts = np.r_[np.zeros(40), [5.0, 7.0], np.zeros(50)]
        self.assertTrue(na._choi_nonwear(counts).all())

    def test_long_interruption_breaks_period(self) -> None:
        counts = np.r_[np.zeros(60), [5.0, 7.0, 9.0], np.zeros(60)]
        self.assertFalse(na._choi_nonwear(counts).any())

    def test_interruption_without_zero_window_breaks_period(self) -> None:
        counts = np.r_[np.zeros(80), [5.0], np.zeros(10), [5.0], np.zeros(100)]
        flags = na._choi_nonwear(counts)
        self.assertFalse(flags[:80].any())  # 80 zero minutes alone: worn.
        self.assertTrue(flags[92:].all())  # The last 100 zeros: non-wear.

    def test_empty(self) -> None:
        self.assertEqual(na._choi_nonwear(np.zeros(0)).size, 0)


class TestMinutesToEpochs(unittest.TestCase):
    """Turning one participant's minutes into 5-minute epochs."""

    def test_epoch_values(self) -> None:
        counts = [10, 20, 30, 40, 50, 0, 0, 100, 0, 0]
        epochs = na._minutes_to_epochs(_minute_rows(1, counts))
        self.assertEqual(len(epochs), 2)
        self.assertEqual(epochs["wear_minutes"].tolist(), [5, 5])
        self.assertAlmostEqual(float(epochs["activity"].iloc[0]), 30.0)
        self.assertAlmostEqual(float(epochs["activity"].iloc[1]), 20.0)
        self.assertEqual(epochs["wear_fraction"].tolist(), [1.0, 1.0])

    def test_invalid_and_missing_minutes_are_not_worn(self) -> None:
        stat = np.array([1, 2, 1, 1, 1])
        cal = np.array([1, 1, 9, 1, 1])
        rows = _minute_rows(1, [10, 10, 10, 10, 10], paxstat=stat, paxcal=cal)
        rows = pd.concat([rows, _minute_rows(1, [40], first_paxn=10)])  # Gap.
        epochs = na._minutes_to_epochs(rows)
        self.assertEqual(epochs["wear_minutes"].tolist(), [3, 1])
        self.assertAlmostEqual(float(epochs["wear_fraction"].iloc[0]), 0.6)
        self.assertAlmostEqual(float(epochs["activity"].iloc[1]), 40.0)

    def test_nonwear_epochs_have_zero_activity(self) -> None:
        epochs = na._minutes_to_epochs(_minute_rows(1, _active_day(0)))
        nonwear = epochs.iloc[12:36]  # 01:00 to 03:00.
        self.assertTrue((nonwear["wear_minutes"] == 0).all())
        self.assertTrue((nonwear["activity"] == 0).all())
        self.assertTrue((epochs.iloc[36:]["wear_minutes"] == 5).all())

    def test_time_of_day_and_rollover(self) -> None:
        # Starts Saturday 23:50 (PAXDAY 7) and runs past midnight.
        rows = _minute_rows(1, np.full(20, 50.0))
        rows["PAXDAY"] = [7] * 10 + [1] * 10
        rows["PAXHOUR"] = [23] * 10 + [0] * 10
        rows["PAXMINUT"] = list(range(50, 60)) + list(range(10))
        epochs = na._minutes_to_epochs(rows)
        self.assertEqual(epochs["day_of_week"].tolist(), [6, 6, 0, 0])
        self.assertEqual(epochs["hour"].tolist(), [23, 23, 0, 0])
        steps = epochs["timestamp"].diff().iloc[1:]
        self.assertEqual(steps.dt.total_seconds().tolist(), [300.0] * 3)
        self.assertEqual(epochs["timestamp"].iloc[0].day_name(), "Saturday")

    def test_no_valid_minute(self) -> None:
        self.assertIsNone(na._minutes_to_epochs(_minute_rows(1, [5, 5], paxcal=2)))

    def test_repeated_paxn(self) -> None:
        rows = pd.concat([_minute_rows(1, [5]), _minute_rows(1, [5])])
        with self.assertRaises(ValueError):
            na._minutes_to_epochs(rows)


class TestRawFiles(unittest.TestCase):
    """Finding, reading and joining the raw files."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        write_synthetic_nhanes(self.root)

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def test_find_files_case_insensitive(self) -> None:
        cycles = na._find_raw_files(self.root)
        self.assertEqual(list(cycles), ["c"])
        self.assertEqual(sorted(cycles["c"]), ["bmx", "demo", "mortality", "paxraw"])

    def test_missing_file(self) -> None:
        (self.root / "bmx_c.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "bmx"):
            na._find_raw_files(self.root)

    def test_no_cycle(self) -> None:
        (self.root / "DEMO_C.csv").unlink()
        with self.assertRaisesRegex(FileNotFoundError, "DEMO_C"):
            na._find_raw_files(self.root)

    def test_duplicate_file(self) -> None:
        (self.root / "copy").mkdir()
        shutil.copy(self.root / "bmx_c.csv", self.root / "copy" / "BMX_C.csv")
        with self.assertRaisesRegex(ValueError, "more than one folder"):
            na._find_raw_files(self.root)

    def test_missing_column(self) -> None:
        pd.DataFrame({"SEQN": [1], "RIDAGEYR": [50]}).to_csv(
            self.root / "DEMO_C.csv", index=False
        )
        with self.assertRaisesRegex(ValueError, "RIAGENDR"):
            na._read_table(self.root / "DEMO_C.csv", na._DEMO_COLUMNS)

    def test_zipped_xpt_table(self) -> None:
        shutil.copy(ZIP_FIXTURES / "DEMO_C.zip", self.root)
        path = na._find_raw_files(self.root)["c"]["demo"]
        self.assertEqual(path.name, "DEMO_C.zip")
        frame = na._read_table(path, na._DEMO_COLUMNS)
        self.assertEqual(frame.values.tolist(), [[1001, 65, 1], [1002, 45, 2]])

    def test_zipped_xpt_across_chunks(self) -> None:
        shutil.copy(ZIP_FIXTURES / "PAXRAW_C.zip", self.root)
        path = na._find_raw_files(self.root)["c"]["paxraw"]
        self.assertEqual(path.name, "PAXRAW_C.zip")
        rows = na._iter_participant_minutes(path, {1001, 1002}, chunksize=2)
        counts = [(seqn, frame["PAXINTEN"].tolist()) for seqn, frame in rows]
        self.assertEqual(counts, [(1001, [0, 10, 20]), (1002, [30, 40])])

    def test_mortality(self) -> None:
        path = self.root / "NHANES_2003_2004_MORT_2019_PUBLIC.dat"
        frame = na._read_mortality(path).set_index("SEQN")
        self.assertEqual(frame.loc[1001, "MORTSTAT"], 1)
        self.assertEqual(frame.loc[1001, "PERMTH_INT"], 30)
        self.assertEqual(frame.loc[1002, "PERMTH_EXM"], 180)
        self.assertEqual(frame.loc[1003, "ELIGSTAT"], 3)
        self.assertTrue(np.isnan(frame.loc[1003, "MORTSTAT"]))

    def test_participants(self) -> None:
        files = na._find_raw_files(self.root)["c"]
        people = na._build_participants(files, "c", min_age=18).set_index("SEQN")
        self.assertEqual(sorted(people.index), [1001, 1002, 1005, 1006])
        self.assertEqual(people.loc[1001, "cycle"], "2003-2004")
        self.assertTrue(np.isnan(people.loc[1002, "BMXBMI"]))

    def test_stream_by_participant(self) -> None:
        path = self.root / "PAXRAW_C.csv"
        keep = {1001, 1002, 1006}
        # A small chunk size forces participants to be split across chunks.
        out = list(na._iter_participant_minutes(path, keep, chunksize=700))
        self.assertEqual([seqn for seqn, _ in out], [1001, 1002, 1006])
        self.assertTrue(all(len(rows) == MINUTES_PER_DAY for _, rows in out))

    def test_unsorted_paxraw(self) -> None:
        path = self.root / "PAXRAW_C.csv"
        frame = pd.read_csv(path)
        frame.iloc[::-1].to_csv(path, index=False)
        with self.assertRaisesRegex(ValueError, "sorted by SEQN"):
            list(na._iter_participant_minutes(path, {1001}, chunksize=700))


class TestNHANESAccelDataset(unittest.TestCase):
    """The prepared tables load through BaseDataset."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp())
        cls.cache = Path(tempfile.mkdtemp())
        write_synthetic_nhanes(cls.root, cycles=("c", "d"))
        cls.dataset = NHANESAccelDataset(root=str(cls.root), cache_dir=cls.cache)
        # Build the event cache once, so each test runs quickly.
        cls.patient_ids = cls.dataset.unique_patient_ids

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root)
        shutil.rmtree(cls.cache)

    def test_patients(self) -> None:
        self.assertEqual(self.dataset.dataset_name, "nhanes_accel")
        self.assertEqual(sorted(self.patient_ids), ["1001", "1002", "11001", "11002"])

    def test_events(self) -> None:
        patient = self.dataset.get_patient("1001")
        demo = patient.get_events("demographics")
        self.assertEqual(len(demo), 1)
        self.assertEqual(int(float(demo[0].age)), 65)
        self.assertEqual(demo[0].cycle, "2003-2004")
        mortality = patient.get_events("mortality")[0]
        self.assertEqual(int(float(mortality.mortstat)), 1)
        self.assertEqual(int(float(mortality.permth_int)), 30)
        activity = patient.get_events("activity", return_df=True)
        self.assertEqual(len(activity), MINUTES_PER_DAY // 5)
        self.assertEqual(activity["activity/epoch"].to_list()[:3], [0, 1, 2])
        worn = activity["activity/wear_minutes"].to_numpy()
        self.assertTrue((worn[12:36] == 0).all())

    def test_second_cycle(self) -> None:
        demo = self.dataset.get_patient("11002").get_events("demographics")[0]
        self.assertEqual(demo.cycle, "2005-2006")

    def test_stats(self) -> None:
        self.dataset.stats()

    def test_prepared_files_are_reused(self) -> None:
        folder = self.dataset.prepared_dir
        path = folder / "nhanes_accel-activity.parquet"
        before = path.stat().st_mtime_ns
        NHANESAccelDataset(root=str(self.root), cache_dir=self.cache)
        self.assertEqual(path.stat().st_mtime_ns, before)
        with open(folder / na._SETTINGS_FILE) as handle:
            self.assertEqual(json.load(handle)["participants"], 4)

    def test_other_settings_get_their_own_folder(self) -> None:
        older = NHANESAccelDataset(
            root=str(self.root), cache_dir=self.cache, min_age=50
        )
        self.assertNotEqual(older.prepared_dir, self.dataset.prepared_dir)
        self.assertEqual(sorted(older.unique_patient_ids), ["1001", "11001"])

    def test_max_participants(self) -> None:
        small = NHANESAccelDataset(
            root=str(self.root), cache_dir=self.cache, max_participants=2
        )
        self.assertEqual(sorted(small.unique_patient_ids), ["1001", "11001"])

    def test_one_table(self) -> None:
        only = NHANESAccelDataset(
            root=str(self.root), tables=["demographics"], cache_dir=self.cache
        )
        self.assertEqual(only.tables, ["demographics"])

    def test_bad_arguments(self) -> None:
        with self.assertRaises(ValueError):
            NHANESAccelDataset(root=str(self.root), tables=["labs"])
        with self.assertRaises(ValueError):
            NHANESAccelDataset(root=str(self.root), max_participants=0)
        with self.assertRaises(FileNotFoundError):
            NHANESAccelDataset(root=str(self.root / "missing"))


if __name__ == "__main__":
    unittest.main()
