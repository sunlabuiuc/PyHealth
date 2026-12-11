"""CCEPECoGDataset and SPESSOZLocalization, on a small BIDS folder written here.

The recordings are not real: the BrainVision reader is replaced by a function
that returns signals with known responses planted in them, so the values the
cache has to hold are known in advance.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from pyhealth.datasets import CCEPECoGDataset
from pyhealth.tasks import SPESSOZLocalization
from pyhealth.tasks import spes_soz_localization as spes

FS = 2048
N = 40 * FS
SUB, SES = "sub-ccepAgeUMCU01", "ses-1"
ECOG = ["E1", "E2", "E3", "E4", "E5", "E6"]
ALL = ECOG + ["ECG1"]
# One planted response of 100 uV between 20 and 40 ms for E1-E2 at E6 and of
# 30 uV for E4-E5 at E1; every channel has its own offset and a large artefact
# in the first 5 ms after each pulse.
RUNS = {
    "run-021448": {
        "onsets": [0.5, 6.0, 11.0, 16.0, 21.0],
        "pairs": ["E1-E2", "E1-E2", "E1-E2", "E1-E2", "E2-E3"],
        "bad": {"E3"},
        "artefacts": [(15.5, 1.0)],
    },
    "run-031422": {
        "onsets": [6.0, 11.0, 16.0, 21.0],
        "pairs": ["E1-E2", "E1-E2", "E2-E3", "E4-E5"],
        "bad": set(),
        "artefacts": [],
    },
}
X = [0, 10, 20, 40, 60, 80, np.nan]  # E1..E6 and the ECG channel
SOZ = ["no", "no", "no", "no", "yes", "no", "no"]  # E5, stimulated by E4-E5


def _signal(run: str) -> np.ndarray:
    """Volts, ``(len(ALL), N)``, with the planted responses of ``RUNS[run]``."""
    cfg = RUNS[run]
    data = np.zeros((len(ALL), N))
    data += (5.0 * (np.arange(len(ALL)) + 1))[:, None]
    for onset, pair in zip(cfg["onsets"], cfg["pairs"]):
        start = int(round(onset * FS))
        if start + FS > N:
            continue
        data[:, start : start + int(0.005 * FS)] += 1000.0
        lo, hi = start + int(0.020 * FS), start + int(0.040 * FS)
        if pair == "E1-E2":
            data[ALL.index("E6"), lo:hi] += 100.0
        if pair == "E4-E5":
            data[ALL.index("E1"), lo:hi] += 30.0
    return data * 1e-6


def _fake_read_raw(vhdr, channels, l_freq, h_freq):
    run = next(r for r in RUNS if r in str(vhdr))
    data = _signal(run)
    return data[[ALL.index(c) for c in channels]], float(FS)


def write_bids(root: Path) -> None:
    """Write participants, electrodes, channels, events and empty recordings."""
    pd.DataFrame(
        {"participant_id": [SUB, "sub-ccepAgeUMCU02"], "age": ["12", "30"], "sex": ["F", "M"]}
    ).to_csv(root / "participants.tsv", sep="\t", index=False)
    ieeg = root / SUB / SES / "ieeg"
    ieeg.mkdir(parents=True)
    pd.DataFrame(
        {
            "name": ALL,
            "x": X,
            "y": 0,
            "z": 0,
            "soz": SOZ,
            "resected": ["no"] * len(ALL),
        }
    ).to_csv(ieeg / f"{SUB}_{SES}_electrodes.tsv", sep="\t", index=False)
    for run, cfg in RUNS.items():
        stem = f"{SUB}_{SES}_task-SPESclin_{run}"
        pd.DataFrame(
            {
                "name": ALL,
                "type": ["ECOG"] * 6 + ["ECG"],
                "status": ["bad" if n in cfg["bad"] else "good" for n in ALL],
            }
        ).to_csv(ieeg / f"{stem}_channels.tsv", sep="\t", index=False)
        rows = [
            {
                "onset": 0.0,
                "duration": 40.0,
                "trial_type": "stimulation",
                "electrical_stimulation_site": "n/a",
            }
        ]
        for onset, pair in zip(cfg["onsets"], cfg["pairs"]):
            rows.append(
                {
                    "onset": onset,
                    "duration": 0.001,
                    "trial_type": "electrical_stimulation",
                    "electrical_stimulation_site": pair,
                }
            )
        for onset, duration in cfg["artefacts"]:
            rows.append(
                {
                    "onset": onset,
                    "duration": duration,
                    "trial_type": "artefact",
                    "electrical_stimulation_site": "n/a",
                }
            )
        pd.DataFrame(rows).to_csv(ieeg / f"{stem}_events.tsv", sep="\t", index=False)
        (ieeg / f"{stem}_ieeg.vhdr").touch()
        (ieeg / f"{stem}_ieeg.eeg").touch()


def runs_of(root: Path) -> list[dict[str, str]]:
    ieeg = root / SUB / SES / "ieeg"
    out = []
    for run in RUNS:
        stem = f"{SUB}_{SES}_task-SPESclin_{run}"
        out.append(
            {
                "signal_file": str(ieeg / f"{stem}_ieeg.vhdr"),
                "channels_file": str(ieeg / f"{stem}_channels.tsv"),
                "events_file": str(ieeg / f"{stem}_events.tsv"),
                "electrodes_file": str(ieeg / f"{SUB}_{SES}_electrodes.tsv"),
            }
        )
    return out


class TestBuildSessionCache(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmp.name)
        write_bids(cls.root)
        cls.out = cls.root / "cache" / "session.npz"
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            spes.build_session_cache(
                runs_of(cls.root), runs_of(cls.root)[0]["electrodes_file"], cls.out
            )
        cls.d = np.load(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_pairs_channels_and_shape(self):
        d = self.d
        self.assertEqual(list(d["pairs"]), ["E1-E2", "E2-E3", "E4-E5"])
        self.assertEqual(list(d["channels"]), ECOG)
        self.assertEqual(d["avg"].shape, (3, 6, 2029))
        self.assertTrue(bool(d["pair_all_ecog"].all()))

    def test_response_window_starts_after_9_ms(self):
        t_ms = self.d["time_s"] * 1000
        self.assertGreaterEqual(t_ms[0], 9.0)
        self.assertLess(t_ms[0], 9.5)

    def test_trials_out_of_bounds_and_artefact_are_dropped(self):
        # run 1: onset 0.5 s starts before the recording, onset 16 s is in an
        # artefact; E1-E2 keeps 2 + 2 trials, E2-E3 keeps 1 + 1, E4-E5 1.
        self.assertEqual(list(self.d["n_trials"]), [4, 2, 1])

    def test_per_channel_counts_follow_bad_channels(self):
        # E3 is bad in run 1, so E1-E2 has only the 2 trials of run 2 at E3.
        self.assertEqual(list(self.d["n_trials_per_channel"][0]), [4, 4, 2, 4, 4, 4])

    def test_planted_responses_and_baseline(self):
        t_ms = self.d["time_s"] * 1000
        inside = (t_ms >= 20.1) & (t_ms <= 39.0)
        outside = ~((t_ms >= 19) & (t_ms <= 41))
        e6 = self.d["avg"][0, 5]
        self.assertTrue(np.allclose(e6[inside], 100, atol=1e-3))
        self.assertTrue(np.allclose(e6[outside], 0, atol=1e-3))  # offset removed
        e1 = self.d["avg"][2, 0]
        self.assertTrue(np.allclose(e1[inside], 30, atol=1e-3))

    def test_distances_labels_and_filter_settings(self):
        d = self.d
        self.assertTrue(
            np.allclose(d["min_dist_mm"][0], [0, 0, 10, 30, 50, 70])
        )  # nearest member of E1-E2
        self.assertEqual(list(d["soz"]), [False] * 4 + [True, False])
        self.assertEqual(float(d["l_freq"]), 1.0)
        self.assertEqual(float(d["h_freq"]), 150.0)

    def test_filter_options_reach_the_reader(self):
        with mock.patch.object(spes, "_read_raw", side_effect=_fake_read_raw) as read:
            spes.build_session_cache(
                runs_of(self.root),
                runs_of(self.root)[0]["electrodes_file"],
                self.root / "cache" / "nolp.npz",
                l_freq=1.0,
                h_freq=None,
            )
        self.assertEqual({(c.args[2], c.args[3]) for c in read.call_args_list}, {(1.0, None)})
        d = np.load(self.root / "cache" / "nolp.npz")
        self.assertTrue(np.isnan(d["h_freq"]))

    def test_session_without_a_recording_gives_none(self):
        runs = [dict(r, signal_file=r["signal_file"].replace("_ieeg.vhdr", "_x_ieeg.vhdr")) for r in runs_of(self.root)]
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            self.assertIsNone(
                spes.build_session_cache(
                    runs, runs[0]["electrodes_file"], self.root / "none.npz"
                )
            )


class TestCacheRobustness(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_bids(self.root)
        self.runs = runs_of(self.root)
        self.electrodes = self.runs[0]["electrodes_file"]

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, runs, electrodes, name="out.npz"):
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            return spes.build_session_cache(runs, electrodes, self.root / name)

    def test_cache_name_depends_on_keep_bad(self):
        plain = spes.cache_file_name(SUB, SES, "paper")
        kept = spes.cache_file_name(SUB, SES, "paper", keep_bad=True)
        self.assertEqual(plain, f"{SUB}_{SES}_spes_avg_paper.npz")
        self.assertEqual(kept, f"{SUB}_{SES}_spes_avg_paper_keepbad.npz")

    def test_keep_bad_gets_its_own_cache(self):
        cache_dir = self.root / "two_caches"
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            plain = SPESSOZLocalization(cache_dir=cache_dir)._load_cache(
                SUB, SES, self.runs
            )
            kept = SPESSOZLocalization(cache_dir=cache_dir, keep_bad=True)._load_cache(
                SUB, SES, self.runs
            )
        self.assertEqual(len(list(cache_dir.glob("*.npz"))), 2)
        # E3 is marked bad in the first run only
        e3 = ECOG.index("E3")
        self.assertLess(
            plain["n_trials_per_channel"][:, e3].sum(),
            kept["n_trials_per_channel"][:, e3].sum(),
        )

    def test_run_without_a_sidecar_file_is_skipped_with_a_warning(self):
        full = self.build(self.runs, self.electrodes, "full.npz")
        for key, value in (
            ("events_file", ""),
            ("channels_file", str(self.root / "missing_channels.tsv")),
        ):
            runs = [self.runs[0], dict(self.runs[1], **{key: value})]
            with self.assertLogs(spes.logger, "WARNING") as logs:
                out = self.build(runs, self.electrodes, f"{key}.npz")
            self.assertIn(key, "".join(logs.output))
            self.assertLess(
                np.load(out)["n_trials"].sum(), np.load(full)["n_trials"].sum()
            )

    def test_session_where_every_run_lacks_a_sidecar_gives_none(self):
        runs = [dict(r, events_file="") for r in self.runs]
        with self.assertLogs(spes.logger, "WARNING"):
            self.assertIsNone(self.build(runs, self.electrodes))

    def test_missing_electrodes_file_gives_none(self):
        for electrodes in ("", str(self.root / "missing_electrodes.tsv")):
            with self.assertLogs(spes.logger, "WARNING"):
                self.assertIsNone(self.build(self.runs, electrodes))

    def test_electrodes_file_is_taken_from_the_first_run_that_has_one(self):
        runs = [dict(self.runs[0], electrodes_file=""), self.runs[1]]
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            cache = SPESSOZLocalization(cache_dir=self.root / "c")._load_cache(
                SUB, SES, runs
            )
        self.assertIsNotNone(cache)


def _cache() -> dict:
    """Three ECoG channels of a patient with 2 pairs, known values."""
    avg = np.zeros((2, 5, 6), np.float32)
    avg[0, 3], avg[0, 4], avg[1, 3], avg[1, 4], avg[:, 2] = 2, 4, 6, 8, 1
    return {
        "channels": np.array(["A", "B", "C", "D", "E"]),
        "pairs": np.array(["A-B", "B-C"]),
        "pair_all_ecog": np.array([True, True]),
        "avg": avg,
        "n_trials_per_channel": np.array([[4] * 5, [2] * 5]),
        "min_dist_mm": np.array([[0, 0, 10, 30, 50], [10, 0, 0, 20, 40]], np.float32),
        "soz": np.array([False, False, True, False, True]),
    }


class TestStimulatedResponses(unittest.TestCase):
    def test_pairs_are_credited_to_their_members(self):
        electrodes, responses = spes.stimulated_responses(_cache())
        self.assertEqual(electrodes, [0, 1, 2])
        self.assertEqual(responses.shape, (3, 5, 6))

    def test_responses_of_an_electrode_are_weighted_by_trials(self):
        _, responses = spes.stimulated_responses(_cache())
        self.assertAlmostEqual(float(responses[1, 3, 0]), (2 * 4 + 6 * 2) / 6, places=5)
        self.assertAlmostEqual(float(responses[0, 3, 0]), 2.0)
        self.assertAlmostEqual(float(responses[2, 3, 0]), 6.0)

    def test_channels_within_the_radius_are_set_aside(self):
        _, responses = spes.stimulated_responses(_cache())
        self.assertTrue(np.isnan(responses[0, 0, 0]))  # the stimulated electrode
        self.assertTrue(np.isnan(responses[0, 2, 0]))  # 10 mm from A-B
        _, wide = spes.stimulated_responses(_cache(), exclude_mm=None)
        self.assertTrue(np.isfinite(wide[0, 2, 0]))

    def test_first_member_only(self):
        electrodes, _ = spes.stimulated_responses(_cache(), stim_member="first")
        self.assertEqual(electrodes, [0, 1])

    def test_min_trials(self):
        _, responses = spes.stimulated_responses(_cache(), min_trials=3)
        # B-C has 2 trials everywhere, so C only keeps A-B's responses.
        self.assertTrue(np.isnan(responses[2]).all())

    def test_depth_pairs_are_left_out_by_default(self):
        cache = _cache()
        cache["pair_all_ecog"] = np.array([True, False])
        self.assertEqual(spes.stimulated_responses(cache)[0], [0, 1])
        self.assertEqual(
            spes.stimulated_responses(cache, include_depth_pairs=True)[0], [0, 1, 2]
        )

    def test_unknown_stim_member(self):
        with self.assertRaises(ValueError):
            spes.stimulated_responses(_cache(), stim_member="both")


class TestSamples(unittest.TestCase):
    def test_divergent_samples(self):
        task = SPESSOZLocalization(paradigm="divergent", max_tokens=4)
        samples = task.samples_from_cache("sub-x", "ses-1", _cache())
        self.assertEqual([s["electrode"] for s in samples], ["A", "B", "C"])
        self.assertEqual([s["label"] for s in samples], [0, 0, 1])
        first = samples[0]
        self.assertEqual(first["signal"].shape, (4, 6))
        self.assertEqual(first["signal"].dtype, np.float32)
        self.assertEqual(first["channel_mask"].tolist(), [1, 1, 0, 0])
        self.assertEqual(first["n_tokens"], 2)
        self.assertTrue((first["signal"][2:] == 0).all())

    def test_convergent_and_combined_tokens(self):
        convergent = SPESSOZLocalization(
            paradigm="convergent", exclude_mm=None, max_tokens=8
        ).samples_from_cache("sub-x", "ses-1", _cache())
        self.assertEqual([s["n_tokens"] for s in convergent], [3, 3, 3])
        combined = SPESSOZLocalization(
            paradigm="combined", exclude_mm=None, max_tokens=8
        ).samples_from_cache("sub-x", "ses-1", _cache())
        self.assertEqual([s["n_tokens"] for s in combined], [8, 8, 8])

    def test_too_many_tokens_keep_the_padded_size(self):
        task = SPESSOZLocalization(exclude_mm=None, max_tokens=2)
        for sample in task.samples_from_cache("sub-x", "ses-1", _cache()):
            self.assertEqual(sample["signal"].shape[0], 2)
            self.assertEqual(sample["n_tokens"], 2)

    def test_patient_without_stimulated_soz_is_skipped(self):
        cache = _cache()
        cache["soz"] = np.array([False, False, False, False, True])  # E not stimulated
        self.assertEqual(SPESSOZLocalization().samples_from_cache("sub-x", "ses-1", cache), [])

    def test_invalid_options(self):
        for kwargs in (
            {"paradigm": "inward"},
            {"filter_variant": "raw"},
            {"stim_member": "second"},
            {"min_trials": 0},
            {"exclude_mm": -1},
            {"max_tokens": 0},
        ):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                SPESSOZLocalization(**kwargs)

    def test_default_max_tokens(self):
        self.assertEqual(SPESSOZLocalization().max_tokens, 128)
        self.assertEqual(SPESSOZLocalization(paradigm="combined").max_tokens, 256)


class TestDataset(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        write_bids(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def test_metadata_csv(self):
        CCEPECoGDataset(root=str(self.root))
        table = pd.read_csv(self.root / "ccep_ecog-pyhealth.csv", dtype=str)
        self.assertEqual(len(table), 2)
        self.assertEqual(set(table["patient_id"]), {SUB})
        self.assertEqual(set(table["session"]), {SES})
        self.assertEqual(set(table["task"]), {"SPESclin"})
        self.assertEqual(set(table["age"]), {"12"})
        self.assertEqual(set(table["sex"]), {"F"})
        for column in ("signal_file", "channels_file", "events_file", "electrodes_file"):
            self.assertTrue(all(Path(p).is_file() for p in table[column]), column)

    def test_recording_without_eeg_is_still_listed(self):
        for eeg in self.root.rglob("*.eeg"):
            eeg.unlink()
        CCEPECoGDataset(root=str(self.root))
        self.assertEqual(len(pd.read_csv(self.root / "ccep_ecog-pyhealth.csv")), 2)

    def test_existing_csv_is_left_untouched(self):
        csv = self.root / "ccep_ecog-pyhealth.csv"
        CCEPECoGDataset(root=str(self.root))
        csv.write_text(csv.read_text() + "\n")
        before = csv.read_text()
        CCEPECoGDataset(root=str(self.root))
        self.assertEqual(csv.read_text(), before)

    def test_unlisted_patient_has_empty_participant_columns(self):
        (self.root / "participants.tsv").write_text("participant_id\tage\tsex\n")
        CCEPECoGDataset(root=str(self.root))
        table = pd.read_csv(self.root / "ccep_ecog-pyhealth.csv", dtype=str, keep_default_na=False)
        self.assertEqual(set(table["age"]), {""})

    def test_participants_without_id_column(self):
        (self.root / "participants.tsv").write_text("age\tsex\n1\tF\n")
        with self.assertRaises(ValueError):
            CCEPECoGDataset(root=str(self.root))

    def test_default_task(self):
        task = CCEPECoGDataset(root=str(self.root)).default_task
        self.assertIsInstance(task, SPESSOZLocalization)
        self.assertEqual(task.paradigm, "divergent")

    @unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
    def test_set_task_end_to_end(self):
        dataset = CCEPECoGDataset(root=str(self.root), cache_dir=str(self.root / "pyh"))
        cache_dir = self.root / "spes"
        # Build the cache here, with the fake reader: set_task may run the task in
        # worker processes, which do not inherit the patched reader.
        with mock.patch.object(spes, "_read_raw", _fake_read_raw):
            spes.build_session_cache(
                runs_of(self.root),
                runs_of(self.root)[0]["electrodes_file"],
                cache_dir / spes.cache_file_name(SUB, SES, "paper"),
            )
        task = SPESSOZLocalization(
            paradigm="divergent",
            cache_dir=str(cache_dir),
            exclude_mm=None,
            max_tokens=8,
        )
        samples = dataset.set_task(task, num_workers=1)
        self.assertEqual(len(samples), 5)  # E1..E5 are stimulated
        sample = samples[0]
        self.assertEqual(tuple(sample["signal"].shape), (8, 2029))
        self.assertEqual(tuple(sample["channel_mask"].shape), (8,))


if __name__ == "__main__":
    unittest.main()