"""Tests for HBNEEGDataset, on synthetic BIDS trees with small BDF files."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import yaml

from pyhealth.datasets import HBNEEGDataset, PatientSplit, hbn_eeg
from pyhealth.datasets.hbn_eeg import (
    download_hbn_mini_release,
    hbn_release_folders,
)
from pyhealth.tasks import HBNPsychopathologyRegression
from tests.core.hbn_test_utils import write_release

A, B, C = "sub-NDARAAA", "sub-NDARBBB", "sub-NDARCCC"
PARTICIPANTS_R1 = [
    {
        "participant_id": A,
        "sex": "F",
        "age": "10.5",
        "ehq_total": "71.17",
        "p_factor": "-0.6",
        "attention": "0.1",
        "internalizing": "1.2",
        "externalizing": "0.3",
        "RestingState": "available",
        "contrastChangeDetection_1": "available",
        "contrastChangeDetection_2": "caution",
    },
    {"participant_id": B, "sex": "M", "age": "8.0", "RestingState": "caution"},
]
RECORDINGS_R1 = [
    (A, "RestingState", None, 5),
    (A, "contrastChangeDetection", 1, 3),
    (A, "contrastChangeDetection", 2, 3),
    (B, "RestingState", None, 4),
]


class _Tree(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.r1 = write_release(self.root, "R1", PARTICIPANTS_R1, RECORDINGS_R1)

    def _csv(self, root=None):
        dataset = HBNEEGDataset.__new__(HBNEEGDataset)
        dataset.root = str(root or self.root)
        dataset.prepare_metadata()
        return pd.read_csv(
            Path(dataset.root) / "hbn_eeg-pyhealth.csv",
            dtype=str,
            keep_default_na=False,
        )


class TestReleaseFolders(_Tree):
    def test_single_release_and_folder_of_releases(self):
        self.assertEqual(hbn_release_folders(self.r1), [self.r1])
        r2 = write_release(self.root, "R2", [], [])
        self.assertEqual(hbn_release_folders(self.root), [self.r1, r2])
        self.assertEqual(hbn_release_folders(self.root / "missing"), [])

    def test_root_without_release_raises(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(ValueError, "No HBN-EEG release"):
            self._csv(empty)


class TestMetadata(_Tree):
    def test_one_row_per_recording_with_participant_columns(self):
        df = self._csv()
        self.assertEqual(len(df), 4)
        self.assertEqual(
            list(df.columns),
            [
                "patient_id", "release", "bids_task", "run", "signal_file",
                "availability", "age", "sex", "ehq_total", "p_factor",
                "attention", "internalizing", "externalizing", "commercial_use",
            ],
        )  # fmt: skip
        rest = df[(df.patient_id == A) & (df.bids_task == "RestingState")].iloc[0]
        self.assertEqual(rest["release"], "R1")
        self.assertEqual(rest["run"], "")
        self.assertEqual(rest["availability"], "available")
        self.assertEqual(rest["p_factor"], "-0.6")
        self.assertEqual(rest["ehq_total"], "71.17")
        self.assertTrue(Path(rest["signal_file"]).is_file())

    def test_runs_take_their_own_availability(self):
        df = self._csv()
        runs = df[df.bids_task == "contrastChangeDetection"].set_index("run")
        self.assertEqual(runs.loc["1", "availability"], "available")
        self.assertEqual(runs.loc["2", "availability"], "caution")

    def test_missing_values_are_kept_as_written(self):
        b = self._csv().set_index("patient_id").loc[B]
        self.assertEqual(b["p_factor"], "n/a")
        self.assertEqual(b["availability"], "caution")

    def test_unlisted_participant_gets_empty_columns(self):
        write_release(self.root, "R2", [], [(C, "RestingState", None, 3)])
        with self.assertLogs(hbn_eeg.logger, "WARNING") as logs:
            df = self._csv()
        row = df.set_index("patient_id").loc[C]
        self.assertEqual((row["release"], row["age"], row["p_factor"]), ("", "", ""))
        self.assertIn(C, "".join(logs.output))

    def test_participant_in_two_releases_keeps_the_first(self):
        write_release(
            self.root,
            "R2",
            [{"participant_id": A, "p_factor": "9.9"}],
            [(A, "RestingState", None, 3), (C, "RestingState", None, 3)],
        )
        with self.assertLogs(hbn_eeg.logger, "WARNING") as logs:
            df = self._csv()
        self.assertTrue(df.patient_id.isin([C]).any())
        rest = df[(df.patient_id == A) & (df.bids_task == "RestingState")]
        self.assertEqual(rest["p_factor"].tolist(), ["-0.6"])
        self.assertIn("more than one release folder", "".join(logs.output))

    def test_other_file_names_are_skipped_with_a_warning(self):
        odd = self.r1 / A / "eeg" / f"{A}_RestingState_eeg.bdf"
        odd.write_bytes(b"")
        (self.r1 / A / "eeg" / f"{A}_task-RestingState_eeg.set").write_bytes(b"")
        with self.assertLogs(hbn_eeg.logger, "WARNING") as logs:
            df = self._csv()
        self.assertEqual(len(df), 4)
        self.assertIn("Skipped 2 recordings", "".join(logs.output))

    def test_existing_csv_is_left_untouched(self):
        self._csv()
        write_release(self.root, "R2", [], [(C, "RestingState", None, 3)])
        self.assertEqual(len(self._csv()), 4)


class TestDownloadRebuildsMetadata(_Tree):
    def test_csv_written_before_a_download_is_rebuilt(self):
        self._csv()  # indexes R1 only

        def fake_download(root, release, tasks):
            write_release(Path(root), release, [], [(C, "RestingState", None, 3)])

        with (
            patch.object(hbn_eeg, "download_hbn_mini_release", fake_download),
            patch.object(hbn_eeg.BaseDataset, "__init__", return_value=None),
        ):
            HBNEEGDataset(root=str(self.root), download=True, releases=("R2",))
        df = pd.read_csv(self.root / "hbn_eeg-pyhealth.csv", dtype=str)
        self.assertIn(C, set(df.patient_id))
        self.assertEqual(len(df), 5)


class TestDownloadIntoReleaseFolder(_Tree):
    def test_download_into_a_release_folder_raises(self):
        # The download would land in a subfolder that a single-release root
        # does not index.
        with (
            patch.object(hbn_eeg, "download_hbn_mini_release") as download,
            self.assertRaisesRegex(ValueError, "is a release folder"),
        ):
            HBNEEGDataset(root=str(self.r1), download=True)
        download.assert_not_called()


class _Patient:
    """Stands in for a patient of the dataset: one event per CSV row."""

    def __init__(self, patient_id, rows):
        self.patient_id = patient_id
        self._events = [SimpleNamespace(**row) for row in rows]

    def get_events(self, event_type=None):
        return self._events


class TestDatasetToTask(_Tree):
    """The task reads the CSV columns as event attributes, without BaseDataset."""

    def test_config_lists_every_csv_column(self):
        config = yaml.safe_load(
            (Path(hbn_eeg.__file__).parent / "configs" / "hbn_eeg.yaml").read_text()
        )
        table = config["tables"]["recordings"]
        self.assertEqual(table["file_path"], "hbn_eeg-pyhealth.csv")
        columns = set(self._csv().columns)
        self.assertEqual({table["patient_id"], *table["attributes"]}, columns)

    def test_task_over_two_releases(self):
        write_release(
            self.root,
            "R2",
            [{"participant_id": C, "p_factor": "0.25", "RestingState": "available"}],
            [(C, "RestingState", None, 4)],
        )
        df = self._csv()
        self.assertEqual(sorted(df.patient_id.unique()), [A, B, C])
        self.assertFalse(df.duplicated(["patient_id", "bids_task", "run"]).any())
        task = HBNPsychopathologyRegression()
        samples = []
        for patient_id, rows in df.groupby("patient_id"):
            samples += task(_Patient(patient_id, rows.to_dict("records")))
        # A: 5 s -> 2 windows of 2 s; B has no p_factor; C: 4 s -> 2 windows.
        self.assertEqual(
            [(s["patient_id"], s["release"]) for s in samples],
            [(A, "R1"), (A, "R1"), (C, "R2"), (C, "R2")],
        )
        self.assertEqual(samples[0]["signal"].shape, (3, 200))
        self.assertEqual(samples[2]["score"], 0.25)


class TestDownload(unittest.TestCase):
    PREFIX = "NeurIPS25/R1_mini_L100_bdf/"
    KEYS = (
        PREFIX + "participants.tsv",
        PREFIX + "code/RestingState_quality_table.tsv",
        PREFIX + f"{A}/eeg/{A}_task-RestingState_eeg.bdf",
        PREFIX + f"{A}/eeg/{A}_task-RestingState_events.tsv",
        PREFIX + f"{A}/eeg/{A}_task-symbolSearch_eeg.bdf",
    )

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fetched = []

    def _fake_download(self, url, path, timeout=60.0):
        self.fetched.append(url)
        Path(path).write_text("x")
        return path

    def _run(self, **kwargs):
        with (
            patch.object(hbn_eeg, "_list_s3_keys", return_value=self.KEYS),
            patch("pyhealth.utils.download_file", side_effect=self._fake_download),
        ):
            return download_hbn_mini_release(self.root, **kwargs)

    def test_only_requested_tasks_and_top_level_files(self):
        folder = self._run()
        self.assertEqual(folder, self.root / "R1_mini_L100_bdf")
        names = sorted(url.rsplit("/", 1)[-1] for url in self.fetched)
        self.assertEqual(
            names,
            [
                "RestingState_quality_table.tsv",
                "participants.tsv",
                f"{A}_task-RestingState_eeg.bdf",
                f"{A}_task-RestingState_events.tsv",
            ],
        )
        self.assertTrue(
            (folder / A / "eeg" / f"{A}_task-RestingState_eeg.bdf").is_file()
        )
        self.assertTrue(
            all(u.startswith("https://nmdatasets.s3") for u in self.fetched)
        )

    def test_all_tasks_and_existing_files_skipped(self):
        self._run(tasks=None)
        self.assertEqual(len(self.fetched), 5)
        self.fetched.clear()
        self._run(tasks=None)
        self.assertEqual(self.fetched, [])

    def test_bad_release_and_empty_listing_raise(self):
        with self.assertRaisesRegex(ValueError, "release must look like"):
            download_hbn_mini_release(self.root, release="1")
        with (
            patch.object(hbn_eeg, "_list_s3_keys", return_value=[]),
            self.assertRaisesRegex(ValueError, "No file found"),
        ):
            download_hbn_mini_release(self.root, release="R99")

    def test_keys_outside_the_release_folder_are_skipped(self):
        prefix = self.PREFIX
        self.KEYS = (
            prefix + "participants.tsv",
            prefix + "../escape.tsv",
            prefix + "sub-X/../../escape.tsv",
            prefix + "/abs.tsv",
            prefix + "C:/drive.tsv",
            prefix + r"sub-X\eeg.tsv",
        )
        with self.assertLogs(hbn_eeg.logger, "WARNING") as logs:
            self._run(tasks=None)
        self.assertEqual(
            [url.rsplit("/", 1)[-1] for url in self.fetched], ["participants.tsv"]
        )
        self.assertEqual(len(logs.output), 5)
        self.assertEqual(
            sorted(p.name for p in self.root.rglob("*") if p.is_file()),
            ["participants.tsv"],
        )


class TestS3Listing(unittest.TestCase):
    """_list_s3_keys follows the continuation token across pages."""

    PAGES = (
        (
            "<ListBucketResult><Contents><Key>p/a</Key></Contents>"
            "<Contents><Key>p/b</Key></Contents>"
            "<NextContinuationToken>tok+1/=</NextContinuationToken></ListBucketResult>"
        ),
        "<ListBucketResult><Contents><Key>p/c</Key></Contents></ListBucketResult>",
    )

    def test_pages_are_joined(self):
        urls = []

        class _Response:
            def __init__(self, body):
                self.body = body.encode()

            def read(self):
                return self.body

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def fake_urlopen(url, timeout):
            urls.append(url)
            return _Response(self.PAGES[len(urls) - 1])

        with patch.object(hbn_eeg.urllib.request, "urlopen", fake_urlopen):
            keys = hbn_eeg._list_s3_keys("p/")
        self.assertEqual(keys, ["p/a", "p/b", "p/c"])
        self.assertEqual(len(urls), 2)
        self.assertNotIn("continuation-token", urls[0])
        self.assertIn("continuation-token=tok%2B1%2F%3D", urls[1])
        self.assertTrue(all(u.startswith("https://nmdatasets.s3") for u in urls))


class TestSetTask(_Tree):
    """The full path through BaseDataset.set_task, processors included."""

    def test_set_task_with_patient_split(self):
        write_release(
            self.root,
            "R2",
            [
                {"participant_id": f"sub-NDARX{i}", "p_factor": str(i / 10)}
                for i in range(4)
            ],
            [(f"sub-NDARX{i}", "RestingState", None, 4) for i in range(4)],
        )
        # On Windows the sample chunks stay mapped until the datasets are
        # garbage collected, so the cache gets its own lenient directory.
        cache = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(cache.cleanup)
        dataset = HBNEEGDataset(
            root=str(self.root), cache_dir=cache.name, num_workers=1
        )
        task = HBNPsychopathologyRegression()
        samples = dataset.set_task(task)
        self.addCleanup(samples.close)
        # A: 5 s, 2 windows; B: no p_factor; four 4 s recordings, 2 windows each.
        self.assertEqual(len(samples), 10)
        first = samples[0]
        self.assertEqual(tuple(first["signal"].shape), (3, 200))
        self.assertEqual(tuple(first["score"].shape), (1,))
        self.assertEqual(samples.output_schema, {"score": "regression"})
        parts = dataset.set_task(task, split=PatientSplit(ratios=(0.5, 0.5), seed=0))
        for part in parts:
            self.addCleanup(part.close)
        ids = [{s["patient_id"] for s in part} for part in parts]
        self.assertFalse(ids[0] & ids[1])
        self.assertEqual(sum(len(part) for part in parts), 10)


if __name__ == "__main__":
    unittest.main()
