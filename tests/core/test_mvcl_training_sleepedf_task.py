import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from mne import Annotations, create_info, io

from pyhealth.datasets import SleepEDFDataset
from pyhealth.tasks import MVCLTrainingSleepEEG, pt_dict_to_pyhealth_samples


class TestMVCLTrainingSleepEEGTask(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.mkdtemp()
        cls.dummy_dataset_dir = Path(cls.temp_dir) / "dummy_dataset"
        cls.cassette_dir = cls.dummy_dataset_dir / "sleep-cassette"
        cls.cassette_dir.mkdir(parents=True, exist_ok=True)

        cls._create_dummy_subject_spreadsheets()
        cls._create_dummy_patient_files()
        cls._create_dummy_metadata_csv()

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.temp_dir, ignore_errors=True)

    @classmethod
    def _create_dummy_subject_spreadsheets(cls):
        """Create required SC/ST files in both requested locations."""
        df = pd.DataFrame(
            {
                "subject": [1, 2],
                "night": [1, 2],
                "age": [25, 30],
                "sex (F=1)": [1, 2],
                "LightsOff": ["22:00", "22:30"],
            }
        )
        spreadsheet_targets = [
            cls.dummy_dataset_dir / "SC-subjects.xls",
            cls.dummy_dataset_dir / "ST-subjects.xls",
            cls.cassette_dir / "SC-subjects.xls",
            cls.cassette_dir / "ST-subjects.xls",
        ]
        for path in spreadsheet_targets:
            # These files are only test placeholders; metadata is loaded from
            # sleepedf-cassette-pyhealth.csv created below.
            df.to_csv(path, index=False)

    @classmethod
    def _create_dummy_patient_files(cls):
        """Create two patients with 2 x 3000 dummy points each."""
        # Expected cassette metadata rows in `sleepedf-cassette-pyhealth.csv` look like:
        # subject,night,age,sex,lights_off,signal_file,label_file
        # 1,1,25,F,22:00,<...>/SC4011E0-PSG.edf,<...>/SC4011E0-Hypnogram.edf
        # 2,2,30,M,22:30,<...>/SC4022E0-PSG.edf,<...>/SC4022E0-Hypnogram.edf
        #
        # This helper creates those referenced PSG/Hypnogram files so SleepEDFDataset
        # can load events and MVCLTrainingSleepEEG can read per-patient signal/labels.
        patient_records = [
            ("SC4011E0", 1),  # subject 01, night 1
            ("SC4022E0", 2),  # subject 02, night 2
        ]
        for stem, seed in patient_records:
            signal = np.full(6000, fill_value=seed, dtype=np.float32)
            for suffix in ("-PSG.edf", "-Hypnogram.edf"):
                signal.tofile(cls.cassette_dir / f"{stem}{suffix}")

    @classmethod
    def _create_dummy_metadata_csv(cls):
        rows = [
            {
                "subject": 1,
                "night": 1,
                "age": 25,
                "sex": "F",
                "lights_off": "22:00",
                "signal_file": str(cls.cassette_dir / "SC4011E0-PSG.edf"),
                "label_file": str(cls.cassette_dir / "SC4011E0-Hypnogram.edf"),
            },
            {
                "subject": 2,
                "night": 2,
                "age": 30,
                "sex": "M",
                "lights_off": "22:30",
                "signal_file": str(cls.cassette_dir / "SC4022E0-PSG.edf"),
                "label_file": str(cls.cassette_dir / "SC4022E0-Hypnogram.edf"),
            },
        ]
        pd.DataFrame(rows).to_csv(
            cls.dummy_dataset_dir / "sleepedf-cassette-pyhealth.csv", index=False
        )

    @staticmethod
    def _mock_read_raw_edf(signal_file, *args, **kwargs):
        """Load the binary dummy payload from .edf placeholder file."""
        signal = np.fromfile(signal_file, dtype=np.float32)
        if signal.size != 6000:
            raise ValueError(
                f"Expected 6000 points in {signal_file}, got {signal.size}"
            )
        data = signal.reshape(1, -1)
        info = create_info(["EEG Fpz-Cz"], sfreq=100, ch_types=["eeg"])
        return io.RawArray(data, info, verbose="error")

    @staticmethod
    def _mock_read_annotations(label_file, *args, **kwargs):
        """Return two 30-second sleep-stage annotations per patient."""
        name = Path(label_file).name
        if "SC4011E0" in name:
            descriptions = ["Sleep stage W", "Sleep stage R"]
        elif "SC4022E0" in name:
            descriptions = ["Sleep stage 2", "Sleep stage 4"]
        else:
            raise ValueError(f"Unexpected label file: {label_file}")
        return Annotations(
            onset=[0.0, 30.0],
            duration=[30.0, 30.0],
            description=descriptions,
        )

    def _run_on_one_night(self, stages, **kwargs):
        """Runs the task on a mocked patient whose night has the given stages."""
        event = SimpleNamespace(
            signal_file=str(self.cassette_dir / "SC4011E0-PSG.edf"),
            label_file="hypnogram.edf",
            night=1,
            age=25,
            sex="F",
        )
        patient = SimpleNamespace(patient_id="1", get_events=lambda: [event])
        module = "pyhealth.tasks.sleep_staging_v2.mne"
        annotations = Annotations([0.0, 30.0], [30.0, 30.0], stages)
        with (
            patch(f"{module}.io.read_raw_edf", side_effect=self._mock_read_raw_edf),
            patch(f"{module}.read_annotations", return_value=annotations),
        ):
            return MVCLTrainingSleepEEG(**kwargs)(patient)

    def test_unscored_epochs_and_nights_are_skipped(self):
        self.assertEqual(self._run_on_one_night(["Sleep stage ?", "Movement time"]), [])
        samples = self._run_on_one_night(["Sleep stage ?", "Sleep stage R"])
        self.assertEqual([s["label"] for s in samples], [4] * 15)

    def test_stages_three_and_four_are_merged(self):
        samples = self._run_on_one_night(["Sleep stage 3", "Sleep stage 4"])
        self.assertEqual({s["label"] for s in samples}, {3})

    def assert_views_own_their_memory(self, samples):
        """``set_task`` pickles each sample, so no view may drag in the others."""
        for key in ("xt", "xd", "xf"):
            view = samples[0][key]
            self.assertEqual(
                view.untyped_storage().nbytes(), view.numel() * view.element_size()
            )
        payload = sum(samples[0][key].numel() * 4 for key in ("xt", "xd", "xf"))
        # what is left is the pickle's own overhead, about 1 KB
        self.assertLess(len(pickle.dumps(samples[0])), payload + 4096)

    def test_pickled_samples_hold_one_window_only(self):
        for time_as_feature in (False, True):
            tensors = {"samples": torch.randn(500, 1, 178), "labels": torch.zeros(500)}
            self.assert_views_own_their_memory(
                pt_dict_to_pyhealth_samples(tensors, time_as_feature=time_as_feature)
            )
        self.assert_views_own_their_memory(
            self._run_on_one_night(["Sleep stage W", "Sleep stage R"])
        )

    def test_wake_around_sleep_is_trimmed(self):
        night = ["Sleep stage W", "Sleep stage R"]
        labels = [s["label"] for s in self._run_on_one_night(night)]
        self.assertEqual(labels, [4] * 15)
        for minutes in (0.5, None):
            samples = self._run_on_one_night(night, wake_edge_minutes=minutes)
            self.assertEqual([s["label"] for s in samples], [0] * 15 + [4] * 15)
            self.assertEqual([s["start"] for s in samples], [0.0] * 15 + [30.0] * 15)
        # a night without sleep has no sleep period to keep
        self.assertEqual(self._run_on_one_night(["Sleep stage W"] * 2), [])

    def test_import_from_pyhealth_tasks(self):
        """Matches notebook usage: from pyhealth.tasks import MVCLTrainingSleepEEG."""
        self.assertTrue(callable(MVCLTrainingSleepEEG))

    def test_sleepedf_dummy_dataset_label_mapping(self):
        # keep the dataset and task caches inside the temporary folder
        cache = patch(
            "platformdirs.user_cache_dir",
            return_value=str(Path(self.temp_dir) / "cache"),
        )
        cache.start()
        self.addCleanup(cache.stop)

        dataset = SleepEDFDataset(root=str(self.dummy_dataset_dir), subset="cassette")
        task = MVCLTrainingSleepEEG(
            window_size=200, crop_length=178, wake_edge_minutes=None
        )

        with (
            patch(
                "pyhealth.tasks.sleep_staging_v2.mne.io.read_raw_edf",
                side_effect=self._mock_read_raw_edf,
            ),
            patch(
                "pyhealth.tasks.sleep_staging_v2.mne.read_annotations",
                side_effect=self._mock_read_annotations,
            ),
        ):
            sample_dataset = dataset.set_task(task, num_workers=1)

            # another selection must not reuse the cache of the first
            one_subject = dataset.set_task(
                MVCLTrainingSleepEEG(wake_edge_minutes=None, subjects=[2]),
                num_workers=1,
            )

        self.assertEqual({s["patient_id"] for s in one_subject}, {"2"})
        self.assertEqual(len(one_subject), 30)

        # 2 patients x 2 epochs each x (3000 / 200) windows = 60 windows
        self.assertEqual(len(sample_dataset), 60)
        self.assertEqual(
            sample_dataset.input_schema,
            {"xt": "tensor", "xd": "tensor", "xf": "tensor"},
        )
        self.assertEqual(sample_dataset.output_schema, {"label": "multiclass"})

        sample = sample_dataset[0]
        for key in ("xt", "xd", "xf"):
            self.assertIn(key, sample)
        # MV views are stored as [L, C] in the task; enforce equivalent 1x178 content.
        for key in ("xt", "xd", "xf"):
            self.assertEqual(sample[key].ndim, 2)
            self.assertIn(1, sample[key].shape)
            self.assertIn(178, sample[key].shape)

        # set_task() encodes multiclass labels to contiguous ids, but class balance
        # should still match the four injected stages (W, R, 2, 4) => 15 windows each.
        label_counts = Counter(int(s["label"]) for s in sample_dataset)
        self.assertEqual(len(label_counts), 4)
        self.assertTrue(all(count == 15 for count in label_counts.values()))

    def test_pt_dict_to_pyhealth_samples(self):
        signals = torch.randn(3, 1, 178)
        tensors = {"samples": signals, "labels": torch.tensor([0, 1, 1])}

        samples = pt_dict_to_pyhealth_samples(tensors)

        self.assertEqual([s["label"] for s in samples], [0, 1, 1])
        self.assertEqual(len({s["patient_id"] for s in samples}), 3)
        for key in ("xt", "xd", "xf"):
            self.assertEqual(samples[0][key].shape, (178, 1))
            self.assertEqual(samples[0][key].dtype, torch.float32)
        # the time view is the signal, standardized over the whole file
        expected = (signals - signals.mean()) / signals.numpy().std()
        xt = torch.stack([s["xt"][:, 0] for s in samples])
        torch.testing.assert_close(xt, expected[:, 0], atol=1e-5, rtol=1e-5)

        with_time = pt_dict_to_pyhealth_samples(tensors, time_as_feature=True)
        self.assertEqual(with_time[0]["xt"].shape, (178, 2))

    def test_tasks_can_be_imported_before_datasets(self):
        # A fresh interpreter: here pyhealth.datasets is already loaded.
        result = subprocess.run(
            [sys.executable, "-c", "import pyhealth.tasks"],
            capture_output=True,
            check=False,
            text=True,
            errors="replace",
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_normalize_like_uses_the_training_statistics(self):
        train = {"samples": torch.randn(6, 1, 32), "labels": torch.zeros(6)}
        test = {"samples": 3 * torch.randn(4, 1, 32) + 2, "labels": torch.zeros(4)}

        def view(name, **kwargs):
            samples = pt_dict_to_pyhealth_samples(test, **kwargs)
            return torch.stack([s[name] for s in samples])

        mean, std = train["samples"].mean(), train["samples"].std(correction=0)
        expected = (test["samples"].transpose(1, 2) - mean) / std
        torch.testing.assert_close(
            view("xt", normalize_like=train), expected, rtol=1e-4, atol=1e-4
        )
        for name in ("xt", "xd", "xf"):
            torch.testing.assert_close(view(name), view(name, normalize_like=test))
            self.assertFalse(
                torch.allclose(view(name), view(name, normalize_like=train), atol=0.1)
            )

    def test_pt_dict_to_pyhealth_samples_rejects_bad_input(self):
        with self.assertRaises(KeyError):
            pt_dict_to_pyhealth_samples({"samples": torch.randn(2, 1, 8)})
        with self.assertRaises(ValueError):
            pt_dict_to_pyhealth_samples(
                {"samples": torch.randn(2, 1, 8), "labels": torch.zeros(3)}
            )
        with self.assertRaises(ValueError):
            pt_dict_to_pyhealth_samples(
                {"samples": torch.randn(2, 3, 8), "labels": torch.zeros(2)}
            )


if __name__ == "__main__":
    unittest.main()
