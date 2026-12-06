"""Tests for the helpers of examples/mesa_sleep_staging_wav2sleep.py.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign

All data is synthetic.
"""

import importlib.util
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import Wav2Sleep

EXAMPLE = (
    Path(__file__).resolve().parents[2] / "examples" / "mesa_sleep_staging_wav2sleep.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("mesa_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example = _load_example()

SEQ_LEN = 40


def _batch():
    ecg = torch.randn(2, SEQ_LEN, 16)
    ecg[1] = float("nan")
    return {"ecg": ecg}


class TestCorrupt(unittest.TestCase):
    def setUp(self):
        self.rng = torch.Generator().manual_seed(0)

    def test_no_corruption_returns_the_batch(self):
        batch = _batch()
        self.assertIs(example.corrupt(batch, None, "ecg", self.rng), batch)

    def test_noise_changes_the_signal_but_not_the_input(self):
        batch = _batch()
        original = batch["ecg"].clone()
        out = example.corrupt(batch, "noise_0.5", "ecg", self.rng)
        self.assertFalse(torch.equal(out["ecg"][0], original[0]))
        self.assertTrue(torch.equal(batch["ecg"][0], original[0]))

    def test_flatline_zeroes_a_quarter_of_the_night_in_blocks(self):
        out = example.corrupt(_batch(), "flatline", "ecg", self.rng)
        flat = (out["ecg"][0] == 0).all(1)
        self.assertEqual(int(flat.sum()), SEQ_LEN // 4)

    def test_dropout_zeroes_the_second_half_of_the_window(self):
        out = example.corrupt(_batch(), "dropout_after_window_middle", "ecg", self.rng)
        self.assertTrue((out["ecg"][0, SEQ_LEN // 2 :] == 0).all())
        self.assertTrue((out["ecg"][0, : SEQ_LEN // 2] != 0).all())

    def test_a_missing_signal_stays_missing(self):
        for kind in ("noise_1.0", "flatline", "dropout_after_window_middle"):
            out = example.corrupt(_batch(), kind, "ecg", self.rng)
            self.assertTrue(torch.isnan(out["ecg"][1]).all(), kind)

    def test_unknown_corruption_raises(self):
        with self.assertRaises(ValueError):
            example.corrupt(_batch(), "static", "ecg", self.rng)


class TestEvaluate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        samples = []
        for i in range(4):
            ecg = rng.standard_normal((8, 64)).astype(np.float32)
            if i == 3:
                ecg[:] = np.nan
            samples.append(
                {
                    "patient_id": str(i),
                    "ecg": ecg,
                    "thx": rng.standard_normal((8, 16)).astype(np.float32),
                    "label": rng.integers(0, 4, size=8),
                }
            )
        cls.dataset = create_sample_dataset(
            samples=samples,
            input_schema={"ecg": "tensor", "thx": "tensor"},
            output_schema={"label": ("tensor", {"dtype": torch.long})},
        )
        cls.model = Wav2Sleep(dataset=cls.dataset, feature_dim=32, n_heads=4)
        cls.args = SimpleNamespace(seed=0, batch_size=2)

    def test_scores_only_nights_that_have_the_signals(self):
        scores = example.evaluate(self.model, self.dataset, self.args, ("ecg",))
        self.assertEqual(scores["n_epochs"], 3 * 8)
        self.assertGreaterEqual(scores["accuracy"], 0.0)
        self.assertLessEqual(scores["accuracy"], 1.0)
        scores = example.evaluate(self.model, self.dataset, self.args, ("thx",))
        self.assertEqual(scores["n_epochs"], 4 * 8)

    def _ecg_seen_by_model(self, corruption):
        seen = []
        forward = self.model.forward

        def record(**kwargs):
            seen.append(kwargs["ecg"].clone())
            return forward(**kwargs)

        with patch.object(self.model, "forward", side_effect=record):
            scores = example.evaluate(
                self.model, self.dataset, self.args, ("ecg",), corruption
            )
        return torch.cat(seen), scores

    def test_corruption_reaches_the_model_and_keeps_the_scored_epochs(self):
        clean, clean_scores = self._ecg_seen_by_model(None)
        noisy, noisy_scores = self._ecg_seen_by_model("noise_1.0")
        self.assertFalse(torch.equal(clean, noisy))
        self.assertEqual(clean_scores["n_epochs"], noisy_scores["n_epochs"])

    def test_with_signal_keeps_only_nights_that_have_it(self):
        self.assertEqual(len(example.with_signal(self.dataset, "ecg")), 3)
        self.assertEqual(len(example.with_signal(self.dataset, "thx")), 4)


class TestCheckpointReuse(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        out = Path(self._tmp.name)
        self.dataset = TestEvaluate.dataset
        self.args = SimpleNamespace(
            out=out,
            device="cpu",
            root=None,
            max_nights=None,
            seed=0,
            samples_per_epoch=None,
            max_epochs=8,
            epochs=1,
            patience=5,
            batch_size=2,
            lr=1e-3,
        )
        torch.save(
            {
                "config": example._run_config(self.args),
                "state_dict": Wav2Sleep(dataset=self.dataset).state_dict(),
            },
            out / "wav2sleep_fixed.pt",
        )

    def tearDown(self):
        self._tmp.cleanup()

    def _run(self):
        results = {"corruption": {}}
        retrained = Wav2Sleep(dataset=self.dataset)
        with (
            patch.object(example, "train", return_value=retrained) as train,
            patch.object(example, "evaluate", return_value={}),
        ):
            example.corruption_experiment(
                self.args, self.dataset, self.dataset, self.dataset, results
            )
        self.assertEqual(len(results["corruption"]), 5)
        return train

    def test_reuses_a_checkpoint_trained_with_the_same_settings(self):
        with self.assertLogs(example.logger, "INFO") as logs:
            train = self._run()
        train.assert_not_called()
        self.assertTrue(any("reusing" in m for m in logs.output))

    def test_retrains_when_the_settings_differ(self):
        self.args.epochs = 2
        with self.assertLogs(example.logger, "WARNING"):
            train = self._run()
        train.assert_called_once()


if __name__ == "__main__":
    unittest.main()
