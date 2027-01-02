# Author: SpiliosDimakopoulos
# Description: Unit tests for examples/rq4_physionet2019.py (BTY-98), on made-up data.

import contextlib
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "examples"))
from rq4_physionet2019 import PairedBenchmark, _filled, _unhide, compare, main

from pyhealth.datasets import create_sample_dataset
from pyhealth.metrics import binary_metrics_fn


class Inputs(torch.nn.Module):
    """Stands in for a model and returns the inputs it is given."""

    device = "cpu"

    def __init__(self, dataset):
        super().__init__()

    def forward(self, **batch):
        return batch


class TestRQ4PhysioNet2019(unittest.TestCase):
    def test_inputs_are_standardized_and_filled_with_the_training_mean(self):
        train = [
            {
                "x": torch.tensor([[1.0, math.nan], [3.0, 4.0]]),
                "x_time": torch.tensor([0.0, 1.0]),
            },
            {
                "x": torch.tensor([[math.nan, 6.0], [5.0, 8.0]]),
                "x_time": torch.tensor([2.0, 3.0]),
            },
        ]
        model = _filled(Inputs)(train)
        std = math.sqrt(8 / 3)
        torch.testing.assert_close(model.x_mean, torch.tensor([3.0, 6.0]))
        torch.testing.assert_close(model.x_std, torch.tensor([std, std]))
        # The second hour is hidden; the first lacks one value.
        batch = model(
            x=torch.tensor([[[3.0 + std, math.nan], [0.0, 0.0]]]),
            x_time=torch.tensor([[1.5 + math.sqrt(1.25), math.nan]]),
        )
        expected = torch.tensor([[[1.0, 0.0], [0.0, 0.0]]])
        torch.testing.assert_close(batch["x"], expected)
        torch.testing.assert_close(batch["x_time"], torch.tensor([[1.0, 0.0]]))

    def test_dev_results_have_their_own_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "dev" / "physionet2019" / "sepsis_model_comparison"
            target.mkdir(parents=True)
            argv = ["x", "--root", tmp, "--results", tmp, "--work", tmp]
            argv += ["--commit", "c", "--dev"]
            stderr = io.StringIO()
            with (
                mock.patch.object(sys, "argv", argv),
                contextlib.redirect_stderr(stderr),
                self.assertRaises(SystemExit),
            ):
                main()
            self.assertIn("holds an earlier run", stderr.getvalue())

    def test_hidden_hours_become_missing(self):
        # Hour 1 is hidden; the single 0 in hour 0 is a real value.
        x = torch.tensor([[[80.0, 0.0], [0.0, 0.0], [75.0, 36.5]]])
        missing = torch.isnan(_unhide(x))
        self.assertEqual(missing.any(-1).tolist(), [[False, True, False]])
        self.assertTrue(missing[0, 1].all())

    def test_saved_predictions_are_those_of_the_reported_model(self):
        samples = [
            {"patient_id": f"p{i}", "codes": ["a", f"c{i % 5}"], "label": i % 2}
            for i in range(20)
        ]
        dataset = create_sample_dataset(
            samples, {"codes": "sequence"}, {"label": "binary"}, dataset_name="paired"
        )
        training = {
            "batch_size": 8,
            "epochs": 1,
            "metrics": ["roc_auc"],
            "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.01}},
            "trainer": {"monitor": "loss", "monitor_criterion": "min"},
        }
        task = {"task": {"id": "t"}, "training": training}
        model = {"id": "mlp", "version": "v", "target": "pyhealth.models.MLP"}
        model["params"] = {}
        with tempfile.TemporaryDirectory() as tmp:
            env = {"compute": {"device": "cpu"}, "paths": {"output_dir": tmp}}
            bench = PairedBenchmark(env, [{**task, "models": [model]}])
            bench.predictions = Path(tmp) / "predictions"
            test = dataset.subset(range(12, 20))
            parts = (dataset.subset(range(12)), dataset.subset(range(12)), test)
            report = bench._train_and_evaluate_seed(task, model, 42, parts, Path(tmp))
            with np.load(bench.predictions / "mlp" / "seed42.npz") as saved:
                rows = {key: saved[key] for key in saved}
        labels = dict(zip(rows["patient_ids"].tolist(), rows["y_true"].tolist()))
        self.assertEqual(labels, {f"p{i}": i % 2 for i in range(12, 20)})
        scores = binary_metrics_fn(rows["y_true"], rows["y_prob"], metrics=["roc_auc"])
        self.assertAlmostEqual(scores["roc_auc"], report.clean_scores["roc_auc"])

    def test_models_must_share_their_test_rows(self):
        y_true = np.array([0, 1] * 5)
        rows = {"y_true": y_true, "y_prob": y_true * 0.5, "patient_ids": np.arange(10)}
        with tempfile.TemporaryDirectory() as tmp:
            for model in ("mlp", "rnn"):
                (Path(tmp) / model).mkdir()
                np.savez(Path(tmp) / model / "seed42.npz", **rows)
            gaps = compare(Path(tmp), ["mlp", "rnn"], [42], n_boot=20)
            self.assertEqual(gaps["seeds"]["42"][0]["estimate"], 0.0)
            for key in ("y_true", "patient_ids"):
                other = {**rows, key: rows[key][::-1]}
                np.savez(Path(tmp) / "rnn" / "seed42.npz", **other)
                with self.assertRaisesRegex(ValueError, f"rnn has a different {key}"):
                    compare(Path(tmp), ["mlp", "rnn"], [42], n_boot=20)


if __name__ == "__main__":
    unittest.main()
