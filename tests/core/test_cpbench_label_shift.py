"""Label-shift target frequencies in CPBench."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation as preparation
from pyhealth.benchmarks.cpbench.shared.label_shift import target_label_distribution
from pyhealth.calib.predictionset import LABEL, LabelShift
from pyhealth.datasets import PatientSplit, get_dataloader
from pyhealth.models import MLP

METRICS = ["miscoverage_overall_ps", "set_size"]


def evaluation(mode="multiclass", *, source="bbse", method=LabelShift, calibration=None):
    options = {"calibration_kwargs": calibration or {}}
    if source is not None:
        options["target_label_dist"] = source
    return Evaluation({
        "dataset": {"class": SyntheticDataset, "params": {"seed": 5, "mode": mode}},
        "task": {"class": SyntheticTask, "params": {"mode": mode}},
        "model": {"class": MLP, "params": {"embedding_dim": 8, "hidden_dim": 8}, "training": {"epochs": 5}},
        "method": {"class": method, "params": {"alpha": 0.2}, "options": options},
        "metrics": list(METRICS),
        "protocol": {
            "split": {"class": PatientSplit, "params": {"ratios": [0.4, 0.4, 0.2], "seed": 3}},
            "seed": 3, "batch_size": 16, "device": "cpu", "order": "dataset", "feedback": "none",
        },
    })


def run(item, cache_dir=None):
    return CPBench().evaluate([item], cache_dir=cache_dir)[item]


class TestEstimate(unittest.TestCase):
    def sample(self, rng, counts, confusion):
        """Soft predictions whose class-conditional mean is the confusion column."""
        labels = np.repeat(np.arange(len(counts)), counts)
        return {"y_true": labels, "y_prob": confusion.T[labels]}

    def test_recovers_the_target_through_an_imperfect_model(self):
        rng = np.random.default_rng(0)
        confusion = np.array([[0.7, 0.2, 0.1], [0.2, 0.6, 0.3], [0.1, 0.2, 0.6]])  # columns sum to 1
        calibration = self.sample(rng, [60, 30, 10], confusion)
        test = self.sample(rng, [10, 20, 70], confusion)
        np.testing.assert_allclose(target_label_distribution("bbse", calibration, test, 3), [0.1, 0.2, 0.7])
        np.testing.assert_allclose(target_label_distribution("oracle", calibration, test, 3), [0.1, 0.2, 0.7])
        blind = {**test, "y_true": np.zeros(100, int)}  # bbse never reads test labels
        np.testing.assert_allclose(target_label_distribution("bbse", calibration, blind, 3), [0.1, 0.2, 0.7])

    def test_negative_ratios_are_clipped(self):
        confusion = np.array([[0.8, 0.2], [0.2, 0.8]])
        calibration = self.sample(None, [50, 50], confusion)
        extreme = {"y_prob": np.array([[0.95, 0.05]]), "y_true": np.array([0])}
        np.testing.assert_allclose(target_label_distribution("bbse", calibration, extreme, 2), [1.0, 0.0])

    def test_oracle_counts_absent_classes(self):
        test = {"y_true": np.array([1, 1, 1, 0])}
        np.testing.assert_allclose(target_label_distribution("oracle", {}, test, 3), [0.25, 0.75, 0.0])

    def test_failures(self):
        eye = np.eye(3)
        good = {"y_prob": eye, "y_true": np.arange(3)}
        with self.assertRaisesRegex(ValueError, "every class"):
            target_label_distribution("bbse", {"y_prob": eye[:2], "y_true": np.arange(2)}, good, 3)
        flat = {"y_prob": np.full((3, 3), 1 / 3), "y_true": np.arange(3)}
        with self.assertRaisesRegex(ValueError, "invert"):
            target_label_distribution("bbse", flat, good, 3)
        with self.assertRaisesRegex(ValueError, "one of"):
            target_label_distribution("mlls", good, good, 3)


class TestAdapter(unittest.TestCase):
    def direct(self, item, source, mode):
        with _seeded(3):
            _, splits, model = preparation.prepare_evaluation(item, required=("calibration", "test"))
            parts = {}
            for role in ("calibration", "test"):
                batch = next(iter(get_dataloader(splits[role], len(splits[role]), shuffle=False)))
                with torch.no_grad():
                    prob = model(x=batch["x"])["y_prob"].numpy()
                if mode == "binary":
                    prob = np.concatenate([1 - prob, prob], axis=1)
                parts[role] = {"y_prob": prob, "y_true": batch["label"].numpy().reshape(-1).astype(int)}
            target = target_label_distribution(source, parts["calibration"], parts["test"], prob.shape[1])
            method = LabelShift(model, alpha=0.2)
            method.calibrate(splits["calibration"], target_label_dist=target)
            batch = next(iter(get_dataloader(splits["test"], len(splits["test"]), shuffle=False)))
            with torch.no_grad():
                sets = method(x=batch["x"])["y_predset"].numpy()
        truth = parts["test"]["y_true"]
        return target, sets.sum(1).mean(), 1 - sets[np.arange(len(truth)), truth].mean()

    def test_equals_labelshift_with_the_estimated_frequencies(self):
        for mode in ("multiclass", "binary"):
            for source in ("oracle", "bbse"):
                with self.subTest(mode=mode, source=source):
                    item = evaluation(mode, source=source)
                    target, size, miss = self.direct(item, source, mode)
                    with tempfile.TemporaryDirectory() as directory:
                        results = [run(item), run(item, Path(directory))]
                    for result in results:
                        self.assertEqual(result.status, "success", result.metadata)
                        self.assertAlmostEqual(float(result.metrics["set_size"]), size)
                        self.assertAlmostEqual(float(result.metrics["miscoverage_overall_ps"]), miss)
                        np.testing.assert_allclose(result.metadata["target_label_dist"], target, atol=1e-6)
                        self.assertEqual(result.metadata["target_label_source"], source)

    def test_supplied_frequencies_still_work(self):
        result = run(evaluation(source=None, calibration={"target_label_dist": [0.2, 0.3, 0.5]}))
        self.assertEqual(result.status, "success", result.metadata)
        self.assertNotIn("target_label_source", result.metadata)

    def test_misuse_fails_before_preparation(self):
        cases = (
            (evaluation(method=LABEL), "only LabelShift"),
            (evaluation(calibration={"target_label_dist": [0.2, 0.3, 0.5]}), "not both"),
            (evaluation(source="mlls"), "one of"),
        )
        for item, message in cases:
            with self.subTest(message=message), patch(
                "pyhealth.benchmarks.cpbench.adapters.fixed_calibration.prepare_evaluation",
                side_effect=AssertionError("must fail before preparation"),
            ):
                result = run(item)
            self.assertEqual(result.status, "failed")
            self.assertIn(message, str(result.metadata))


if __name__ == "__main__":
    unittest.main()
