"""GroupConditionalConformal's native procedures through CPBench's adapter API."""

import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from examples.cpbench.synthetic_data import (
    GroupedSyntheticDataset,
    SyntheticDataset,
    SyntheticTask,
)
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.benchmark import _seeded
from pyhealth.benchmarks.cpbench.shared import evaluation_preparation
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    prepare_evaluation,
)
from pyhealth.calib.predictionset import GroupConditionalConformal
from pyhealth.datasets import get_dataloader
from pyhealth.metrics import multiclass_metrics_fn
from pyhealth.models import BaseModel
from tests.core.test_cpbench import evaluation

METRICS = ["accuracy", "set_size", "miscoverage_overall_ps"]


class SiteDataset(GroupedSyntheticDataset):
    def __init__(self, **kwargs):
        super().__init__(group_key="site", **kwargs)


class TwoInputTask(SyntheticTask):
    """A task with an input that OneInputModel does not read."""

    input_schema = {"x": "tensor", "unused": "tensor"}

    def __init__(self):
        super().__init__()

    def __call__(self, sample):
        return [{**sample, "unused": sample["x"]}]


class OneInputModel(BaseModel):
    """Reads one of the task's inputs, like models that drop an STFT input."""

    def __init__(self, dataset):
        super().__init__(dataset=dataset)
        self.feature_keys = ["x"]
        self.label_key = self.label_keys[0]
        self.linear = torch.nn.Linear(3, 3)

    def forward(self, x, label=None, **kwargs):
        logit = self.linear(x.to(self.device).float())
        output = {"logit": logit, "y_prob": torch.softmax(logit, dim=1)}
        if label is not None:
            output["y_true"] = label.to(self.device)
            output["loss"] = torch.nn.functional.cross_entropy(logit, output["y_true"])
        return output


def grouped_evaluation(
    method_params=None, options=None, dataset=GroupedSyntheticDataset
):
    ev = evaluation(
        GroupConditionalConformal,
        method_params=method_params or {"alpha": 0.2, "random_state": 42},
        options=options,
        metrics=METRICS,
    )
    params = ev.to_dict()
    params["dataset"]["class"] = dataset
    return Evaluation.from_dict(params)


def native_predictions(ev):
    """Reference run using the method's own dataset-based calibrate and forward."""
    with _seeded(ev.params["protocol"]["seed"]):
        params, splits, model = prepare_evaluation(ev, required=("calibration", "test"))
        native = GroupConditionalConformal(model, **params["method"]["params"])
        native.calibrate(cal_dataset=splits["calibration"])

        y_true, y_prob, y_predset = [], [], []
        with torch.no_grad():
            for batch in get_dataloader(splits["test"], 5, shuffle=False):
                output = native(
                    x=batch["x"], **{native.group_key: batch[native.group_key]}
                )
                y_true.append(batch["label"].numpy())
                y_prob.append(output["y_prob"].numpy())
                y_predset.append(output["y_predset"].numpy())

    return {
        "y_true": np.concatenate(y_true),
        "y_prob": np.concatenate(y_prob),
        "y_predset": np.concatenate(y_predset),
    }


class TestGroupConditionalAdapter(unittest.TestCase):
    def assert_matches_native(self, result, ev):
        self.assertEqual(result.status, "success", result.metadata)
        expected = multiclass_metrics_fn(**native_predictions(ev), metrics=METRICS)
        for name, value in expected.items():
            self.assertAlmostEqual(result.metrics[name], value)
        self.assertEqual(result.metadata["class_labels"], [0, 1, 2])

    def test_matches_native(self):
        for method_params in (
            {"alpha": 0.2, "random_state": 42},
            {"alpha": {"a": 0.1, "b": 0.3}, "score_type": "aps", "random_state": 7},
        ):
            with self.subTest(method_params=method_params):
                ev = grouped_evaluation(method_params)
                before = ev.to_dict()
                result = CPBench().evaluate([ev])[ev]
                self.assertEqual(ev.to_dict(), before)
                self.assert_matches_native(result, ev)
                self.assertIsNone(result.artifact)

    def test_custom_group_key(self):
        ev = grouped_evaluation(
            {"alpha": 0.2, "group_key": "site", "random_state": 42},
            dataset=SiteDataset,
        )
        self.assert_matches_native(CPBench().evaluate([ev])[ev], ev)

    def test_cached_outputs_match_native(self):
        ev = grouped_evaluation()
        with tempfile.TemporaryDirectory() as directory:
            first = CPBench().evaluate([ev], cache_dir=directory)[ev]
            again = CPBench().evaluate([ev], cache_dir=directory)[ev]

        self.assert_matches_native(first, ev)
        self.assertEqual(again.metrics, first.metrics)
        self.assertIsNotNone(first.artifact)

    def test_cache_works_when_the_model_reads_only_some_inputs(self):
        params = grouped_evaluation().to_dict()
        params["task"] = {"class": TwoInputTask}
        params["model"] = {"class": OneInputModel, "training": {"epochs": 1}}
        ev = Evaluation(
            {**grouped_evaluation().params, "task": params["task"],
             "model": params["model"]}
        )
        with tempfile.TemporaryDirectory() as directory:
            fresh = CPBench().evaluate([ev])[ev]
            cached = CPBench().evaluate([ev], cache_dir=directory)[ev]

        self.assertEqual(fresh.status, "success", fresh.metadata)
        self.assertEqual(cached.status, "success", cached.metadata)
        self.assertEqual(cached.metrics, fresh.metrics)

    def test_cached_rows_must_match_rebuilt_samples(self):
        ev = grouped_evaluation()
        with tempfile.TemporaryDirectory() as directory:
            CPBench().evaluate([ev], cache_dir=directory)
            with patch.object(
                evaluation_preparation,
                "_sample_hashes",
                lambda features, count: np.zeros((count, 32), dtype=np.uint8),
            ):
                result = CPBench().evaluate([ev], cache_dir=directory)[ev]

        self.assertEqual(result.status, "failed")
        self.assertIn("do not match the cached predictions", result.metadata["error"])

    def test_missing_group_field_fails(self):
        ev = grouped_evaluation(dataset=SyntheticDataset)
        result = CPBench().evaluate([ev])[ev]

        self.assertEqual(result.status, "failed")
        self.assertIn("'subgroup'", result.metadata["error"])

    def test_calibration_arguments_are_rejected(self):
        ev = grouped_evaluation(options={"calibration_kwargs": {"groups": [0]}})
        result = CPBench().evaluate([ev])[ev]

        self.assertEqual(result.status, "failed")
        self.assertIn("supplies", result.metadata["error"])


if __name__ == "__main__":
    unittest.main()
