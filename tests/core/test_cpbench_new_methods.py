"""The methods added to the fixed-calibration adapter, the base-model fallbacks,
AUROC with a missing class and the checkpoint-processor fallback."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.adapters import ADAPTERS, fixed_calibration
from pyhealth.benchmarks.cpbench.shared.classification import score_multiclass_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import load_splits
from pyhealth.benchmarks.cpbench.shared.model_outputs import collect_model_predictions
from pyhealth.calib.predictionset import (
    RLCP,
    CalibratedMassSet,
    ConditionalCalibration,
    FixedTopK,
    FullSet,
    OrdinalAPS,
    PACConformal,
    SelectiveLTT,
    TrivialRandomized,
)
from pyhealth.datasets import BaseDataset, PatientSplit, create_sample_dataset
from pyhealth.models import MLP
from tests.core.test_cpbench import evaluation

METRICS = ["accuracy", "set_size", "miscoverage_overall_ps"]
METHODS = {
    SelectiveLTT: {"alpha": 0.5, "delta": 0.5, "min_accepted": 1},
    PACConformal: {"alpha": 0.2, "delta": 0.5},
    RLCP: {"alpha": 0.2, "random_state": 0},
    ConditionalCalibration: {"alpha": 0.2, "random_state": 0},
    FullSet: {"alpha": 0.2},
    CalibratedMassSet: {"alpha": 0.2},
    FixedTopK: {"alpha": 0.2, "k": 2},
    OrdinalAPS: {"alpha": 0.2},
    TrivialRandomized: {"alpha": 0.2, "random_state": 0},
}


def new_method_evaluation(method, mode="multiclass"):
    return evaluation(
        method,
        mode=mode,
        model_class=MLP,
        model_params={"embedding_dim": 4, "hidden_dim": 4},
        method_params=METHODS[method],
        dataset_params={"n_train": 30, "n_calibration": 60, "n_test": 12},
        metrics=METRICS,
        training={"epochs": 1},
    )


class TestNewMethods(unittest.TestCase):
    def test_every_new_method_runs_through_its_adapter(self):
        for method in METHODS:
            with self.subTest(method=method.__name__):
                self.assertIs(ADAPTERS[method], fixed_calibration)
                result = fixed_calibration.run(new_method_evaluation(method), None)
                self.assertEqual(result.status, "success")
                self.assertTrue(0.0 <= result.metrics["miscoverage_overall_ps"] <= 1.0)
                size = float(np.mean(result.metrics["set_size"]))
                self.assertTrue(0.0 <= size <= 3.0, size)

    def test_the_trivial_sets_have_their_known_sizes(self):
        for method, size in ((FullSet, 3.0), (FixedTopK, 2.0)):
            with self.subTest(method=method.__name__):
                result = fixed_calibration.run(new_method_evaluation(method), None)
                self.assertEqual(float(np.mean(result.metrics["set_size"])), size)

    def test_rlcp_asks_for_the_embeddings(self):
        outputs = fixed_calibration.required_model_outputs(new_method_evaluation(RLCP))
        self.assertIn("embed", outputs["calibration"])
        self.assertIn("embed", outputs["test"])
        outputs = fixed_calibration.required_model_outputs(new_method_evaluation(FullSet))
        self.assertEqual(outputs, {"calibration": ("y_prob",), "test": ("y_prob",)})


class FakeModel(torch.nn.Module):
    """Stands in for a base model: ``forward`` returns what ``outputs`` makes."""

    feature_keys, label_keys = ["x"], ["label"]

    def __init__(self, mode, outputs):
        super().__init__()
        self.mode, self.outputs = mode, outputs

    def forward(self, **batch):
        return self.outputs(batch)


def samples(labels, mode="multiclass", **processors):
    return create_sample_dataset(
        [{"patient_id": str(i), "x": [float(i), 1.0], "extra": [2.0], "label": y} for i, y in enumerate(labels)],
        {"x": "tensor", "extra": "tensor"},
        {"label": mode},
        in_memory=True,
        **processors,
    )


class TestBaseModelFallbacks(unittest.TestCase):
    def test_a_model_that_returns_only_the_embedding_is_called_again(self):
        def outputs(batch):
            if batch.get("embed"):
                return {"embed": batch["x"] * 2}
            return {"y_prob": batch["x"].softmax(dim=1)}

        data = {"test": samples([0, 1, 1])}
        values = collect_model_predictions(
            FakeModel("multiclass", outputs), data, {"test": ("y_prob", "embed")}, 2
        )["test"]
        np.testing.assert_allclose(values["embed"][:, 0], [0.0, 2.0, 4.0])
        self.assertEqual(values["y_prob"].shape, (3, 2))

    def test_a_missing_logit_is_recovered_from_the_probability(self):
        probability = torch.tensor([[0.2], [0.5], [0.9]])
        model = FakeModel("binary", lambda batch: {"y_prob": probability})
        values = collect_model_predictions(
            model, {"test": samples([0, 1, 1], "binary")}, {"test": ("logit",)}, 3
        )["test"]
        np.testing.assert_allclose(values["logit"], torch.logit(probability).numpy(), rtol=1e-5)

    def test_inputs_a_model_declares_beyond_its_features_are_passed_in(self):
        seen = []

        def outputs(batch):
            seen.append(sorted(batch))
            return {"y_prob": batch["x"].softmax(dim=1)}

        model = FakeModel("multiclass", outputs)
        model.extra_input_keys = ("extra",)
        collect_model_predictions(model, {"test": samples([0, 1])}, {"test": ("y_prob",)}, 2)
        self.assertEqual(seen, [["extra", "x"]])


class TestAurocWithAMissingClass(unittest.TestCase):
    def test_auroc_is_nan_and_the_other_metrics_are_kept(self):
        probability = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1], [0.6, 0.3, 0.1]])
        predictions = {
            "y_true": np.array([0, 1, 0]),  # class 2 never occurs
            "y_prob": probability,
            "y_predset": probability >= 0.2,
        }
        result = score_multiclass_predictions(
            predictions, ["accuracy", "roc_auc_macro_ovr"], {"a": 0, "b": 1, "c": 2}
        )
        self.assertEqual(result.status, "success")
        self.assertTrue(np.isnan(result.metrics["roc_auc_macro_ovr"]))
        self.assertEqual(result.metrics["accuracy"], 1.0)


class TestCheckpointVocabulary(unittest.TestCase):
    def test_a_rebuilt_cache_with_other_indices_uses_the_checkpoints_processors(self):
        checkpoint = samples([0, 1, 2])
        calls = []

        class Rebuilt(BaseDataset):
            """Its cache lacks label 0, so it numbers labels 1 and 2 as 0 and 1."""

            def __init__(self, cache_dir=None):
                pass

            def set_task(self, task, split=None, input_processors=None, output_processors=None):
                calls.append(output_processors is not None)
                processors = (
                    {} if output_processors is None
                    else {"input_processors": input_processors, "output_processors": output_processors}
                )
                return [samples([1, 2], **processors) for _ in range(3)]

        task = SimpleNamespace(input_schema=checkpoint.input_schema, output_schema=checkpoint.output_schema)
        splits = load_splits(
            {"class": Rebuilt},
            {"class": lambda: task},
            {"class": PatientSplit, "params": {"ratios": [0.5, 0.25, 0.25]}},
            schema=checkpoint,
            cache_dir="unused",
        )
        self.assertEqual(calls, [False, True])
        self.assertEqual([int(row["label"]) for row in splits["test"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
