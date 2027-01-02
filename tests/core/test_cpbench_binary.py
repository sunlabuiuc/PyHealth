"""Binary tasks through the CPBench classification adapters and output caches."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask, make_splits
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import (
    CPBench,
    load_model_predictions,
    save_model_predictions,
)
from pyhealth.benchmarks.cpbench.shared.classification import (
    encode_binary_labels,
    predict_classification_set_batch,
    require_classification_model,
)
from pyhealth.benchmarks.cpbench.shared.model_outputs import collect_model_predictions
from pyhealth.calib.predictionset import (
    LABEL,
    BaseConformal,
    ClusterLabel,
    CovariateLabel,
)
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP

METRICS = ("accuracy", "miscoverage_overall_ps", "set_size")


def make_evaluation(method_class, method_params, *, mode="binary", seed=17):
    return Evaluation(
        {
            "dataset": {
                "class": SyntheticDataset,
                "params": {"seed": 5, "mode": mode},
            },
            "task": {"class": SyntheticTask, "params": {"mode": mode}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 1},
            },
            "method": {
                "class": method_class,
                "params": method_params,
                "options": {"calibration_kwargs": {}},
            },
            "metrics": list(METRICS),
            "protocol": {
                "split": {
                    "class": PatientSplit,
                    "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
                },
                "seed": seed,
                "batch_size": 16,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        }
    )


def run(evaluation, **kwargs):
    return CPBench().evaluate([evaluation], **kwargs)[evaluation]


METHODS = {
    "BaseConformal": (BaseConformal, {"alpha": 0.1, "random_state": 17}),
    "LABEL": (LABEL, {"alpha": 0.1}),
    "ClusterLabel": (ClusterLabel, {"alpha": 0.1, "n_clusters": 2, "random_state": 17}),
    "CovariateLabel": (CovariateLabel, {"alpha": 0.1, "random_state": 17}),
}


class TestBinarySyntheticData(unittest.TestCase):
    def test_binary_mode_generates_zero_one_labels(self):
        splits = make_splits(mode="binary")
        for role, dataset in splits.items():
            labels = {float(dataset[i]["label"].reshape(-1)[0]) for i in range(len(dataset))}
            self.assertEqual(labels, {0.0, 1.0}, role)


class TestBinaryHelpers(unittest.TestCase):
    def test_require_classification_model(self):
        self.assertEqual(require_classification_model(SimpleNamespace(mode="binary")), "binary")
        self.assertEqual(
            require_classification_model(SimpleNamespace(mode="multiclass")), "multiclass"
        )
        for mode in ("multilabel", "regression", None):
            with self.subTest(mode=mode):
                with self.assertRaisesRegex(ValueError, "multiclass or binary"):
                    require_classification_model(SimpleNamespace(mode=mode))
        with self.assertRaises(ValueError):
            require_classification_model(object())

    def test_encode_binary_labels(self):
        encoded = encode_binary_labels(np.array([[0.0], [1.0], [1.0]]))
        self.assertEqual(encoded.tolist(), [0, 1, 1])
        self.assertEqual(encoded.dtype, np.int64)
        self.assertEqual(encode_binary_labels(np.array([1.0, 0.0])).tolist(), [1, 0])
        for bad in (np.array([[0.5]]), np.array([[2.0]]), np.array([[0, 1]])):
            with self.subTest(bad=bad.tolist()):
                with self.assertRaisesRegex(ValueError, "one 0/1 value"):
                    encode_binary_labels(bad)

    def test_binary_batch_is_expressed_over_two_class_columns(self):
        predictor = lambda x: {
            "y_prob": torch.tensor([[0.25], [0.75]]),
            "y_predset": torch.tensor([[True, False], [True, True]]),
        }
        batch = {"x": torch.zeros(2, 1), "label": torch.tensor([[0.0], [1.0]])}
        out = predict_classification_set_batch(
            predictor, batch, ["x"], "label", binary=True
        )
        self.assertEqual(out["y_true"].tolist(), [0, 1])
        self.assertEqual(out["y_true"].dtype, np.int64)
        np.testing.assert_allclose(out["y_prob"], [[0.75, 0.25], [0.25, 0.75]])
        self.assertEqual(out["y_predset"].tolist(), [[True, False], [True, True]])

    def test_multiclass_batch_is_unchanged_by_default(self):
        predictor = lambda x: {"y_prob": x, "y_predset": x > 0.5}
        batch = {"x": torch.tensor([[0.8, 0.2]]), "label": torch.tensor([0])}
        out = predict_classification_set_batch(predictor, batch, ["x"], "label")
        self.assertEqual(out["y_true"].tolist(), [0])
        np.testing.assert_allclose(out["y_prob"], [[0.8, 0.2]])

    def test_collected_binary_outputs_use_integer_labels(self):
        class Model:
            mode = "binary"
            feature_keys, label_keys = ["x"], ["label"]

            def __call__(self, x):
                return {"y_prob": torch.full((len(x), 1), 0.5)}

        samples = [
            {"x": torch.tensor([0.0, 1.0]), "label": torch.tensor([float(i % 2)])}
            for i in range(4)
        ]
        values = collect_model_predictions(
            Model(), {"test": samples}, {"test": ("y_prob",)}, batch_size=2
        )
        self.assertEqual(values["test"]["y_true"].tolist(), [0, 1, 0, 1])
        self.assertTrue(np.issubdtype(values["test"]["y_true"].dtype, np.integer))
        self.assertEqual(values["test"]["y_true"].ndim, 1)


class TestBinaryPredictionArtifacts(unittest.TestCase):
    def _save(self, path, **override):
        outputs = {
            "y_true": np.array([0, 1, 1]),
            "y_prob": np.array([[0.2], [0.7], [0.9]]),
            "logit": np.array([[-1.0], [0.8], [2.0]]),
        }
        outputs.update(override.pop("outputs", {}))
        save_model_predictions(
            {"test": outputs},
            path,
            mode=override.pop("mode", "binary"),
            label_key="label",
            class_labels=override.pop("class_labels", [0, 1]),
        )

    def test_valid_binary_artifact_round_trips(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            self._save(path)
            predictions, metadata = load_model_predictions(path)
        self.assertEqual(metadata["mode"], "binary")
        self.assertEqual(predictions["test"]["y_true"].tolist(), [0, 1, 1])

    def test_one_dimensional_probabilities_are_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            self._save(Path(tmp) / "m.npz", outputs={"y_prob": np.array([0.2, 0.7, 0.9])})

    def test_invalid_binary_artifacts_are_rejected(self):
        cases = {
            "float labels": dict(outputs={"y_true": np.array([0.0, 1.0, 1.0])}),
            "label outside 0/1": dict(outputs={"y_true": np.array([0, 2, 1])}),
            "two-column y_prob": dict(
                outputs={"y_prob": np.array([[0.8, 0.2], [0.3, 0.7], [0.1, 0.9]])}
            ),
            "probability above one": dict(outputs={"y_prob": np.array([[0.2], [1.7], [0.9]])}),
            "wrong logit shape": dict(outputs={"logit": np.zeros((3, 2))}),
            "no class labels": dict(class_labels=None),
            "three class labels": dict(class_labels=[0, 1, 2]),
        }
        for label, override in cases.items():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises(ValueError):
                        self._save(Path(tmp) / "m.npz", **override)


class TestBinaryAdapters(unittest.TestCase):
    def test_every_classification_adapter_runs_a_binary_task(self):
        for name, (method_class, params) in METHODS.items():
            with self.subTest(method=name):
                result = run(make_evaluation(method_class, params))
                self.assertEqual(result.status, "success", result.metadata)
                self.assertEqual(result.metadata["class_labels"], [0, 1])
                self.assertTrue(0.0 <= float(result.metrics["accuracy"]) <= 1.0)
                self.assertTrue(0.0 <= float(result.metrics["set_size"]) <= 2.0)
                self.assertTrue(
                    0.0 <= float(result.metrics["miscoverage_overall_ps"]) <= 1.0
                )

    def test_saved_predictions_reproduce_the_reported_metrics_by_hand(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = run(
                make_evaluation(*METHODS["BaseConformal"]), cache_dir=Path(tmp) / "cache"
            )
            self.assertEqual(result.status, "success", result.metadata)
            with np.load(result.artifact) as saved:
                y_true, y_prob, y_predset = (
                    saved["y_true"], saved["y_prob"], saved["y_predset"],
                )
        n = len(y_true)
        self.assertEqual(y_prob.shape, (n, 2))
        self.assertEqual(y_predset.shape, (n, 2))
        self.assertEqual(y_true.ndim, 1)
        self.assertTrue(np.isin(y_true, [0, 1]).all())
        np.testing.assert_allclose(y_prob.sum(axis=1), 1.0, atol=1e-6)
        covered = y_predset[np.arange(n), y_true].astype(float).mean()
        self.assertAlmostEqual(
            float(result.metrics["miscoverage_overall_ps"]), 1.0 - covered, places=6
        )
        self.assertAlmostEqual(
            float(result.metrics["accuracy"]),
            float((y_prob.argmax(axis=1) == y_true).mean()),
            places=6,
        )
        self.assertAlmostEqual(
            float(result.metrics["set_size"]), float(y_predset.sum(axis=1).mean()), places=6
        )

    def test_cached_replay_matches_a_fresh_run(self):
        evaluation = make_evaluation(*METHODS["LABEL"])
        fresh = run(evaluation)
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "cache"
            first = run(evaluation, cache_dir=cache)
            base_outputs = sorted((cache / "cpbench" / "predictions" / "base").rglob("*.npz"))
            self.assertTrue(base_outputs, "base outputs were not cached")
            second = run(evaluation, cache_dir=cache)
        for other in (first, second):
            self.assertEqual(other.status, "success", other.metadata)
            for name in METRICS:
                np.testing.assert_allclose(
                    np.asarray(fresh.metrics[name], dtype=float),
                    np.asarray(other.metrics[name], dtype=float),
                    err_msg=name,
                )

    def test_multilabel_models_are_still_rejected(self):
        result = run(make_evaluation(*METHODS["BaseConformal"], mode="multilabel"))
        self.assertEqual(result.status, "failed")
        self.assertIn("multiclass or binary", str(result.metadata))


if __name__ == "__main__":
    unittest.main()
