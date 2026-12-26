"""Per-sample data fields cached with base outputs, so cached runs can serve them."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks import Evaluation
from pyhealth.benchmarks.cpbench import load_model_predictions, save_model_predictions
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import prepare_evaluation
from pyhealth.benchmarks.cpbench.shared.model_outputs import (
    BATCH_PREFIX,
    _CachedModel,
    collect_model_predictions,
)
from pyhealth.datasets import PatientSplit
from pyhealth.models import MLP


class StubModel:
    mode = "multiclass"
    feature_keys, label_keys = ["x"], ["label"]

    def __call__(self, x):
        return {"y_prob": torch.full((len(x), 2), 0.5)}


def stub_samples(count=6):
    return [
        {
            "x": torch.tensor([float(i), 1.0]),
            "label": torch.tensor(i % 2),
            "group": f"g{i % 3}",
            "site": torch.tensor(i % 2),
        }
        for i in range(count)
    ]


def save(path, **fields):
    outputs = {
        "y_true": np.array([0, 1, 0]),
        "y_prob": np.array([[0.6, 0.4], [0.3, 0.7], [0.5, 0.5]]),
    }
    outputs.update(fields)
    save_model_predictions(
        {"test": outputs}, path, mode="multiclass", label_key="label", class_labels=[0, 1]
    )


class TestCollection(unittest.TestCase):
    def test_text_and_numeric_batch_fields_are_collected_in_order(self):
        values = collect_model_predictions(
            StubModel(),
            {"test": stub_samples()},
            {"test": ("y_prob", BATCH_PREFIX + "group", BATCH_PREFIX + "site")},
            batch_size=4,
        )["test"]
        self.assertEqual(values["batch:group"].tolist(), ["g0", "g1", "g2", "g0", "g1", "g2"])
        self.assertEqual(values["batch:site"].tolist(), [0, 1, 0, 1, 0, 1])
        self.assertEqual(values["batch:group"].dtype.kind, "U")
        self.assertEqual(values["y_prob"].shape, (6, 2))

    def test_model_outputs_never_include_batch_fields(self):
        values = collect_model_predictions(
            StubModel(), {"test": stub_samples()}, {"test": ("y_prob",)}, batch_size=4
        )["test"]
        self.assertFalse([name for name in values if name.startswith(BATCH_PREFIX)])

    def test_a_missing_batch_field_is_an_error(self):
        with self.assertRaisesRegex(ValueError, "no field 'nope'"):
            collect_model_predictions(
                StubModel(), {"test": stub_samples()},
                {"test": (BATCH_PREFIX + "nope",)}, batch_size=4,
            )


class TestValidationAndPersistence(unittest.TestCase):
    def test_text_batch_fields_round_trip_without_pickle(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.npz"
            save(path, **{"batch:group": np.array(["a", "b", "a"])})
            predictions, _ = load_model_predictions(path)
        self.assertEqual(predictions["test"]["batch:group"].tolist(), ["a", "b", "a"])

    def test_model_outputs_must_still_be_numeric(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                save(Path(tmp) / "m.npz", embed=np.array(["a", "b", "c"]))

    def test_invalid_batch_fields_are_rejected(self):
        cases = {
            "wrong length": {"batch:group": np.array(["a", "b"])},
            "object dtype": {"batch:group": np.array([{"a": 1}, {"a": 2}, {"a": 3}], dtype=object)},
            "non-finite": {"batch:score": np.array([0.1, np.nan, 0.3])},
            "empty name": {"batch:": np.array([1, 2, 3])},
        }
        for label, fields in cases.items():
            with self.subTest(case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    with self.assertRaises((ValueError, TypeError)):
                        save(Path(tmp) / "m.npz", **fields)


class TestCachedReplay(unittest.TestCase):
    def test_cached_items_carry_batch_fields_and_the_model_does_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.npz"
            save(path, **{"batch:group": np.array(["a", "b", "a"]), "batch:site": np.array([4, 5, 6])})
            predictions, metadata = load_model_predictions(path)
            model = _CachedModel({"test": predictions["test"]}, metadata, path, "cpu")
            batch = next(iter(DataLoader(model.splits["test"], batch_size=3)))
            self.assertEqual(list(batch["group"]), ["a", "b", "a"])
            self.assertEqual(batch["site"].tolist(), [4, 5, 6])
            features = {key: batch[key] for key in model.feature_keys}
            result = model(**features)
        self.assertFalse([name for name in result if name.startswith(BATCH_PREFIX)])
        self.assertIn("y_prob", result)


def make_evaluation():
    return Evaluation(
        {
            "dataset": {
                "class": SyntheticDataset,
                "params": {"seed": 5, "mode": "multiclass", "groups": 3},
            },
            "task": {"class": SyntheticTask, "params": {"mode": "multiclass"}},
            "model": {
                "class": MLP,
                "params": {"embedding_dim": 8, "hidden_dim": 8},
                "training": {"epochs": 1},
            },
            "method": {"class": dict, "params": {}},
            "metrics": ["accuracy"],
            "protocol": {
                "split": {
                    "class": PatientSplit,
                    "params": {"ratios": [0.4, 0.4, 0.2], "seed": 5},
                },
                "seed": 17,
                "batch_size": 16,
                "device": "cpu",
                "order": "dataset",
                "feedback": "none",
            },
        }
    )


def groups_of(dataset):
    loader = DataLoader(dataset, batch_size=8, collate_fn=lambda rows: [r["group"] for r in rows])
    return [group for batch in loader for group in batch]


class TestEndToEndCache(unittest.TestCase):
    def test_cached_run_serves_the_same_groups_as_a_fresh_run(self):
        outputs = {
            "calibration": ("y_prob", BATCH_PREFIX + "group"),
            "test": ("y_prob", BATCH_PREFIX + "group"),
        }
        evaluation = make_evaluation()
        _, fresh_splits, _ = prepare_evaluation(evaluation, required=("calibration", "test"))
        expected = {role: groups_of(fresh_splits[role]) for role in ("calibration", "test")}
        for role in expected:
            self.assertTrue(set(expected[role]) <= {"g0", "g1", "g2"} and expected[role])

        with tempfile.TemporaryDirectory() as tmp:
            for attempt in ("builds the cache", "replays it"):
                with self.subTest(attempt=attempt):
                    _, splits, model = prepare_evaluation(
                        evaluation, required=("calibration", "test"),
                        outputs=outputs, cache_dir=Path(tmp),
                    )
                    for role, groups in expected.items():
                        self.assertEqual(groups_of(splits[role]), groups, role)
                    self.assertIn("y_prob", model(**{
                        key: next(iter(DataLoader(splits["test"], batch_size=4)))[key]
                        for key in model.feature_keys
                    }))


if __name__ == "__main__":
    unittest.main()
