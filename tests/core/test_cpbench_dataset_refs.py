"""Task parameters may refer to the dataset ("@dataset.<attribute>")."""

import unittest
from types import SimpleNamespace

from examples.cpbench.synthetic_data import SyntheticDataset, SyntheticTask
from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    load_splits,
    resolve_dataset_refs,
)
from pyhealth.datasets import PatientSplit

SPLIT = {"class": PatientSplit, "params": {"ratios": [0.4, 0.4, 0.2], "seed": 0}}


class DatasetWithFile(SyntheticDataset):
    reference_file = "/data/reference.csv"


class RecordingTask(SyntheticTask):
    seen = []

    def __init__(self, mode="multiclass", source=None):
        super().__init__(mode)
        RecordingTask.seen.append(source)


class ResolveDatasetRefs(unittest.TestCase):
    def setUp(self):
        self.dataset = SimpleNamespace(path="/data/x.csv", count=3, _private="no")

    def test_reference_is_replaced_by_the_attribute(self):
        self.assertEqual(
            resolve_dataset_refs({"p": "@dataset.path"}, self.dataset),
            {"p": "/data/x.csv"},
        )

    def test_non_references_are_untouched(self):
        params = {
            "a": "plain",
            "b": 7,
            "c": ["@dataset.path"],
            "d": None,
            "e": "dataset.path",
            "f": "x@dataset.path",
        }
        self.assertEqual(resolve_dataset_refs(params, self.dataset), params)

    def test_non_string_attribute_values_are_kept_as_they_are(self):
        self.assertEqual(
            resolve_dataset_refs({"n": "@dataset.count"}, self.dataset), {"n": 3}
        )

    def test_input_is_not_modified(self):
        params = {"p": "@dataset.path"}
        resolve_dataset_refs(params, self.dataset)
        self.assertEqual(params, {"p": "@dataset.path"})

    def test_missing_attribute_names_parameter_and_attribute(self):
        with self.assertRaisesRegex(ValueError, "'p'.*'nope'.*SimpleNamespace"):
            resolve_dataset_refs({"p": "@dataset.nope"}, self.dataset)

    def test_private_and_dotted_names_are_refused(self):
        for reference in ("@dataset._private", "@dataset.path.upper", "@dataset.", "@dataset.__class__"):
            with self.assertRaises(ValueError, msg=reference):
                resolve_dataset_refs({"p": reference}, self.dataset)


class LoadSplitsResolvesRefs(unittest.TestCase):
    def setUp(self):
        RecordingTask.seen = []

    def test_task_receives_dataset_value(self):
        load_splits(
            {"class": DatasetWithFile},
            {"class": RecordingTask, "params": {"source": "@dataset.reference_file"}},
            SPLIT,
        )
        self.assertEqual(RecordingTask.seen, ["/data/reference.csv"])

    def test_plain_task_params_still_work(self):
        load_splits(
            {"class": DatasetWithFile},
            {"class": RecordingTask, "params": {"source": "literal"}},
            SPLIT,
        )
        self.assertEqual(RecordingTask.seen, ["literal"])

    def test_unknown_attribute_fails_before_any_task_is_built(self):
        with self.assertRaisesRegex(ValueError, "does not have"):
            load_splits(
                {"class": DatasetWithFile},
                {"class": RecordingTask, "params": {"source": "@dataset.nope"}},
                SPLIT,
            )
        self.assertEqual(RecordingTask.seen, [])

    def test_specs_are_left_as_written(self):
        task_spec = {"class": RecordingTask, "params": {"source": "@dataset.reference_file"}}
        load_splits({"class": DatasetWithFile}, task_spec, SPLIT)
        self.assertEqual(task_spec["params"], {"source": "@dataset.reference_file"})


if __name__ == "__main__":
    unittest.main()
