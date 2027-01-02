"""A multiclass evaluation with a single class is refused, not reported as success."""

import unittest
from types import SimpleNamespace

from pyhealth.benchmarks.cpbench.shared.classification import validate_label_encodings


def parts(vocabulary, mode):
    processor = SimpleNamespace(label_vocab=vocabulary)
    dataset = SimpleNamespace(output_processors={"label": processor})
    model = SimpleNamespace(label_keys=["label"], feature_keys=["x"], mode=mode, dataset=dataset)
    return model, {"calibration": dataset, "test": dataset}


class TestSingleClass(unittest.TestCase):
    def test_one_class_multiclass_is_refused(self):
        with self.assertRaisesRegex(ValueError, "only 1 class"):
            validate_label_encodings(*parts({"COVID": 0}, "multiclass"))

    def test_two_classes_and_other_modes_pass(self):
        self.assertEqual(validate_label_encodings(*parts({"a": 0, "b": 1}, "multiclass")), {"a": 0, "b": 1})
        self.assertEqual(validate_label_encodings(*parts({"a": 0}, "multilabel")), {"a": 0})


if __name__ == "__main__":
    unittest.main()
