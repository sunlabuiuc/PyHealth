"""Padding of numeric series must not change a patient's prediction.

The embedding of numeric inputs has a bias, so the padded steps of a shorter
patient became nonzero vectors that the models read as data.
"""

import unittest
import warnings

import torch

from pyhealth import models
from pyhealth.datasets import create_sample_dataset
from pyhealth.datasets.utils import collate_fn_dict_with_padding

# The first step is a real one without measurements.
SHORT = [[0.0, 0.0], [1.0, 2.0], [3.0, 1.0]]
LONG = [[2.0, 1.0], [1.0, 1.0], [4.0, 2.0], [1.0, 3.0], [2.0, 2.0]]
MODELS = ["RNN", "Transformer", "StageNet", "StageAttentionNet"]


def with_times(steps):
    return [float(i) for i in range(len(steps))], steps


class TestNumericPadding(unittest.TestCase):
    def test_prediction_does_not_depend_on_the_batch(self):
        inputs = {
            "nested_sequence_floats": (SHORT, LONG),
            "stagenet_tensor": (with_times(SHORT), with_times(LONG)),
        }
        for schema, values in inputs.items():
            samples = [
                {"patient_id": f"p{i}", "labs": value, "label": i}
                for i, value in enumerate(values)
            ]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                dataset = create_sample_dataset(
                    samples, {"labs": schema}, {"label": "binary"},
                    dataset_name="numeric_padding",
                )
                alone = collate_fn_dict_with_padding([dataset[0]])
                batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
                for name in MODELS:
                    with self.subTest(schema=schema, model=name):
                        torch.manual_seed(0)
                        model = getattr(models, name)(dataset=dataset).eval()
                        with torch.no_grad():
                            expected = model(**alone)["y_prob"][0]
                            actual = model(**batch)["y_prob"][0]
                        torch.testing.assert_close(actual, expected)

    def test_transformer_truncates_the_mask_with_the_series(self):
        samples = [
            {"patient_id": f"p{i}", "labs": value, "label": i}
            for i, value in enumerate([SHORT, LONG])
        ]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dataset = create_sample_dataset(
                samples, {"labs": "nested_sequence_floats"}, {"label": "binary"},
                dataset_name="numeric_padding",
            )
            model = models.Transformer(dataset=dataset, max_seq_len=2).eval()
            batch = collate_fn_dict_with_padding([dataset[0], dataset[1]])
            with torch.no_grad():
                self.assertEqual(model(**batch)["y_prob"].shape, (2, 1))


if __name__ == "__main__":
    unittest.main()
