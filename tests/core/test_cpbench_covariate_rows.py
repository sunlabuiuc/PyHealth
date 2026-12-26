"""Per-point test embeddings reach CovariateLabel, aligned with their samples."""

import unittest
import warnings

import numpy as np
import torch

from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.adapters.covariate_label import _RowEmbeddings
from pyhealth.benchmarks.cpbench.shared.classification import (
    predict_classification_set_batch,
)
from tests.core.test_cpbench_covariate import covariate_evaluation


def fallback_warnings(caught):
    return [w for w in caught if "without test_embeddings" in str(w.message)]


class TestRowEmbeddings(unittest.TestCase):
    def test_rows_are_handed_out_in_order(self):
        embeddings = np.arange(20, dtype=np.float32).reshape(10, 2)
        rows = _RowEmbeddings(embeddings, "label")
        first = rows({"label": [0, 1, 2, 3]})["test_embeddings"]
        second = rows({"label": [0, 1, 2, 3]})["test_embeddings"]
        third = rows({"label": [0, 1]})["test_embeddings"]
        np.testing.assert_array_equal(np.concatenate([first, second, third]), embeddings)
        rows.finish()

    def test_more_samples_than_embeddings_is_an_error(self):
        rows = _RowEmbeddings(np.zeros((3, 2)), "label")
        with self.assertRaisesRegex(ValueError, "fewer test embeddings"):
            rows({"label": [0, 1, 2, 3]})

    def test_unused_embeddings_are_an_error(self):
        rows = _RowEmbeddings(np.zeros((5, 2)), "label")
        rows({"label": [0, 1, 2]})
        with self.assertRaisesRegex(ValueError, "5 test embeddings but 3 test samples"):
            rows.finish()


class TestExtraInputs(unittest.TestCase):
    def test_extra_inputs_reach_the_predictor_and_are_not_returned(self):
        seen = {}

        def predictor(x, scale):
            seen["scale"] = scale
            return {"y_prob": x, "y_predset": x > 0.5}

        batch = {"x": torch.tensor([[0.8, 0.2]]), "label": torch.tensor([0])}
        out = predict_classification_set_batch(
            predictor, batch, ["x"], "label", extra_inputs=lambda b: {"scale": 3}
        )
        self.assertEqual(seen["scale"], 3)
        self.assertNotIn("scale", out)

    def test_without_extra_inputs_nothing_changes(self):
        predictor = lambda x: {"y_prob": x, "y_predset": x > 0.5}
        batch = {"x": torch.tensor([[0.8, 0.2]]), "label": torch.tensor([0])}
        out = predict_classification_set_batch(predictor, batch, ["x"], "label")
        self.assertEqual(out["y_true"].tolist(), [0])


class TestAdapterUsesPerPointEmbeddings(unittest.TestCase):
    def run_with(self, batch_size, **kwargs):
        ev = covariate_evaluation(training={"epochs": 1}, **kwargs)
        ev.params["protocol"]["batch_size"] = batch_size
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = CPBench().evaluate([ev])[ev]
        self.assertEqual(result.status, "success", result.metadata)
        return result, caught

    def test_a_mismatch_between_test_samples_and_embeddings_fails_the_run(self):
        from unittest.mock import patch

        from pyhealth.benchmarks.cpbench.adapters import covariate_label

        original = covariate_label._extract_embeddings
        calls = []

        def extra_row_for_test(model, dataset, batch_size):
            embeddings = original(model, dataset, batch_size)
            calls.append(len(embeddings))
            if len(calls) == 2:  # the test split is extracted second
                embeddings = np.concatenate([embeddings, embeddings[:1]])
            return embeddings

        ev = covariate_evaluation(training={"epochs": 1})
        with patch.object(covariate_label, "_extract_embeddings", extra_row_for_test):
            result = CPBench().evaluate([ev])[ev]
        self.assertEqual(result.status, "failed")
        self.assertIn("test embeddings but", result.metadata["error"])

    def test_the_fixed_threshold_fallback_is_not_used(self):
        _, caught = self.run_with(5)
        self.assertEqual(fallback_warnings(caught), [])


if __name__ == "__main__":
    unittest.main()
