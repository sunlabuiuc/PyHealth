"""Logistic regression requires processors that describe each batch field."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import LogisticRegression
from pyhealth.tasks import MedPatchMortalityMIMIC4


class TestLogisticFeatureSchema(unittest.TestCase):
    def test_rejects_every_unsupported_feature_before_the_first_batch(self):
        task = MedPatchMortalityMIMIC4(image_size=8)
        samples = [
            {"patient_id": f"demo-{i}", "cxr": None, "radiology": "alpha", "label": i}
            for i in range(2)
        ]
        dataset = create_sample_dataset(
            samples,
            {key: task.input_schema[key] for key in ("cxr", "radiology")},
            {"label": "binary"},
        )
        with self.assertRaisesRegex(ValueError, "cxr.*radiology.*tensor"):
            LogisticRegression(dataset)

    def test_explicit_numeric_vectors_run(self):
        samples = [
            {"patient_id": f"demo-{i}", "features": [0.5, float(i)], "label": i}
            for i in range(2)
        ]
        dataset = create_sample_dataset(
            samples, {"features": "tensor"}, {"label": "binary"}
        )
        model = LogisticRegression(dataset, embedding_dim=8)
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        loss = model(**batch)["loss"]
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.fc.weight.grad)
