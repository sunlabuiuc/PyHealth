"""Models give predictions without labels, and the same predictions with them.

Conformal wrappers and any label-free inference call a model with features only.
"""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import EHRMambaCEHR, TorchvisionModel, TransformersModel
from pyhealth.models.fedweight import FedWeight
from tests.core import (
    test_agent,
    test_califorest,
    test_deepr,
    test_ebcl,
    test_ehrmamba_cehr,
    test_fedweight,
    test_gnn,
    test_torchvision_model,
    test_transformers_model,
)


def from_test_case(case_class):
    """Model, dataset and label key as an existing model test builds them."""
    case = case_class("setUp")
    if hasattr(case_class, "setUpClass"):
        case_class.setUpClass()
    case.setUp()
    return case.model, case.dataset


class LabelOptional:
    label = "label"
    trainable = True

    def build(self):
        raise NotImplementedError

    def setUp(self):
        torch.manual_seed(0)
        self.model, dataset = self.build()
        self.batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        self.features = {k: v for k, v in self.batch.items() if k != self.label}

    def call(self, arguments):
        torch.manual_seed(1)
        with torch.no_grad():
            return self.model(**arguments)

    def test_features_only_call_gives_the_same_predictions_without_a_loss(self):
        self.model.eval()
        labelled, unlabelled = self.call(self.batch), self.call(self.features)
        self.assertNotIn("loss", unlabelled)
        self.assertNotIn("y_true", unlabelled)
        torch.testing.assert_close(unlabelled["y_prob"], labelled["y_prob"])
        if "logit" in labelled:
            torch.testing.assert_close(unlabelled["logit"], labelled["logit"])

    def test_labelled_call_still_returns_the_loss(self):
        self.model.eval()
        out = self.call(self.batch)
        self.assertEqual(out["loss"].dim(), 0)
        self.assertEqual(out["y_true"].shape[0], 2)

    def test_training_step_backpropagates(self):
        if not self.trainable:
            self.skipTest("not trained by gradient")
        self.model.train()
        self.model(**self.batch)["loss"].backward()
        self.assertTrue(any(p.grad is not None for p in self.model.parameters()))


class TestTorchvision(LabelOptional, unittest.TestCase):
    def build(self):
        dataset = test_torchvision_model._image_dataset()
        return TorchvisionModel(dataset, "resnet18", {"weights": None}), dataset


class TestTransformers(LabelOptional, unittest.TestCase):
    def build(self):
        dataset = test_transformers_model._make_dataset()
        return TransformersModel(dataset, model_name=test_transformers_model.BERT), dataset


class TestDeepr(LabelOptional, unittest.TestCase):
    def build(self):
        return from_test_case(test_deepr.TestDeepr)


class TestGCN(LabelOptional, unittest.TestCase):
    def build(self):
        return from_test_case(test_gnn.TestGCN)


class TestGAT(LabelOptional, unittest.TestCase):
    def build(self):
        return from_test_case(test_gnn.TestGAT)


class TestAgent(LabelOptional, unittest.TestCase):
    def build(self):
        return from_test_case(test_agent.TestAgent)


class TestCaliForest(LabelOptional, unittest.TestCase):
    trainable = False

    def build(self):
        case = test_califorest.TestCaliForest("setUp")
        case.setUp()
        case.model.fit(case.loader)
        return case.model, case.dataset


class TestEBCL(LabelOptional, unittest.TestCase):
    def build(self):
        return from_test_case(test_ebcl.TestEBCL)


class TestFedWeight(LabelOptional, unittest.TestCase):
    def build(self):
        dataset = test_fedweight._dataset(test_fedweight._samples(4))
        return FedWeight(dataset, hidden_dims=(8,)), dataset


class TestEHRMambaCEHR(LabelOptional, unittest.TestCase):
    def build(self):
        samples, task = test_ehrmamba_cehr._tiny_samples()
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=task.input_schema,
            output_schema=task.output_schema,
            dataset_name="cehr_label_optional",
        )
        vocab = dataset.input_processors["concept_ids"].vocab.vocab_size
        return EHRMambaCEHR(dataset=dataset, vocab_size=vocab, embedding_dim=16, num_layers=1), dataset


if __name__ == "__main__":
    unittest.main()
