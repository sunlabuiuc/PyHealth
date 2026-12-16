"""Small checks for the paired CaMCheX evaluation helpers."""

import unittest

import numpy as np
import torch

from examples.mimic4_cxr_study_classification_camchex import (
    evaluate_paired,
    frontal_only_batch,
    paired_metrics,
    parse_args,
    select_splits,
)


def sample(study, patient, split, views):
    return {
        "study_id": study,
        "patient_id": patient,
        "split": split,
        "views": torch.tensor(views),
    }


class TestCaMCheXExample(unittest.TestCase):
    def test_requires_both_views_after_cap(self):
        samples = [
            sample("s1", "p1", "train", [1, 2]),
            sample("s2", "p1", "train", [1]),
            sample("s3", "p2", "validate", [1]),
            sample("s4", "p3", "test", [1, 2]),
            sample("s5", "p3", "test", [1, 1, 1, 1]),
            sample("s6", "p4", "test", [2]),
        ]
        indices, studies, counts = select_splits(samples, max_train=1)
        self.assertEqual(indices, {"train": [0], "validate": [2], "test": [3]})
        self.assertEqual(studies, {"s4": "p3"})
        self.assertEqual(counts["train"], {"studies": 2, "patients": 1})
        self.assertEqual(counts["train_used"], {"studies": 1, "patients": 1})
        self.assertEqual(counts["test"], {"studies": 3, "patients": 2})
        self.assertEqual(counts["test_paired"], {"studies": 1, "patients": 1})

    def test_detects_leakage_even_beyond_training_limit(self):
        samples = [
            sample("s1", "p1", "train", [1]),
            sample("s2", "p2", "train", [1]),
            sample("s3", "p2", "test", [1, 2]),
        ]
        with self.assertRaisesRegex(ValueError, "more than one official split"):
            select_splits(samples, max_train=1)
        samples[-1] = sample("s1", "p3", "test", [1, 2])
        with self.assertRaisesRegex(ValueError, "study ID appears more than once"):
            select_splits(samples, max_train=1)

    def test_removes_only_lateral_images(self):
        images = torch.arange(3).reshape(3, 1, 1, 1)
        batch = {
            "study_id": ["s1", "s2"],
            "patient_id": ["p1", "p2"],
            "labels": torch.tensor([[0.0], [1.0]]),
            "images": [
                (images, torch.arange(3), "image"),
                (images[:2], torch.arange(2), "image"),
            ],
            "views": torch.tensor([[1, 2, 1], [1, 2, 0]]),
        }
        frontal = frontal_only_batch(batch)
        self.assertIs(frontal["study_id"], batch["study_id"])
        self.assertIs(frontal["labels"], batch["labels"])
        self.assertTrue(torch.equal(frontal["views"], torch.tensor([[1, 1], [1, 0]])))
        self.assertTrue(torch.equal(frontal["images"][0][0], images[[0, 2]]))
        self.assertTrue(torch.equal(frontal["images"][0][1], torch.tensor([0, 2])))
        self.assertTrue(
            torch.equal(batch["views"], torch.tensor([[1, 2, 1], [1, 2, 0]]))
        )

        class Model(torch.nn.Module):
            def forward(self, labels, **batch):
                return {"y_true": labels, "y_prob": labels}

        with self.assertRaisesRegex(ValueError, "study and patient IDs"):
            evaluate_paired(Model(), [batch], {"s1": "p1", "s2": "wrong"})
        with self.assertRaisesRegex(ValueError, "full paired study set"):
            evaluate_paired(Model(), [batch], {"s1": "p1", "s2": "p2", "s3": "p3"})
        results = evaluate_paired(Model(), [batch], {"s1": "p1", "s2": "p2"})
        self.assertEqual(results["frontal_minus_all"], {"map": 0.0, "auroc": 0.0})

    def test_same_eligible_labels_and_degenerate_result(self):
        true = np.array([[0, 0, 1], [1, 0, 1]])
        all_probs = np.array([[0.1, 0.9, 0.8], [0.9, 0.1, 0.2]])
        frontal_probs = np.array([[0.9, 0.1, 0.2], [0.1, 0.9, 0.8]])
        results = paired_metrics(true, all_probs, frontal_probs)
        self.assertEqual(results["eligible_labels"], 1)
        self.assertEqual(results["all"], {"map": 1.0, "auroc": 1.0})
        self.assertEqual(results["frontal"], {"map": 0.5, "auroc": 0.0})
        results = paired_metrics(true[0:1], all_probs[0:1], frontal_probs[0:1])
        self.assertEqual(results["eligible_labels"], 0)
        self.assertEqual(results["all"], {"map": None, "auroc": None})
        self.assertEqual(results["frontal_minus_all"], {"map": None, "auroc": None})

    def test_synthetic_model_selection(self):
        args = parse_args(["--synthetic"])
        self.assertEqual(
            args.models, ("single_view", "multi_view", "multi_view_dropout")
        )
        self.assertEqual(
            (args.device, args.backbone, args.epochs), ("cpu", "tiny_cnn", 1)
        )
        pair = parse_args(["--synthetic", "--models", "multi_view,multi_view_dropout"])
        self.assertEqual(pair.models, ("multi_view", "multi_view_dropout"))
