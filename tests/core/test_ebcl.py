"""Unit tests for EBCL pretraining and supervised fine-tuning.

Contributors:
    Benjamin Bachrach (bbachrach3@gatech.edu)
    Kanzah Jamil (kjamil3@gatech.edu)

Paper:
    Event-Based Contrastive Learning for Medical Time Series.
    https://arxiv.org/abs/2312.10308

Tests cover model configurations, embedding and padding,
supervised and contrastive forward passes, contrastive loss,
normalization, same-patient masking, gradient computation,
weight transfer, model serialization, and input validation.

All tests use minimal synthetic clinical observations.
"""


import io
import unittest

import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import EBCL, BaseModel


class TestEBCL(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(42)

        self.pre = [
            {
                "cont": {
                    "date": [-3.0, -1.0],
                    "variable": [0, 1],
                    "value": [80.0, 37.2],
                },
                "cat": {
                    "date": [-2.0],
                    "variable": [2],
                    "value": [0],
                },
            },
            {
                "cont": {
                    "date": [-4.0, -1.0],
                    "variable": [0, 1],
                    "value": [110.0, 38.5],
                },
                "cat": {
                    "date": [],
                    "variable": [],
                    "value": [],
                },
            },
        ]

        self.post = [
            {
                "cont": {
                    "date": [1.0, 3.0],
                    "variable": [0, 1],
                    "value": [85.0, 37.0],
                },
                "cat": {
                    "date": [2.0],
                    "variable": [2],
                    "value": [0],
                },
            },
            {
                "cont": {
                    "date": [1.0, 4.0],
                    "variable": [0, 1],
                    "value": [105.0, 38.0],
                },
                "cat": {
                    "date": [],
                    "variable": [],
                    "value": [],
                },
            },
        ]

        self.labels = [0, 1]
        self.patient_ids = ["patient_1", "patient_2"]

        samples = [
            {
                "patient_id": self.patient_ids[i],
                "record_id": str(i),
                "pre": observations,
                "label": self.labels[i],
            }
            for i, observations in enumerate(self.pre)
        ]

        self.dataset = create_sample_dataset(
            samples=samples,
            input_schema={"pre": "raw"},
            output_schema={"label": "binary"},
        )

        self.model = EBCL(
            dataset=self.dataset,
            n_variable=3,
            n_cat_value=1,
            embed_size=8,
            projection_dim=8,
            dim_feedforward=16,
            nhead=2,
            num_layers=1,
            dropout=0.0,
        )

    def test_model_instantiation(self):
        self.assertIsInstance(self.model, EBCL)
        self.assertIsInstance(self.model, BaseModel)

        self.assertEqual(self.model.seq_len, 512)
        self.assertEqual(self.model.variable_embedder.num_embeddings, 3)
        self.assertEqual(self.model.pre_projection.out_features, 8)
        self.assertEqual(self.model.post_projection.out_features, 8)

    def test_multiple_configurations(self):
        configurations = [
            (8, 4, 2, 1, 4),
            (16, 8, 4, 2, 8),
        ]

        for embed_size, projection_dim, nhead, num_layers, seq_len in configurations:
            with self.subTest(
                embed_size=embed_size,
                projection_dim=projection_dim,
                nhead=nhead,
                num_layers=num_layers,
                seq_len=seq_len,
            ):
                model = EBCL(
                    dataset=self.dataset,
                    n_variable=3,
                    n_cat_value=1,
                    embed_size=embed_size,
                    projection_dim=projection_dim,
                    dim_feedforward=32,
                    nhead=nhead,
                    num_layers=num_layers,
                    seq_len=seq_len,
                    dropout=0.0,
                )

                model.eval()

                with torch.no_grad():
                    supervised = model(
                        pre=self.pre,
                        label=self.labels,
                    )

                    contrastive = model.pretrain_forward(
                        pre=self.pre,
                        post=self.post,
                    )

                self.assertEqual(supervised["logit"].shape, (2, 1))
                self.assertEqual(
                    contrastive["pre_normalized"].shape,
                    (2, projection_dim),
                )
                self.assertTrue(torch.isfinite(supervised["loss"]).item())
                self.assertTrue(torch.isfinite(contrastive["loss"]).item())

    def test_save_and_load(self):
        self.model.eval()

        with torch.no_grad():
            original = self.model(
                pre=self.pre,
                label=self.labels,
            )

        # Save model state to an in-memory checkpoint
        checkpoint = io.BytesIO()
        torch.save(self.model.state_dict(), checkpoint)
        checkpoint.seek(0)

        # Initialize a fresh model with the same configuration
        restored_model = EBCL(
            dataset=self.dataset,
            n_variable=3,
            n_cat_value=1,
            embed_size=8,
            projection_dim=8,
            dim_feedforward=16,
            nhead=2,
            num_layers=1,
            dropout=0.0,
        )

        # Restore the saved model state
        restored_model.load_state_dict(torch.load(checkpoint, weights_only=True))
        restored_model.eval()

        with torch.no_grad():
            restored = restored_model(
                pre=self.pre,
                label=self.labels,
            )

        # Verify predictions are preserved after restoration
        for key in ["loss", "y_prob", "y_true", "logit"]:
            torch.testing.assert_close(
                original[key],
                restored[key],
            )

    def test_supervised_forward(self):
        self.model.eval()

        with torch.no_grad():
            output = self.model(
                pre=self.pre,
                label=self.labels,
            )

        # Verify required output keys
        for key in ["loss", "y_prob", "y_true", "logit"]:
            self.assertIn(key, output)

        # Verify output dimensions
        self.assertEqual(output["y_prob"].shape, (2, 1))
        self.assertEqual(output["y_true"].shape, (2, 1))
        self.assertEqual(output["logit"].shape, (2, 1))
        self.assertEqual(output["loss"].ndim, 0)

        # Verify numerical stability
        self.assertTrue(torch.isfinite(output["loss"]).item())
        self.assertTrue(torch.isfinite(output["logit"]).all().item())

        # Verify valid probabilities
        self.assertTrue((output["y_prob"] >= 0).all().item())
        self.assertTrue((output["y_prob"] <= 1).all().item())

    def test_embedding_and_padding(self):

        src, padding_mask = self.model.embed(self.pre)

        self.assertEqual(src.shape, (2, 3, 8))
        self.assertEqual(padding_mask.shape, (2, 3))
        self.assertEqual(padding_mask.dtype, torch.bool)

        expected_mask = torch.tensor(
            [
                [False, False, False],
                [False, False, True],
            ]
        )

        self.assertTrue(torch.equal(padding_mask, expected_mask))

        self.assertTrue(torch.isfinite(src).all().item())

        # Verify padded embeddings are zero
        self.assertTrue((src[1, 2] == 0).all().item())

    def test_contrastive_forward(self):
        self.model.eval()

        with torch.no_grad():
            output = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
            )

        # Verify required output keys
        for key in [
            "loss",
            "pre_normalized",
            "post_normalized",
            "logits",
            "similarity",
        ]:
            self.assertIn(key, output)

        # Verify output dimensions
        self.assertEqual(output["pre_normalized"].shape, (2, 8))
        self.assertEqual(output["post_normalized"].shape, (2, 8))
        self.assertEqual(output["similarity"].shape, (2, 2))
        self.assertEqual(output["logits"].shape, (2, 2))
        self.assertEqual(output["loss"].ndim, 0)

        # Verify numerical stability
        for value in output.values():
            self.assertTrue(torch.isfinite(value).all().item())

        self.assertGreaterEqual(output["loss"].item(), 0.0)

    def test_normalization_and_similarity(self):
        self.model.eval()

        with torch.no_grad():
            output = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
            )

        pre = output["pre_normalized"]
        post = output["post_normalized"]
        similarity = output["similarity"]

        # Verify unit L2 norms
        torch.testing.assert_close(
            pre.norm(p=2, dim=1),
            torch.ones(2),
        )

        torch.testing.assert_close(
            post.norm(p=2, dim=1),
            torch.ones(2),
        )

        # Verify cosine similarity range
        self.assertTrue((similarity >= -1.000001).all().item())
        self.assertTrue((similarity <= 1.000001).all().item())

        # Independently calculate pairwise cosine similarity
        expected_similarity = torch.nn.functional.cosine_similarity(
            post.unsqueeze(1),
            pre.unsqueeze(0),
            dim=-1,
        )

        torch.testing.assert_close(
            similarity,
            expected_similarity,
        )

    def test_contrastive_loss(self):
        self.model.eval()

        with torch.no_grad():
            output = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
            )

        similarity = output["similarity"]
        logits = output["logits"]

        # Verify learnable logit scaling
        expected_logits = similarity * torch.exp(self.model.t.weight)

        torch.testing.assert_close(logits, expected_logits)

        # Calculate loss independently in both directions
        loss_post = -torch.diagonal(torch.log_softmax(logits, dim=1)).mean()

        loss_pre = -torch.diagonal(torch.log_softmax(logits, dim=0)).mean()

        expected_loss = (loss_post + loss_pre) / 2

        torch.testing.assert_close(output["loss"], expected_loss)

    def test_same_patient_masking(self):
        self.model.eval()

        with torch.no_grad():
            unmasked = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
            )

            distinct = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
                patient_id=self.patient_ids,
            )

            masked = self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
                patient_id=["patient_1", "patient_1"],
            )

        # Distinct patients should not change logits or loss
        torch.testing.assert_close(unmasked["logits"], distinct["logits"])

        torch.testing.assert_close(unmasked["loss"], distinct["loss"])

        # Same-patient negatives should be masked
        self.assertTrue(torch.isneginf(masked["logits"][0, 1]).item())

        self.assertTrue(torch.isneginf(masked["logits"][1, 0]).item())

        # Positive pairs should remain unchanged
        torch.testing.assert_close(
            masked["logits"].diagonal(),
            unmasked["logits"].diagonal(),
        )

        # Raw similarity should remain unchanged
        torch.testing.assert_close(masked["similarity"], unmasked["similarity"])

        # No remaining negative pairs means zero loss
        self.assertAlmostEqual(masked["loss"].item(), 0.0, places=6)

    def test_gradient_propagation(self):
        self.model.train()
        self.model.zero_grad()

        output = self.model.pretrain_forward(
            pre=self.pre,
            post=self.post,
        )

        output["loss"].backward()

        parameters = {
            "transformer": self.model.encoder.layers[0].self_attn.in_proj_weight,
            "pre_projection": self.model.pre_projection.weight,
            "post_projection": self.model.post_projection.weight,
            "temperature": self.model.t.weight,
        }

        for name, parameter in parameters.items():
            with self.subTest(parameter=name):
                # Verify gradient exists
                self.assertIsNotNone(parameter.grad)

                # Verify gradient is finite
                self.assertTrue(torch.isfinite(parameter.grad).all().item())

                # Verify gradient is nonzero
                self.assertGreater(parameter.grad.norm().item(), 0.0)

    def test_invalid_inputs(self):

        # Empty observation batch
        with self.assertRaises(ValueError):
            self.model.embed([])

        # Empty pretraining batches
        with self.assertRaises(ValueError):
            self.model.pretrain_forward(
                pre=[],
                post=[],
            )

        # Mismatched pre and post batch sizes
        with self.assertRaises(ValueError):
            self.model.pretrain_forward(
                pre=self.pre,
                post=self.post[:1],
            )

        # Incorrect number of patient IDs
        with self.assertRaises(ValueError):
            self.model.pretrain_forward(
                pre=self.pre,
                post=self.post,
                patient_id=["patient_1"],
            )

        # Empty observation sequence
        empty_sequence = {
            "cont": {
                "date": [],
                "variable": [],
                "value": [],
            },
            "cat": {
                "date": [],
                "variable": [],
                "value": [],
            },
        }

        with self.assertRaises(ValueError):
            self.model.embed([empty_sequence])

        # Sequence exceeds maximum allowed length
        self.model.seq_len = 2

        with self.assertRaises(ValueError):
            self.model.embed(self.pre)

    def test_pretraining_to_finetuning(self):
        self.model.train()

        optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        # Save original projection weights
        original_weights = self.model.pre_projection.weight.detach().clone()

        # Perform one contrastive training step
        optimizer.zero_grad()

        output = self.model.pretrain_forward(
            pre=self.pre,
            post=self.post,
        )

        output["loss"].backward()
        optimizer.step()

        # Verify pretraining updated projection weights
        self.assertFalse(
            torch.equal(
                original_weights,
                self.model.pre_projection.weight,
            )
        )

        # Initialize a fresh model for fine-tuning
        finetune_model = EBCL(
            dataset=self.dataset,
            n_variable=3,
            n_cat_value=1,
            embed_size=8,
            projection_dim=8,
            dim_feedforward=16,
            nhead=2,
            num_layers=1,
            dropout=0.0,
        )

        #    Transfer pretrained weights
        finetune_model.load_state_dict(self.model.state_dict())

        torch.testing.assert_close(
            finetune_model.pre_projection.weight,
            self.model.pre_projection.weight,
        )

        # Perform supervised forward and backward passes
        finetune_model.train()
        finetune_model.zero_grad()

        output = finetune_model(
            pre=self.pre,
            label=self.labels,
        )

        self.assertTrue(torch.isfinite(output["loss"]).item())

        output["loss"].backward()

        # Verify supervised gradient propagation
        parameters = [
            finetune_model.pre_projection.weight,
            finetune_model.classifier.weight,
            finetune_model.encoder.layers[0].self_attn.in_proj_weight,
        ]

        for parameter in parameters:
            self.assertIsNotNone(parameter.grad)

            self.assertTrue(torch.isfinite(parameter.grad).all().item())

            self.assertGreater(parameter.grad.norm().item(), 0.0)

if __name__ == "__main__":
    unittest.main()
