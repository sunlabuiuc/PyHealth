"""Fast, deterministic tests for Temporal-SCL on synthetic trajectories.

Contributors: Cindy Du Xiao (cxiao71) and Haifeng Yang (hyang752).
Paper: https://proceedings.mlr.press/v225/noroozizadeh23a.html
"""

import unittest
from io import BytesIO

import numpy as np
import torch

from examples.synthetic_risk_progression_temporalscl import (
    synthetic_trajectories,
    trajectory_split,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    TemporalSCL,
    nearest_neighbor_groups,
    nearest_neighbor_pairs,
    supervised_contrastive_loss,
)


def _samples() -> list[dict]:
    """Return four tiny variable-length binary trajectories."""

    return [
        {
            "patient_id": "p0",
            "trajectory": [[1.0, 0.0], [0.8, 0.2], [0.6, 0.4]],
            "times": [0.0, 1.0, 2.0],
            "length": 3.0,
            "label": 0,
        },
        {
            "patient_id": "p1",
            "trajectory": [[0.9, 0.1], [0.7, 0.3]],
            "times": [0.0, 2.0],
            "length": 2.0,
            "label": 0,
        },
        {
            "patient_id": "p2",
            "trajectory": [[-1.0, 0.0], [-0.8, -0.2], [-0.6, -0.4]],
            "times": [0.0, 1.5, 3.0],
            "length": 3.0,
            "label": 1,
        },
        {
            "patient_id": "p3",
            "trajectory": [[-0.9, -0.1], [-0.7, -0.3]],
            "times": [0.0, 1.0],
            "length": 2.0,
            "label": 1,
        },
    ]


class TestTemporalSCLUtilities(unittest.TestCase):
    """Test pairing and contrastive objectives independently."""

    def test_nearest_neighbor_pairs_obey_constraints(self):
        features = torch.tensor([[0.0], [0.1], [4.0], [4.1], [0.2], [4.2]])
        labels = torch.tensor([0, 0, 0, 0, 1, 1])
        pairs = nearest_neighbor_pairs(
            features,
            labels,
            generator=torch.Generator().manual_seed(7),
        )

        self.assertEqual(pairs.shape, (3, 2))
        self.assertEqual(torch.unique(pairs).numel(), 6)
        self.assertTrue(torch.equal(labels[pairs[:, 0]], labels[pairs[:, 1]]))
        self.assertEqual(
            {frozenset(pair.tolist()) for pair in pairs},
            {frozenset((0, 1)), frozenset((2, 3)), frozenset((4, 5))},
        )

    def test_paired_contrastive_loss_rewards_aligned_pairs(self):
        embeddings = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]])
        aligned = supervised_contrastive_loss(
            embeddings,
            pair_indices=torch.tensor([[0, 1], [2, 3]]),
        )
        crossed = supervised_contrastive_loss(
            embeddings,
            pair_indices=torch.tensor([[0, 2], [1, 3]]),
        )
        self.assertLess(aligned.item(), crossed.item())
        self.assertTrue(torch.isfinite(aligned).item())

    def test_cpu_generator_pairs_features_on_an_accelerator(self):
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            self.skipTest("No CUDA or MPS device available.")
        features = torch.tensor([[0.0], [0.1], [4.0], [4.1]])
        labels = torch.tensor([0, 0, 1, 1])
        expected = nearest_neighbor_pairs(
            features, labels, generator=torch.Generator().manual_seed(3)
        )
        pairs = nearest_neighbor_pairs(
            features.to(device),
            labels.to(device),
            generator=torch.Generator().manual_seed(3),
        )
        self.assertTrue(torch.equal(pairs.cpu(), expected))
        groups = nearest_neighbor_groups(features.to(device), labels.to(device))
        self.assertTrue(
            torch.equal(groups.cpu(), nearest_neighbor_groups(features, labels))
        )

    def test_nearest_neighbor_groups_follow_dataset_wide_order(self):
        features = torch.tensor([[0.0], [4.0], [0.1], [4.3], [0.25], [9.0]])
        labels = torch.tensor([0, 1, 0, 1, 0, 2])
        groups = nearest_neighbor_groups(features, labels)

        # Point 4 is visited after 0 and 2 are grouped, so it reuses 2, its
        # nearest same-label point. Point 5 has no same-label partner.
        self.assertEqual(groups.tolist(), [[0, 2], [1, 3], [4, 2]])
        self.assertTrue(torch.equal(labels[groups[:, 0]], labels[groups[:, 1]]))
        self.assertNotIn(5, groups.flatten().tolist())

    def test_nearest_neighbor_groups_do_not_depend_on_chunk_size(self):
        generator = torch.Generator().manual_seed(1)
        features = torch.randn(23, 3, generator=generator)
        labels = torch.randint(0, 3, (23,), generator=generator)
        expected = nearest_neighbor_groups(features, labels)
        for chunk_size in (1, 4, 23, 100):
            with self.subTest(chunk_size=chunk_size):
                torch.testing.assert_close(
                    nearest_neighbor_groups(features, labels, chunk_size=chunk_size),
                    expected,
                )
        with self.assertRaisesRegex(ValueError, "chunk_size must be positive"):
            nearest_neighbor_groups(features, labels, chunk_size=0)

    def test_nearest_neighbor_groups_require_a_repeated_label(self):
        with self.assertRaisesRegex(ValueError, "occur twice"):
            nearest_neighbor_groups(torch.eye(3), torch.tensor([0, 1, 2]))

    def test_simple_scl_requires_a_positive(self):
        with self.assertRaisesRegex(ValueError, "occur twice"):
            supervised_contrastive_loss(
                torch.eye(3),
                labels=torch.tensor([0, 1, 2]),
            )


class TestTemporalSCLSyntheticExample(unittest.TestCase):
    """Check the promised data design and patient-level split."""

    def test_generator_has_four_patterns_and_ten_states(self):
        features, outcomes, states = synthetic_trajectories(3, 0.05, 5)
        self.assertEqual(features.shape, (20, 3, 2))
        self.assertEqual(set(outcomes.tolist()), {0, 1})
        self.assertEqual(set(states.reshape(-1).tolist()), set(range(10)))
        torch.testing.assert_close(
            torch.from_numpy(np.linalg.norm(features, axis=-1)),
            torch.ones(20, 3),
            atol=1e-6,
            rtol=1e-6,
        )

    def test_split_is_disjoint_complete_and_sixty_twenty_twenty(self):
        train, validation, test = trajectory_split(4, 20)
        self.assertEqual((len(train), len(validation), len(test)), (48, 16, 16))
        self.assertEqual(
            len(set(train) | set(validation) | set(test)),
            80,
        )
        self.assertFalse(set(train) & set(validation))
        self.assertFalse(set(train) & set(test))
        self.assertFalse(set(validation) & set(test))


class TestTemporalSCLModel(unittest.TestCase):
    """Test PyHealth integration, model outputs, and gradients."""

    def setUp(self):
        torch.manual_seed(11)
        self.dataset = create_sample_dataset(
            samples=_samples(),
            input_schema={
                "trajectory": "tensor",
                "times": "tensor",
                "length": "tensor",
            },
            output_schema={"label": "binary"},
            dataset_name="temporalscl_test",
        )
        self.addCleanup(self.dataset.close)
        self.model = TemporalSCL(
            dataset=self.dataset,
            feature_key="trajectory",
            time_key="times",
            length_key="length",
            hidden_dims=(8,),
            embedding_dim=3,
            temporal_hidden_dim=5,
        )
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=4)))

    def test_standard_forward_shapes_and_gradients(self):
        output = self.model(**self.batch)

        self.assertEqual(output["logit"].shape, (4, 1))
        self.assertEqual(output["y_prob"].shape, (4, 1))
        self.assertEqual(output["y_true"].shape, (4, 1))
        self.assertEqual(output["embedding"].shape, (4, 3))
        self.assertEqual(output["loss"].ndim, 0)
        self.assertTrue(torch.isfinite(output["loss"]).item())
        output["loss"].backward()
        self.assertIsNotNone(self.model.encoder[0].weight.grad)
        self.assertIsNotNone(self.model.predictor[0].weight.grad)

    def test_encoder_outputs_unit_norm_embeddings(self):
        embeddings = self.model.encode(self.batch["trajectory"])
        norms = embeddings.norm(p=2, dim=-1)
        torch.testing.assert_close(norms, torch.ones_like(norms))

    def test_pretrain_forward_returns_pairs_and_gradients(self):
        features = self.batch["trajectory"][:, -1]
        output = self.model.pretrain_forward(
            features,
            self.batch["label"],
            generator=torch.Generator().manual_seed(2),
        )

        self.assertEqual(output["pair_indices"].shape, (2, 2))
        self.assertEqual(output["embedding"].shape, (4, 3))
        output["loss"].backward()
        self.assertIsNotNone(self.model.encoder[0].weight.grad)

    def test_temporal_loss_ignores_padding(self):
        features = self.batch["trajectory"].clone()
        times = self.batch["times"].clone()
        lengths = self.batch["length"]
        embeddings = self.model.encode(features)
        original, _ = self.model.temporal_loss(embeddings, times, lengths)

        padded = torch.arange(features.shape[1])[None, :] >= lengths.long()[:, None]
        features[padded] = 99.0
        times[padded] = 99.0
        changed_embeddings = self.model.encode(features)
        changed, _ = self.model.temporal_loss(
            changed_embeddings,
            times,
            lengths,
        )
        torch.testing.assert_close(original, changed)

    def test_joint_forward_has_finite_components_and_gradients(self):
        output = self.model.joint_forward(
            features=self.batch["trajectory"],
            times=self.batch["times"],
            lengths=self.batch["length"],
            labels=self.batch["label"],
            generator=torch.Generator().manual_seed(3),
        )

        for key in ["loss", "contrastive_loss", "temporal_loss"]:
            self.assertEqual(output[key].ndim, 0)
            self.assertTrue(torch.isfinite(output[key]).item())
        self.assertEqual(output["embedding"].shape, (4, 3, 3))
        self.assertEqual(output["temporal_prediction"].shape, (4, 2, 3))
        output["loss"].backward()
        self.assertIsNotNone(self.model.encoder[0].weight.grad)
        self.assertIsNotNone(self.model.temporal_network.weight_ih_l0.grad)

    def test_invalid_observation_times_raise(self):
        embeddings = self.model.encode(self.batch["trajectory"])
        bad_times = self.batch["times"].clone()
        bad_times[0, 1] = bad_times[0, 0]
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            self.model.temporal_loss(
                embeddings,
                bad_times,
                self.batch["length"],
            )

    def test_state_dict_round_trip_restores_predictor_and_temporal_module(self):
        restored = TemporalSCL(
            dataset=self.dataset,
            feature_key="trajectory",
            time_key="times",
            length_key="length",
            hidden_dims=(8,),
            embedding_dim=3,
            temporal_hidden_dim=5,
        ).eval()
        self.model.eval()
        with BytesIO() as checkpoint:
            torch.save(self.model.state_dict(), checkpoint)
            checkpoint.seek(0)
            restored.load_state_dict(torch.load(checkpoint, weights_only=True))

        with torch.no_grad():
            expected = self.model(**self.batch)
            actual = restored(**self.batch)
            torch.testing.assert_close(actual["y_prob"], expected["y_prob"])
            temporal_args = (self.batch["times"], self.batch["length"])
            expected_embeddings = self.model.encode(self.batch["trajectory"])
            actual_embeddings = restored.encode(self.batch["trajectory"])
            torch.testing.assert_close(
                restored.temporal_loss(actual_embeddings, *temporal_args),
                self.model.temporal_loss(expected_embeddings, *temporal_args),
            )

    def test_zero_temporal_weight_removes_the_temporal_gradient(self):
        model = TemporalSCL(self.dataset, "trajectory", temporal_weight=0.0)
        output = model.joint_forward(
            features=self.batch["trajectory"],
            labels=self.batch["label"],
            lengths=self.batch["length"],
            generator=torch.Generator().manual_seed(3),
        )
        torch.testing.assert_close(output["loss"], output["contrastive_loss"])
        self.assertGreater(output["temporal_loss"].item(), 0.0)
        output["loss"].backward()
        gradient = model.temporal_network.weight_ih_l0.grad
        torch.testing.assert_close(gradient, torch.zeros_like(gradient))

    def test_temporal_loss_preserves_shape_for_padded_singletons(self):
        embeddings = self.model.encode(self.batch["trajectory"])
        lengths = torch.ones(embeddings.shape[0], dtype=torch.long)
        loss, predictions = self.model.temporal_loss(embeddings, lengths=lengths)
        self.assertEqual(predictions.shape, (4, 2, 3))
        self.assertEqual(loss.item(), 0.0)

    def test_explicit_zero_temporal_hidden_dimension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "temporal_hidden_dim must be positive"):
            TemporalSCL(self.dataset, "trajectory", temporal_hidden_dim=0)

    def test_elapsed_time_changes_only_later_temporal_predictions(self):
        embeddings = self.model.encode(self.batch["trajectory"]).detach()
        times = self.batch["times"].clone()
        lengths = self.batch["length"]
        with torch.no_grad():
            original_loss, original = self.model.temporal_loss(
                embeddings, times, lengths
            )
            # Trajectory p0 has times [0, 1, 2]. Stretch only its second
            # interval: the first prediction sees delta 1 either way, while the
            # second prediction now sees delta 4 instead of 1.
            times[0, 2] = 5.0
            changed_loss, changed = self.model.temporal_loss(embeddings, times, lengths)

        torch.testing.assert_close(changed[0, 0], original[0, 0])
        self.assertFalse(torch.allclose(changed[0, 1], original[0, 1]))
        torch.testing.assert_close(changed[1:], original[1:])
        self.assertNotEqual(changed_loss.item(), original_loss.item())

    def test_temporal_loss_averages_squared_error_over_embedding_dims(self):
        # The authors' code uses torch.nn.MSELoss, a mean over every element.
        # Summing over embedding dimensions would silently scale
        # temporal_weight by embedding_dim.
        embeddings = self.model.encode(self.batch["trajectory"]).detach()
        times = torch.arange(3, dtype=torch.float32).expand(4, -1)
        lengths = torch.full((4,), 3)
        with torch.no_grad():
            loss, predictions = self.model.temporal_loss(embeddings, times, lengths)

        expected = torch.nn.functional.mse_loss(predictions, embeddings[:, 1:])
        torch.testing.assert_close(loss, expected)

    def test_simple_scl_paths_use_labels_without_pairs(self):
        snapshots = self.batch["trajectory"][:, 0]
        pretrain = self.model.pretrain_forward(
            snapshots, self.batch["label"], use_nn_pairing=False
        )
        joint = self.model.joint_forward(
            features=self.batch["trajectory"],
            labels=self.batch["label"],
            times=self.batch["times"],
            lengths=self.batch["length"],
            use_nn_pairing=False,
        )

        for output in (pretrain, joint):
            self.assertNotIn("pair_indices", output)
            self.assertTrue(torch.isfinite(output["loss"]).item())
        expected = supervised_contrastive_loss(
            self.model.encode(snapshots),
            temperature=self.model.temperature,
            labels=self.batch["label"],
        )
        torch.testing.assert_close(pretrain["loss"], expected)
        joint["loss"].backward()
        self.assertIsNotNone(self.model.encoder[0].weight.grad)

    def test_joint_forward_accepts_per_step_labels(self):
        per_step = self.batch["label"].long().reshape(-1, 1).expand(-1, 3)
        output = self.model.joint_forward(
            features=self.batch["trajectory"],
            labels=per_step,
            times=self.batch["times"],
            lengths=self.batch["length"],
            static_outcome=False,
            generator=torch.Generator().manual_seed(0),
        )
        self.assertTrue(torch.isfinite(output["loss"]).item())
        pair_labels = per_step[
            torch.arange(3)[None, :] < self.batch["length"].long()[:, None]
        ]
        pairs = output["pair_indices"]
        self.assertTrue(torch.equal(pair_labels[pairs[:, 0]], pair_labels[pairs[:, 1]]))

        with self.assertRaisesRegex(ValueError, "Dynamic labels"):
            self.model.joint_forward(
                features=self.batch["trajectory"],
                labels=self.batch["label"],
                static_outcome=False,
            )

    def test_invalid_configuration_is_rejected(self):
        cases = [
            ({"feature_key": "missing"}, "Unknown feature_key"),
            ({"time_key": "missing"}, "Unknown time_key"),
            ({"temporal_weight": -1.0}, "temporal_weight must be nonnegative"),
            ({"temperature": 0.0}, "temperature must be positive"),
            ({"input_dim": 5}, "does not match"),
            ({"activation": "gelu"}, "Unsupported activation"),
        ]
        for overrides, message in cases:
            kwargs = {"dataset": self.dataset, "feature_key": "trajectory", **overrides}
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, message):
                    TemporalSCL(**kwargs)

    def test_detached_target_blocks_gradient_only_through_targets(self):
        # The last step of a full-length trajectory is only ever a target, so
        # its embedding gets temporal-loss gradient only when not detached.
        times = torch.arange(3, dtype=torch.float32).expand(4, -1)
        lengths = torch.full((4,), 3)
        gradients = {}
        for detach in (False, True):
            model = TemporalSCL(
                self.dataset,
                "trajectory",
                time_key="times",
                length_key="length",
                detach_temporal_target=detach,
            )
            embeddings = model.encode(self.batch["trajectory"]).detach()
            embeddings.requires_grad_(True)
            loss, _ = model.temporal_loss(embeddings, times, lengths)
            loss.backward()
            gradients[detach] = embeddings.grad

        self.assertGreater(gradients[False][:, 2].abs().sum().item(), 0.0)
        torch.testing.assert_close(
            gradients[True][:, 2], torch.zeros_like(gradients[True][:, 2])
        )
        # Inputs to the LSTM still receive gradient when the target is detached.
        self.assertGreater(gradients[True][:, 0].abs().sum().item(), 0.0)


class TestTemporalSCLMulticlass(unittest.TestCase):
    """Test the multiclass output path end to end."""

    def setUp(self):
        torch.manual_seed(5)
        samples = []
        centers = {0: (1.0, 0.0), 1: (-1.0, 0.0), 2: (0.0, 1.0)}
        for label, (x, y) in centers.items():
            for offset in (0.0, 0.1):
                samples.append(
                    {
                        "patient_id": f"p{label}_{offset}",
                        "trajectory": [[0.0, 0.0], [x + offset, y - offset]],
                        "times": [0.0, 1.0],
                        "length": 2.0,
                        "label": label,
                    }
                )
        self.dataset = create_sample_dataset(
            samples=samples,
            input_schema={
                "trajectory": "tensor",
                "times": "tensor",
                "length": "tensor",
            },
            output_schema={"label": "multiclass"},
            dataset_name="temporalscl_multiclass_test",
        )
        self.addCleanup(self.dataset.close)
        self.model = TemporalSCL(
            dataset=self.dataset,
            feature_key="trajectory",
            time_key="times",
            length_key="length",
            hidden_dims=(8,),
        )
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=6)))

    def test_forward_returns_one_probability_per_class(self):
        output = self.model(**self.batch)

        self.assertEqual(self.model.mode, "multiclass")
        self.assertEqual(output["logit"].shape, (6, 3))
        self.assertEqual(output["y_prob"].shape, (6, 3))
        torch.testing.assert_close(output["y_prob"].sum(dim=1), torch.ones(6))
        self.assertEqual(output["y_true"].shape, (6,))
        self.assertTrue(torch.isfinite(output["loss"]).item())
        output["loss"].backward()
        self.assertIsNotNone(self.model.predictor[0].weight.grad)

    def test_joint_forward_pairs_within_each_class(self):
        output = self.model.joint_forward(
            features=self.batch["trajectory"],
            labels=self.batch["label"],
            times=self.batch["times"],
            lengths=self.batch["length"],
            generator=torch.Generator().manual_seed(0),
        )

        # Six initial snapshots share the unknown class; each outcome class
        # contributes one final-snapshot pair.
        self.assertEqual(output["pair_indices"].shape, (6, 2))
        snapshot_labels = torch.full((6, 2), -1, dtype=torch.long)
        snapshot_labels[:, 1] = self.batch["label"].reshape(-1)
        flat_labels = snapshot_labels.reshape(-1)
        pairs = output["pair_indices"]
        self.assertTrue(torch.equal(flat_labels[pairs[:, 0]], flat_labels[pairs[:, 1]]))
        self.assertTrue(torch.isfinite(output["loss"]).item())


if __name__ == "__main__":
    unittest.main()
