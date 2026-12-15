"""Tests for the Brain Network Transformer model, on small synthetic graphs."""

import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import BrainNetworkTransformer
from pyhealth.models.brain_network_transformer import (
    ClusterAssignment,
    InterpretableTransformerEncoderLayer,
    orthogonal_centers,
)
from pyhealth.trainer import Trainer

NODES = 16
CLUSTERS = 4
SMALL = {"layer_sizes": (NODES, CLUSTERS), "hidden_size": 32}


def _dataset(nodes=NODES, mode="binary", n_samples=4, shape=None, extra=None):
    """Build a tiny SampleDataset of random symmetric connectivity matrices.

    Args:
        nodes: Number of nodes.
        mode: Output schema of the label.
        n_samples: Number of samples.
        shape: Shape of the feature, to build an invalid one.
        extra: Optional extra input field name added to every sample.

    Returns:
        The SampleDataset.
    """
    rng = np.random.default_rng(0)
    samples = []
    for i in range(n_samples):
        if shape is None:
            a = rng.uniform(-1, 1, (nodes, nodes))
            matrix = (a + a.T) / 2
            np.fill_diagonal(matrix, 1.0)
        else:
            matrix = rng.uniform(-1, 1, shape)
        sample = {
            "patient_id": f"p{i}",
            "connectivity": matrix.astype(np.float32),
            "label": i % 3 if mode == "multiclass" else i % 2,
        }
        if extra is not None:
            sample[extra] = matrix.astype(np.float32)
        samples.append(sample)
    input_schema = {"connectivity": "tensor"}
    if extra is not None:
        input_schema[extra] = "tensor"
    return create_sample_dataset(
        samples=samples,
        input_schema=input_schema,
        output_schema={"label": mode},
        dataset_name="test_bnt",
    )


def _batch(dataset, batch_size=4):
    return next(iter(get_dataloader(dataset, batch_size=batch_size, shuffle=False)))


class TestBuildingBlocks(unittest.TestCase):
    def test_encoder_layer_matches_torch_layer(self):
        torch.manual_seed(0)
        ours = InterpretableTransformerEncoderLayer(16, 4, 32).eval()
        reference = torch.nn.TransformerEncoderLayer(
            16, 4, 32, dropout=0.1, batch_first=True
        ).eval()
        reference.load_state_dict(ours.state_dict())
        x = torch.randn(3, 7, 16)
        with torch.no_grad():
            torch.testing.assert_close(ours(x), reference(x))
        self.assertEqual(tuple(ours.attention_weights.shape), (3, 7, 7))
        torch.testing.assert_close(ours.attention_weights.sum(dim=-1), torch.ones(3, 7))

    def test_heads_must_divide_feature_size(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            InterpretableTransformerEncoderLayer(10, 4, 32)

    def test_orthogonal_centers(self):
        torch.manual_seed(0)
        initial = torch.randn(5, 12)
        centers = orthogonal_centers(initial)
        gram = centers @ centers.T
        off_diagonal = gram - torch.diag(torch.diagonal(gram))
        self.assertLess(off_diagonal.abs().max().item(), 1e-5)
        # Rows 1 and onward have unit norm; row 0 keeps its norm, as in
        # the official code.
        norms = torch.linalg.vector_norm(centers, dim=1)
        torch.testing.assert_close(norms[1:], torch.ones(4))
        torch.testing.assert_close(centers[0], initial[0])
        # The input is not modified.
        self.assertFalse(torch.equal(initial, centers))

    def test_cluster_assignment(self):
        torch.manual_seed(0)
        assign = ClusterAssignment(CLUSTERS, 8)
        self.assertFalse(assign.cluster_centers.requires_grad)
        probs = assign(torch.randn(6, 8))
        self.assertEqual(tuple(probs.shape), (6, CLUSTERS))
        torch.testing.assert_close(probs.sum(dim=-1), torch.ones(6))
        trainable = ClusterAssignment(CLUSTERS, 8, freeze_center=False)
        self.assertTrue(trainable.cluster_centers.requires_grad)
        student = ClusterAssignment(CLUSTERS, 8, project_assignment=False)
        torch.testing.assert_close(
            student(torch.randn(6, 8)).sum(dim=-1), torch.ones(6)
        )

    def test_too_many_orthogonal_clusters_raise(self):
        with self.assertRaisesRegex(ValueError, "orthogonal centres"):
            ClusterAssignment(9, 8)
        # Without orthogonalization any number of clusters is allowed.
        ClusterAssignment(9, 8, orthogonal=False)


class TestBrainNetworkTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset()
        self.model = BrainNetworkTransformer(self.dataset, **SMALL)

    def test_structure_follows_the_official_configuration(self):
        self.assertEqual(self.model.node_num, NODES)
        self.assertEqual(self.model.layer_sizes, [NODES, CLUSTERS])
        self.assertEqual(self.model.pooling, [False, True])
        first, second = self.model.attention_list
        self.assertFalse(first.pooling)
        self.assertTrue(second.pooling)
        self.assertEqual(second.transformer.self_attn.num_heads, 4)
        self.assertEqual(second.transformer.linear1.out_features, 32)
        self.assertEqual(self.model.embedding_dim, 8 * CLUSTERS)

    def test_default_sizes_on_a_cc200_graph(self):
        dataset = _dataset(nodes=200, n_samples=2)
        model = BrainNetworkTransformer(dataset).eval()
        self.assertEqual(model.layer_sizes, [200, 100])
        self.assertEqual(model.attention_list[0].transformer.linear1.out_features, 1024)
        with torch.no_grad():
            out = model(**_batch(dataset, batch_size=2), return_assignments=True)
        self.assertEqual(tuple(out["logit"].shape), (2, 1))
        self.assertEqual(tuple(out["assignments"][0].shape), (2, 200, 100))

    def test_forward_binary_outputs(self):
        out = self.model(**_batch(self.dataset))
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(out["loss"].dim(), 0)
        self.assertEqual(tuple(out["y_prob"].shape), (4, 1))
        self.assertTrue(bool(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all()))

    def test_forward_multiclass_outputs(self):
        dataset = _dataset(mode="multiclass", n_samples=6)
        out = BrainNetworkTransformer(dataset, **SMALL)(**_batch(dataset, 6))
        self.assertEqual(tuple(out["logit"].shape), (6, 3))
        torch.testing.assert_close(out["y_prob"].sum(dim=1), torch.ones(6))

    def test_forward_without_label_skips_loss(self):
        batch = _batch(self.dataset)
        del batch["label"]
        self.model.eval()
        out = self.model(**batch)
        self.assertEqual(set(out), {"y_prob", "logit"})

    def test_embeddings_assignments_and_attention(self):
        self.model.eval()
        self.assertEqual(self.model.get_attention_weights(), [None, None])
        with torch.no_grad():
            out = self.model(
                **_batch(self.dataset), embed=True, return_assignments=True
            )
        self.assertEqual(tuple(out["embed"].shape), (4, 8 * CLUSTERS))
        (assignment,) = out["assignments"]
        self.assertEqual(tuple(assignment.shape), (4, NODES, CLUSTERS))
        torch.testing.assert_close(assignment.sum(dim=-1), torch.ones(4, NODES))
        weights = self.model.get_attention_weights()
        self.assertEqual([tuple(w.shape) for w in weights], [(4, NODES, NODES)] * 2)

    def test_identity_positional_encoding(self):
        model = BrainNetworkTransformer(
            self.dataset, pos_encoding="identity", pos_embed_dim=8, **SMALL
        )
        self.assertEqual(tuple(model.node_identity.shape), (NODES, 8))
        out = model(**_batch(self.dataset), embed=True)
        self.assertEqual(tuple(out["logit"].shape), (4, 1))
        # The node features grow by the embedding size.
        transformer = model.attention_list[0].transformer
        self.assertEqual(transformer.linear1.in_features, NODES + 8)

    def test_without_pooling(self):
        model = BrainNetworkTransformer(
            self.dataset, layer_sizes=(NODES, NODES), pooling=(False, False)
        )
        out = model(**_batch(self.dataset), return_assignments=True)
        self.assertEqual(out["assignments"], [])
        self.assertEqual(model.embedding_dim, 8 * NODES)

    def test_backward_reaches_every_trainable_parameter(self):
        out = self.model(**_batch(self.dataset))
        out["loss"].backward()
        for name, param in self.model.named_parameters():
            if name == "_dummy_param":
                continue
            if name.endswith("cluster_centers"):
                # Frozen by default, as in the official configuration.
                self.assertFalse(param.requires_grad)
                self.assertIsNone(param.grad)
                continue
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(bool(torch.isfinite(param.grad).all()), name)

    def test_cluster_centres_are_orthogonal_and_stay_frozen(self):
        centers = self.model.attention_list[1].dec.assignment.cluster_centers
        before = centers.detach().clone()
        gram = before @ before.T
        off_diagonal = gram - torch.diag(torch.diagonal(gram))
        self.assertLess(off_diagonal.abs().max().item(), 1e-5)
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        trainer = Trainer(model=self.model, device="cpu", enable_logging=False)
        trainer.train(train_dataloader=loader, val_dataloader=loader, epochs=1)
        self.assertTrue(np.isfinite(trainer.evaluate(loader)["loss"]))
        torch.testing.assert_close(centers.detach(), before)

    def test_non_square_feature_raises(self):
        dataset = _dataset(shape=(NODES, NODES + 1))
        with self.assertRaisesRegex(ValueError, "square"):
            BrainNetworkTransformer(dataset, **SMALL)

    def test_batch_of_another_size_raises(self):
        batch = _batch(self.dataset)
        batch["connectivity"] = torch.zeros(4, NODES - 1, NODES - 1)
        with self.assertRaisesRegex(ValueError, "Expected a batch"):
            self.model(**batch)

    def test_invalid_settings_raise(self):
        with self.assertRaisesRegex(ValueError, "pos_encoding"):
            BrainNetworkTransformer(self.dataset, pos_encoding="sin", **SMALL)
        with self.assertRaisesRegex(ValueError, "entries"):
            BrainNetworkTransformer(
                self.dataset, layer_sizes=(NODES, 4, 2), pooling=(False, True)
            )
        with self.assertRaisesRegex(ValueError, "keeps its node count"):
            BrainNetworkTransformer(
                self.dataset, layer_sizes=(NODES, 4), pooling=(False, False)
            )
        with self.assertRaisesRegex(ValueError, "divisible"):
            BrainNetworkTransformer(self.dataset, num_heads=3, **SMALL)

    def test_too_many_default_clusters_for_a_small_graph(self):
        # 16 nodes give 16 features per node: the default 100 orthogonal
        # clusters do not fit, and the error names the fix.
        with self.assertRaisesRegex(ValueError, r"at most 16 clusters"):
            BrainNetworkTransformer(self.dataset)
        # An identity embedding widens the node features, so more fit.
        model = BrainNetworkTransformer(
            self.dataset,
            layer_sizes=(NODES, 20),
            pos_encoding="identity",
            pos_embed_dim=8,
            hidden_size=32,
        )
        self.assertEqual(model.layer_sizes, [NODES, 20])

    def test_several_keys_raise(self):
        dataset = _dataset(extra="second")
        with self.assertRaisesRegex(ValueError, "one feature key"):
            BrainNetworkTransformer(dataset, **SMALL)

    def test_eval_mode_is_deterministic(self):
        self.model.eval()
        batch = _batch(self.dataset)
        with torch.no_grad():
            torch.testing.assert_close(
                self.model(**batch)["logit"], self.model(**batch)["logit"]
            )

    def test_state_dict_round_trip(self):
        clone = BrainNetworkTransformer(self.dataset, **SMALL)
        clone.load_state_dict(self.model.state_dict())
        self.model.eval()
        clone.eval()
        batch = _batch(self.dataset)
        with torch.no_grad():
            torch.testing.assert_close(
                self.model(**batch)["logit"], clone(**batch)["logit"]
            )


if __name__ == "__main__":
    unittest.main()
