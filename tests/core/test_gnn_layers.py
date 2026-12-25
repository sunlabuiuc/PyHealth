"""Graph layers and the optional adjacency inputs of GCN and GAT."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GAT, GCN
from pyhealth.models.gnn import (
    GraphAttention,
    GraphConvolution,
    _align_visit_embeddings,
)


def _batch():
    samples = [
        {"patient_id": f"p{i}", "visit_id": "v", "diagnoses": [["a", "b"], ["c"]], "procedures": [["x"], ["y"]], "label": i % 2}
        for i in range(2)
    ]
    dataset = create_sample_dataset(samples, {"diagnoses": "nested_sequence", "procedures": "nested_sequence"}, {"label": "binary"})
    return dataset, next(iter(get_dataloader(dataset, 2, shuffle=False)))


class TestLayers(unittest.TestCase):
    def test_convolution_on_dense_and_sparse_graphs_agrees(self):
        torch.manual_seed(0)
        x = torch.randn(4, 3)
        adj = torch.eye(4) + torch.diag(torch.ones(3), 1)
        for init, bias in (("uniform", True), ("kaiming", True), ("xavier", False)):
            layer = GraphConvolution(3, 2, bias=bias, init=init)
            dense = layer(x, adj)
            torch.testing.assert_close(layer(x, adj.to_sparse()), dense)
            torch.testing.assert_close(layer(x[None], adj)[0], dense)
        with self.assertRaises(NotImplementedError):
            GraphConvolution(3, 2, init="zeros")
        self.assertEqual(repr(layer), "GraphConvolution (3 -> 2)")

    def test_attention_on_one_graph_matches_the_batched_form(self):
        torch.manual_seed(0)
        x, adj = torch.randn(4, 3), torch.ones(4, 4)
        for concat in (True, False):
            layer = GraphAttention(3, 2, dropout=0.0, alpha=0.2, concat=concat)
            torch.testing.assert_close(layer(x[None], adj)[0], layer(x, adj))
        self.assertEqual(repr(layer), "GraphAttention (3 -> 2)")

    def test_visits_are_broadcast_or_padded_to_the_longest(self):
        long, static, short = torch.ones(1, 3, 2), torch.ones(1, 1, 2), torch.ones(1, 2, 2)
        aligned, visits = _align_visit_embeddings([long, static, short])
        self.assertEqual(visits, 3)
        torch.testing.assert_close(aligned[1], torch.ones(1, 3, 2))
        self.assertEqual(aligned[2][0, 2].tolist(), [0.0, 0.0])


class TestAdjacency(unittest.TestCase):
    def test_models_take_feature_and_visit_graphs(self):
        dataset, batch = _batch()
        for cls in (GCN, GAT):
            torch.manual_seed(0)
            model = cls(dataset, embedding_dim=4, nhid=4).eval()
            with torch.no_grad():
                plain = model(**batch)["logit"]
                torch.testing.assert_close(model(**batch, feature_adj=torch.eye(2))["logit"], plain)
                torch.testing.assert_close(model(**batch, feature_adj=torch.eye(2).expand(2, -1, -1).tolist())["logit"], plain)
                torch.testing.assert_close(model(**batch, visit_adj=torch.ones(2, 2, 2))["logit"], plain)
                self.assertEqual(tuple(model(**batch, visit_adj=torch.ones(2, 1, 1), embed=True)["embed"].shape), (2, 1))
            for bad in ({"feature_adj": torch.eye(3)}, {"feature_adj": torch.ones(3, 2, 2)}, {"feature_adj": torch.ones(2)},
                        {"visit_adj": torch.ones(2, 2)}, {"visit_adj": torch.ones(2, 2, 3)}, {"visit_adj": torch.ones(2, 5, 5)}):
                with self.assertRaises(ValueError):
                    model(**batch, **bad)


if __name__ == "__main__":
    unittest.main()
