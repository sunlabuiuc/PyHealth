"""Unit tests for F821 undefined-name fixes in sage_sampler and molerec."""

import unittest

import torch

from pyhealth.models.molerec import graph_batch_from_smiles
from pyhealth.sampler.sage_sampler import Adj


class TestF821Fixes(unittest.TestCase):
    def test_sage_sampler_adj_to(self):
        adj_t = torch.tensor([1, 2, 3])
        e_id = torch.tensor([0, 1])
        adj = Adj(adj_t, e_id, (3, 2))
        moved = adj.to("cpu")
        self.assertEqual(moved.size, (3, 2))
        self.assertTrue(torch.equal(moved.adj_t, adj_t))
        self.assertTrue(torch.equal(moved.e_id, e_id))

        adj_no_eid = Adj(adj_t, None, (3, 2)).to("cpu")
        self.assertIsNone(adj_no_eid.e_id)

    def test_molerec_graph_batch_from_empty_smiles(self):
        batch = graph_batch_from_smiles([])
        self.assertEqual(batch["num_edges"], 0)
        self.assertEqual(batch["num_nodes"], 1)


if __name__ == "__main__":
    unittest.main()
