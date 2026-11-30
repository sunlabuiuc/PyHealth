"""Unit tests for NLP Scorer missing-module handling, sage_sampler.Adj, and molerec."""

import logging
import unittest
from unittest.mock import patch

import torch

from pyhealth.models.molerec import graph_batch_from_smiles
from pyhealth.nlp.metrics import ScoreMethod, Scorer
from pyhealth.sampler.sage_sampler import Adj


class _FakeMissingMethod(ScoreMethod):
    def missing_modules(self):
        return ("nonexistent_pkg_for_test",)

    def _score(self, meth, context):
        yield from ()


class TestAuditBugfixes(unittest.TestCase):
    def test_scorer_missing_modules_warns_without_installing(self):
        scorer = Scorer(methods={"fake": _FakeMissingMethod()})
        with (
            patch("os.system") as mock_system,
            self.assertLogs("pyhealth.nlp.metrics", level=logging.WARNING) as logs,
        ):
            missing = scorer._get_missing_modules()

        mock_system.assert_not_called()
        self.assertEqual(missing, ("nonexistent_pkg_for_test",))
        self.assertNotIn("fake", scorer.methods)
        self.assertTrue(any("pyhealth[nlp]" in msg for msg in logs.output))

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
