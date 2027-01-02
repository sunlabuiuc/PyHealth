"""Boosted-tree models return their feature matrix as ``embed`` when asked."""

import importlib.util
import unittest

import numpy as np

from pyhealth.datasets import create_sample_dataset, get_dataloader


@unittest.skipUnless(importlib.util.find_spec("xgboost"), "xgboost is not installed")
class TestBoostedTreeEmbed(unittest.TestCase):
    def setUp(self):
        from pyhealth.models import XGBoostModel

        samples = [
            {"patient_id": f"p{i}", "visit_id": f"v{i}",
             "conditions": ["a", "b"] if i % 2 else ["c"], "label": float(i % 3)}
            for i in range(24)
        ]
        self.data = create_sample_dataset(
            samples, {"conditions": "sequence"}, {"label": "regression"}, in_memory=True)
        self.model = XGBoostModel(self.data, bag_of_codes=True, n_estimators=5, max_depth=2)
        self.model.fit(self.data)
        self.batch = next(iter(get_dataloader(self.data, batch_size=8, shuffle=False)))

    def test_embed_is_the_feature_matrix(self):
        out = self.model(**self.batch, embed=True)
        expected = np.nan_to_num(self.model.build_feature_matrix(**self.batch))
        np.testing.assert_allclose(out["embed"].cpu().numpy(), expected, rtol=0, atol=1e-6)
        self.assertEqual(out["embed"].shape[0], 8)

    def test_no_embed_unless_asked(self):
        self.assertNotIn("embed", self.model(**self.batch))


if __name__ == "__main__":
    unittest.main()
