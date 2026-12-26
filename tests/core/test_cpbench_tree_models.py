"""The CPBench harness fits boosted-tree models with their own fit, and checkpoints them."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks.cpbench.shared.evaluation_preparation import (
    save_checkpoint,
    train_model,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader

try:
    import xgboost  # noqa: F401
except ImportError:  # pragma: no cover
    xgboost = None


def _dataset(n=200, seed=0):
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        positive = bool(rng.random() < 0.5)
        codes = [f"c{j}" for j in rng.choice(30, size=4, replace=False)] + (["signal"] if positive else [])
        samples.append({"patient_id": f"p{i}", "visit_id": f"v{i}", "conditions": codes, "label": int(positive)})
    return create_sample_dataset(samples=samples, input_schema={"conditions": "sequence"},
                                 output_schema={"label": "binary"}, dataset_name="trees")


@unittest.skipUnless(xgboost is not None, "xgboost is not installed")
class TestTreeModelsInTheHarness(unittest.TestCase):
    def test_train_model_fits_the_trees_with_early_stopping(self):
        from pyhealth.models import XGBoostModel

        data = _dataset()
        model = XGBoostModel(data, n_estimators=40, bag_of_codes=True, early_stopping_rounds=5,
                             eval_metric="logloss", n_jobs=1)
        train_model(model, data, data, {"epochs": 50, "monitor": "loss", "monitor_criterion": "min", "patience": 5},
                    batch_size=64, seed=0, device="cpu")
        self.assertTrue(model.is_fitted)
        right = total = 0
        for batch in get_dataloader(data, 64):
            out = model(**batch)
            right += ((out["y_prob"][:, 0] > 0.5).long() == batch["label"].long().reshape(-1)).sum().item()
            total += batch["label"].shape[0]
        self.assertGreater(right / total, 0.95)

    def test_the_trees_follow_the_run_seed_unless_one_is_given(self):
        from pyhealth.models import XGBoostModel

        data = _dataset(80)
        free = XGBoostModel(data, n_estimators=5, bag_of_codes=True, n_jobs=1)
        train_model(free, data, data, {"epochs": 1}, batch_size=64, seed=7, device="cpu")
        self.assertEqual(free.xgb_params["random_state"], 7)
        pinned = XGBoostModel(data, n_estimators=5, bag_of_codes=True, n_jobs=1, random_state=3)
        train_model(pinned, data, data, {"epochs": 1}, batch_size=64, seed=7, device="cpu")
        self.assertEqual(pinned.xgb_params["random_state"], 3)

    def test_a_gradient_model_still_uses_the_trainer(self):
        from pyhealth.models import LogisticRegression

        data = _dataset(60)
        model = LogisticRegression(data, embedding_dim=4)
        train_model(model, data, data, {"epochs": 1}, batch_size=30, seed=0, device="cpu")
        self.assertFalse(hasattr(model, "is_fitted"))

    def test_checkpoint_round_trip_keeps_predictions(self):
        from pyhealth.models import XGBoostModel
        from pyhealth.trainer import Trainer

        data = _dataset()
        model = XGBoostModel(data, n_estimators=20, bag_of_codes=True, n_jobs=1)
        train_model(model, data, data, {"epochs": 1}, batch_size=64, seed=0, device="cpu")
        batch = next(iter(get_dataloader(data, 64)))
        before = model(**batch)["y_prob"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint"
            save_checkpoint(model, data, path)
            other = XGBoostModel(data, n_estimators=20, bag_of_codes=True, n_jobs=1)
            Trainer(other, device="cpu", enable_logging=False).load_ckpt(str(path / "model.ckpt"))
        self.assertTrue(torch.equal(before, other(**batch)["y_prob"]))


if __name__ == "__main__":
    unittest.main()
