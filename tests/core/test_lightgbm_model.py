"""Tests for LightGBMModel.

Author: Satvik Vejendla (NetID: satvikv2)

Small synthetic tensors only (at most 120 samples, 2-6 columns, 30 trees), so
every test runs in well under a second. Trees have no gradients, so instead
of a gradient check these tests compare the model with plain LightGBM on the
same matrix and check the loss PyHealth computes from the trees' margin.
"""

import importlib.util
import os
import tempfile
import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.trainer import Trainer

HAS_LGB = importlib.util.find_spec("lightgbm") is not None
if HAS_LGB:
    import lightgbm as lgb

    from pyhealth.models import GradientBoostedTreeModel, LightGBMModel

# Small trees on small data: LightGBM's default min_child_samples (20) would
# leave most of these datasets with a single leaf.
SMALL = {"n_estimators": 30, "min_child_samples": 3, "random_state": 0}


def _pair_samples(n: int = 120, seed: int = 0) -> list[dict]:
    """(value set, candidate) style samples: a 4-dim embedding and a score.

    The label depends on the score and on the first embedding column, so a
    tree model can learn it.
    """
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n):
        embedding = rng.normal(size=4)
        score = rng.uniform()
        label = int(score + 0.5 * embedding[0] > 0.7)
        samples.append(
            {
                "patient_id": f"set{i // 6}",
                "title_embedding": embedding.astype(np.float32).tolist(),
                "score": [float(score)],
                "label": label,
            }
        )
    return samples


def _mode_samples(mode: str, n: int = 90) -> list[dict]:
    """Samples with a 2-column tensor input and a label of the given mode."""
    labels = {
        "binary": lambda i: int(i % 5 > 2),
        "multiclass": lambda i: i % 3,
        "multilabel": lambda i: ["a", "b", "c"][: 1 + i % 3],
        "regression": lambda i: float(i % 7) / 2,
    }[mode]
    return [
        {
            "patient_id": f"p{i}",
            "labs": [float(i % 7), float((i * 3) % 5)],
            "label": labels(i),
        }
        for i in range(n)
    ]


PAIR_SCHEMA = {"title_embedding": "tensor", "score": "tensor"}
WIDTH = {"binary": 1, "multiclass": 3, "multilabel": 3, "regression": 1}


def _matrix(dataset) -> np.ndarray:
    """The feature matrix built without the model, in input_schema order."""
    return np.stack(
        [
            np.concatenate(
                [
                    np.asarray(dataset[i]["title_embedding"], dtype=np.float32),
                    np.asarray(dataset[i]["score"], dtype=np.float32),
                ]
            )
            for i in range(len(dataset))
        ]
    )


@unittest.skipUnless(HAS_LGB, "lightgbm is not installed")
class TestLightGBMModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = create_sample_dataset(
            _pair_samples(), PAIR_SCHEMA, {"label": "binary"}
        )
        cls.labels = np.array([int(cls.dataset[i]["label"]) for i in range(120)])

    def loader(self, dataset=None, batch_size: int = 32):
        return get_dataloader(dataset or self.dataset, batch_size=batch_size)

    def test_is_a_gradient_boosted_tree_model(self):
        model = LightGBMModel(self.dataset, **SMALL)
        self.assertIsInstance(model, GradientBoostedTreeModel)
        self.assertEqual(model.mode, "binary")
        self.assertFalse(model.is_fitted)
        self.assertEqual(model.lgb_params["n_estimators"], 30)
        self.assertEqual(model.lgb_params["verbose"], -1)

    def test_feature_layout_follows_input_schema(self):
        model = LightGBMModel(self.dataset, **SMALL).fit(self.loader())
        self.assertEqual(
            model.feature_names,
            [f"title_embedding[{i}]" for i in range(4)] + ["score"],
        )

    def test_matches_plain_lightgbm(self):
        model = LightGBMModel(self.dataset, **SMALL).fit(self.loader())
        plain = lgb.LGBMClassifier(objective="binary", verbose=-1, **SMALL)
        X = _matrix(self.dataset)
        plain.fit(X, self.labels)
        batch = next(iter(self.loader(batch_size=120)))
        out = model(**batch)
        np.testing.assert_allclose(
            out["y_prob"][:, 0].numpy(), plain.predict_proba(X)[:, 1], rtol=1e-5
        )

    def test_forward_output_shapes_and_loss(self):
        model = LightGBMModel(self.dataset, **SMALL).fit(self.loader())
        batch = next(iter(self.loader(batch_size=16)))
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (16, 1))
        self.assertEqual(out["logit"].shape, (16, 1))
        self.assertEqual(out["y_true"].shape, (16, 1))
        np.testing.assert_allclose(
            torch.sigmoid(out["logit"]).numpy(), out["y_prob"].numpy(), rtol=1e-5
        )
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            out["logit"], batch["label"]
        )
        self.assertTrue(torch.allclose(out["loss"], expected))

    def test_learns_the_signal(self):
        model = LightGBMModel(self.dataset, **SMALL).fit(self.loader())
        scores = Trainer(model=model, enable_logging=False).evaluate(self.loader())
        self.assertGreater(scores["roc_auc"], 0.9)

    def test_every_mode(self):
        for mode in ("binary", "multiclass", "multilabel", "regression"):
            with self.subTest(mode=mode):
                ds = create_sample_dataset(
                    _mode_samples(mode), {"labs": "tensor"}, {"label": mode}
                )
                model = LightGBMModel(ds, **SMALL).fit(ds)
                trainer = Trainer(model=model, enable_logging=False)
                _, y_prob, _ = trainer.inference(get_dataloader(ds, batch_size=32))
                self.assertEqual(y_prob.shape, (len(ds), WIDTH[mode]))
                if mode == "multiclass":
                    np.testing.assert_allclose(y_prob.sum(1), 1.0, rtol=1e-5)
                if mode == "multilabel":
                    self.assertEqual(len(model.estimators_), 3)

    def test_balanced_weight(self):
        model = LightGBMModel(self.dataset, scale_pos_weight="balanced", **SMALL)
        model.fit(self.loader())
        positives = self.labels.sum()
        self.assertAlmostEqual(
            model.fitted_scale_pos_weight[0],
            (len(self.labels) - positives) / positives,
        )
        params = model.estimators_[0].get_params()
        self.assertAlmostEqual(
            params["scale_pos_weight"], model.fitted_scale_pos_weight[0]
        )

    def test_early_stopping_uses_best_iteration(self):
        model = LightGBMModel(
            self.dataset,
            n_estimators=200,
            learning_rate=0.3,
            min_child_samples=3,
            early_stopping_rounds=5,
            eval_metric="binary_logloss",
        )
        # Validation labels are noise, so the validation loss soon stops
        # improving while the training loss keeps falling.
        rng = np.random.default_rng(1)
        noisy = [
            {**s, "label": int(rng.integers(2))} for s in _pair_samples(60, seed=1)
        ]
        val = create_sample_dataset(noisy, PAIR_SCHEMA, {"label": "binary"})
        model.fit(self.loader(), self.loader(val))
        best = model.estimators_[0].best_iteration_
        self.assertGreater(best, 0)
        self.assertLess(best, 200)

    def test_early_stopping_needs_val_data(self):
        model = LightGBMModel(self.dataset, early_stopping_rounds=5, **SMALL)
        with self.assertRaisesRegex(ValueError, "val_data"):
            model.fit(self.loader())

    def test_contributions_add_up_to_the_margin(self):
        model = LightGBMModel(self.dataset, **SMALL).fit(self.loader())
        batch = next(iter(self.loader(batch_size=20)))
        out = model.explain(**batch)
        total = sum(a.sum(1) for a in out["attributions"].values()) + out["bias"]
        np.testing.assert_allclose(
            total.numpy(), out["logit"][:, 0].numpy(), rtol=1e-4, atol=1e-4
        )
        self.assertEqual(out["attributions"]["title_embedding"].shape, (20, 4))

    def test_checkpoint_round_trip(self):
        for mode in ("binary", "multiclass"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                ds = create_sample_dataset(
                    _mode_samples(mode), {"labs": "tensor"}, {"label": mode}
                )
                model = LightGBMModel(ds, **SMALL).fit(ds)
                path = os.path.join(tmp, "model.ckpt")
                Trainer(model=model, enable_logging=False).save_ckpt(path)
                fresh = LightGBMModel(ds)
                Trainer(model=fresh, enable_logging=False).load_ckpt(path)
                for batch in get_dataloader(ds, batch_size=45):
                    a, b = model(**batch), fresh(**batch)
                    torch.testing.assert_close(a["y_prob"], b["y_prob"])
                    torch.testing.assert_close(a["logit"], b["logit"])

    def test_forward_before_fit_raises(self):
        model = LightGBMModel(self.dataset, **SMALL)
        with self.assertRaisesRegex(RuntimeError, "not fitted"):
            model(**next(iter(self.loader())))

    def test_invalid_arguments(self):
        for kwargs in (
            {"scale_pos_weight": 2.0, "is_unbalance": True},
            {"num_class": 2},
            {"objective": "regression"},
            {"early_stopping_rounds": 0},
            {"scale_pos_weight": "half"},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                LightGBMModel(self.dataset, **kwargs)


if __name__ == "__main__":
    unittest.main()
