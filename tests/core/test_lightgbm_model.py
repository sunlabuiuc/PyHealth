"""Tests for LightGBMModel.

Author: Satvik Vejendla (NetID: satvikv2)

Small synthetic tensors only (at most 120 samples, 2-6 columns, 30 trees), so
every test runs in well under a second. Trees have no gradients, so instead
of a gradient check these tests compare the model with plain LightGBM on the
same matrix and check the loss PyHealth computes from the trees' margin.

``TestLightGBMModel`` needs the optional lightgbm package.
``TestLightGBMWrapper`` always runs: it swaps in a small linear stand-in for
the lightgbm module, so the wrapper's own logic (parameters, label modes,
early-stopping arguments for both LightGBM fit APIs, SHAP layout and
checkpoints) is tested where lightgbm is not installed.
"""

import importlib.util
import json
import os
import sys
import tempfile
import types
import unittest

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GradientBoostedTreeModel, LightGBMModel
from pyhealth.trainer import Trainer

HAS_LGB = importlib.util.find_spec("lightgbm") is not None
if HAS_LGB:
    import lightgbm as lgb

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


class _FakeBooster:
    """Linear stand-in for ``lightgbm.Booster``: margin = X @ w + b."""

    def __init__(self, w=None, b=None, objective="binary", model_str=None):
        if model_str is not None:
            state = json.loads(model_str)
            w, b, objective = state["w"], state["b"], state["objective"]
        self.w = np.asarray(w, dtype=np.float64)
        self.b = np.asarray(b, dtype=np.float64)
        self.objective = objective

    def predict(self, X, raw_score=False, pred_contrib=False):
        X = np.nan_to_num(np.asarray(X, dtype=np.float64))
        w = self.w.reshape(len(X[0]), -1)
        b = self.b.reshape(-1)
        if pred_contrib:
            # One block of (columns..., bias) per class, as LightGBM lays it out.
            blocks = [
                np.column_stack([X * w[:, c], np.full(len(X), b[c])])
                for c in range(w.shape[1])
            ]
            return np.concatenate(blocks, axis=1)
        margin = X @ w + b
        if self.objective != "multiclass":
            margin = margin[:, 0]
        if raw_score or self.objective.startswith("regression"):
            return margin
        if self.objective == "multiclass":
            e = np.exp(margin - margin.max(1, keepdims=True))
            return e / e.sum(1, keepdims=True)
        return 1.0 / (1.0 + np.exp(-margin))

    def model_to_string(self):
        return json.dumps(
            {"w": self.w.tolist(), "b": self.b.tolist(), "objective": self.objective}
        )


class _FakeEstimator:
    """Stand-in for LightGBM's scikit-learn estimators (least squares fit)."""

    default_objective = "binary"

    def __init__(self, objective=None, **params):
        self.params = {"objective": objective or self.default_objective, **params}
        self.fit_kwargs = None

    def get_params(self):
        return dict(self.params)

    def _fit(self, X, y, kwargs):
        self.fit_kwargs = kwargs
        objective = self.params["objective"]
        A = np.column_stack([np.nan_to_num(X), np.ones(len(X))])
        if objective == "multiclass":
            targets = 4.0 * np.eye(int(y.max()) + 1)[y.astype(int)] - 2.0
        elif objective == "binary":
            targets = 4.0 * y - 2.0
        else:
            targets = y.astype(np.float64)
        coef = np.linalg.lstsq(A, targets, rcond=None)[0]
        self.booster_ = _FakeBooster(coef[:-1], coef[-1], objective)
        return self


class _FakeClassifier(_FakeEstimator):
    """Fit signature of LightGBM 4.7+ (``eval_X`` / ``eval_y``)."""

    def fit(self, X, y, eval_X=None, eval_y=None, eval_metric=None, callbacks=None):
        return self._fit(
            X,
            y,
            {
                "eval_X": eval_X,
                "eval_y": eval_y,
                "eval_metric": eval_metric,
                "callbacks": callbacks,
            },
        )


class _FakeRegressor(_FakeClassifier):
    default_objective = "regression"


class _LegacyClassifier(_FakeEstimator):
    """Fit signature of LightGBM before 4.7 (``eval_set``)."""

    def fit(self, X, y, eval_set=None, eval_metric=None, callbacks=None):
        return self._fit(
            X,
            y,
            {"eval_set": eval_set, "eval_metric": eval_metric, "callbacks": callbacks},
        )


def _fake_lightgbm(classifier=_FakeClassifier) -> types.ModuleType:
    """A module with the parts of lightgbm that LightGBMModel uses."""
    module = types.ModuleType("lightgbm")
    module.LGBMClassifier = classifier
    module.LGBMRegressor = _FakeRegressor
    module.Booster = lambda model_str: _FakeBooster(model_str=model_str)
    module.early_stopping = lambda rounds, verbose: ("early_stopping", rounds)
    return module


class TestLightGBMWrapper(unittest.TestCase):
    """Wrapper logic against the linear stand-in; runs without lightgbm."""

    @classmethod
    def setUpClass(cls):
        cls.dataset = create_sample_dataset(
            _pair_samples(), PAIR_SCHEMA, {"label": "binary"}
        )

    def setUp(self):
        self.use_lightgbm(_fake_lightgbm())

    def use_lightgbm(self, module):
        # Swap only the lightgbm entry: restoring all of sys.modules would
        # also drop modules first imported during the test.
        missing = object()
        previous = sys.modules.get("lightgbm", missing)
        sys.modules["lightgbm"] = module

        def restore():
            if previous is missing:
                sys.modules.pop("lightgbm", None)
            else:
                sys.modules["lightgbm"] = previous

        self.addCleanup(restore)

    def loader(self, dataset=None, batch_size: int = 32):
        return get_dataloader(dataset or self.dataset, batch_size=batch_size)

    def mode_dataset(self, mode: str):
        return create_sample_dataset(
            _mode_samples(mode), {"labs": "tensor"}, {"label": mode}
        )

    def test_missing_lightgbm_raises_with_install_hint(self):
        self.use_lightgbm(None)
        with self.assertRaisesRegex(ImportError, "pip install lightgbm"):
            LightGBMModel(self.dataset)

    def test_parameters_reach_the_estimator(self):
        model = LightGBMModel(
            self.dataset,
            n_estimators=7,
            learning_rate=0.2,
            num_leaves=15,
            subsample=0.5,
            scale_pos_weight="balanced",
            reg_lambda=1.0,
        ).fit(self.loader())
        params = model.estimators_[0].get_params()
        self.assertEqual(params["objective"], "binary")
        self.assertEqual(params["n_estimators"], 7)
        self.assertEqual(params["num_leaves"], 15)
        self.assertEqual(params["subsample_freq"], 1)
        self.assertEqual(params["reg_lambda"], 1.0)
        self.assertEqual(params["verbose"], -1)
        self.assertAlmostEqual(
            params["scale_pos_weight"], model.fitted_scale_pos_weight[0]
        )
        self.assertNotIn("max_depth", params)

    def test_every_mode(self):
        for mode in ("binary", "multiclass", "multilabel", "regression"):
            with self.subTest(mode=mode):
                ds = self.mode_dataset(mode)
                model = LightGBMModel(ds).fit(ds)
                trainer = Trainer(model=model, enable_logging=False)
                _, y_prob, _ = trainer.inference(get_dataloader(ds, batch_size=32))
                self.assertEqual(y_prob.shape, (len(ds), WIDTH[mode]))
                objective = model.estimators_[0].get_params()["objective"]
                if mode == "multiclass":
                    self.assertEqual(objective, "multiclass")
                    np.testing.assert_allclose(y_prob.sum(1), 1.0, rtol=1e-5)
                if mode == "multilabel":
                    self.assertEqual(len(model.estimators_), 3)
                    self.assertIsInstance(model.estimators_[0], _FakeRegressor)
                    self.assertEqual(objective, "binary")
                if mode == "regression":
                    self.assertEqual(objective, "regression")

    def test_regression_accepts_custom_objective(self):
        ds = self.mode_dataset("regression")
        model = LightGBMModel(ds, objective="regression_l1").fit(ds)
        self.assertEqual(
            model.estimators_[0].get_params()["objective"], "regression_l1"
        )

    def test_forward_matches_the_booster(self):
        model = LightGBMModel(self.dataset).fit(self.loader())
        batch = next(iter(self.loader(batch_size=120)))
        out = model(**batch)
        booster = model.estimators_[0].booster_
        X = _matrix(self.dataset)
        np.testing.assert_allclose(
            out["y_prob"][:, 0].numpy(), booster.predict(X), rtol=1e-5
        )
        np.testing.assert_allclose(
            out["logit"][:, 0].numpy(), booster.predict(X, raw_score=True), rtol=1e-4
        )

    def test_early_stopping_with_eval_x_api(self):
        model = LightGBMModel(
            self.dataset, early_stopping_rounds=5, eval_metric="average_precision"
        ).fit(self.loader(), self.loader())
        kwargs = model.estimators_[0].fit_kwargs
        self.assertEqual(kwargs["eval_X"].shape, (120, 5))
        self.assertEqual(kwargs["eval_y"].shape[0], 120)
        self.assertEqual(kwargs["eval_metric"], "average_precision")
        self.assertEqual(kwargs["callbacks"], [("early_stopping", 5)])

    def test_early_stopping_with_eval_set_api(self):
        self.use_lightgbm(_fake_lightgbm(_LegacyClassifier))
        model = LightGBMModel(self.dataset, early_stopping_rounds=3)
        model.fit(self.loader(), self.loader())
        kwargs = model.estimators_[0].fit_kwargs
        ((eval_X, eval_y),) = kwargs["eval_set"]
        self.assertEqual(eval_X.shape, (120, 5))
        self.assertEqual(eval_y.shape[0], 120)
        self.assertEqual(kwargs["callbacks"], [("early_stopping", 3)])

    def test_validation_without_early_stopping(self):
        model = LightGBMModel(self.dataset).fit(self.loader(), self.loader())
        self.assertEqual(model.estimators_[0].fit_kwargs["callbacks"], [])

    def test_early_stopping_needs_val_data(self):
        model = LightGBMModel(self.dataset, early_stopping_rounds=5)
        with self.assertRaisesRegex(ValueError, "val_data"):
            model.fit(self.loader())

    def test_contributions_add_up_to_the_margin(self):
        for mode in ("binary", "multiclass", "multilabel"):
            with self.subTest(mode=mode):
                ds = self.mode_dataset(mode)
                model = LightGBMModel(ds).fit(ds)
                batch = next(iter(get_dataloader(ds, batch_size=20)))
                out = model.explain(**batch)
                total = out["attributions"]["labs"].sum(1) + out["bias"]
                logit = out["logit"] if mode != "binary" else out["logit"][:, 0]
                np.testing.assert_allclose(
                    total.numpy(), logit.numpy(), rtol=1e-4, atol=1e-4
                )

    def test_checkpoint_round_trip(self):
        for mode in ("binary", "multiclass"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                ds = self.mode_dataset(mode)
                model = LightGBMModel(ds).fit(ds)
                path = os.path.join(tmp, "model.ckpt")
                Trainer(model=model, enable_logging=False).save_ckpt(path)
                fresh = LightGBMModel(ds)
                Trainer(model=fresh, enable_logging=False).load_ckpt(path)
                self.assertIsInstance(fresh.estimators_[0], _FakeBooster)
                for batch in get_dataloader(ds, batch_size=45):
                    a, b = model(**batch), fresh(**batch)
                    torch.testing.assert_close(a["y_prob"], b["y_prob"])
                    torch.testing.assert_close(a["logit"], b["logit"])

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
        params = {"n_estimators": 200, "learning_rate": 0.3, "min_child_samples": 3}
        model = LightGBMModel(
            self.dataset,
            early_stopping_rounds=5,
            eval_metric="binary_logloss",
            **params,
        )
        # With 120 training samples the trees soon overfit, so the loss on
        # held-out samples stops improving long before 200 rounds.
        val = create_sample_dataset(
            _pair_samples(60, seed=1), PAIR_SCHEMA, {"label": "binary"}
        )
        model.fit(self.loader(), self.loader(val))
        best = model.estimators_[0].best_iteration_
        self.assertGreater(best, 1)
        self.assertLess(best, 200)

        # forward uses the trees up to best_iteration only.
        X = _matrix(self.dataset)
        batch = next(iter(self.loader(batch_size=120)))
        y_prob = model(**batch)["y_prob"]
        booster = model.estimators_[0].booster_
        np.testing.assert_allclose(
            y_prob[:, 0].numpy(),
            booster.predict(X, num_iteration=best),
            rtol=1e-5,
        )
        full = LightGBMModel(self.dataset, **params).fit(self.loader())
        self.assertFalse(np.allclose(y_prob.numpy(), full(**batch)["y_prob"].numpy()))

        # A checkpoint keeps only the best iteration's trees.
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "model.ckpt")
            Trainer(model=model, enable_logging=False).save_ckpt(path)
            fresh = LightGBMModel(self.dataset)
            Trainer(model=fresh, enable_logging=False).load_ckpt(path)
        self.assertEqual(fresh.estimators_[0].num_trees(), best)
        torch.testing.assert_close(fresh(**batch)["y_prob"].cpu(), y_prob.cpu())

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

    def test_contributions_add_up_for_multiclass_and_multilabel(self):
        # Checks the (n, n_classes, n_columns + 1) reshape against real
        # LightGBM's pred_contrib layout, not only the stand-in's.
        for mode in ("multiclass", "multilabel"):
            with self.subTest(mode=mode):
                ds = create_sample_dataset(
                    _mode_samples(mode), {"labs": "tensor"}, {"label": mode}
                )
                model = LightGBMModel(ds, **SMALL).fit(ds)
                batch = next(iter(get_dataloader(ds, batch_size=30)))
                out = model.explain(**batch)
                self.assertEqual(out["attributions"]["labs"].shape, (30, 2, 3))
                total = out["attributions"]["labs"].sum(1) + out["bias"]
                np.testing.assert_allclose(
                    total.numpy(), out["logit"].numpy(), rtol=1e-4, atol=1e-4
                )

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
