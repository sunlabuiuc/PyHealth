# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
"""Synthetic LightGBM parity, PyHealth API, leakage guards and persistence."""

import importlib
from unittest.mock import patch

import numpy as np
import pytest
import torch

lgb = pytest.importorskip("lightgbm")
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import GradientBoostedTreeModel, LightGBMModel
from pyhealth.trainer import Trainer


def dataset(mode="regression", n=18):
    rng = np.random.default_rng(7)
    X = rng.normal(size=(n, 4)).astype(np.float32)
    X[:, 1] = np.arange(n) % 3
    X[::7, 0] = np.nan
    X[:, 3] = np.nan
    y = 30 + 5 * np.nan_to_num(X[:, 0]) + X[:, 1]
    if mode == "binary":
        y = (y > 31).astype(int).tolist()
    elif mode == "multiclass":
        y = (np.arange(n) % 3).tolist()
    elif mode == "multilabel":
        y = [["a"] if i % 2 else ["b", "c"] for i in range(n)]
    return create_sample_dataset(
        [
            {"patient_id": str(i % 5), "x": x.tolist(), "y": label}
            for i, (x, label) in enumerate(zip(X, y))
        ],
        {"x": "tensor"},
        {"y": mode},
    )


def model(ds, **kwargs):
    return LightGBMModel(
        ds,
        n_estimators=4,
        num_leaves=3,
        min_data_in_leaf=3,
        deterministic=True,
        force_col_wise=True,
        **kwargs,
    )


@pytest.mark.parametrize("mode", ["regression", "binary", "multiclass", "multilabel"])
def test_modes_shapes_shap_and_weights_only_reload(mode, tmp_path):
    ds = dataset(mode)
    m = model(
        ds, categorical_feature=[1], feature_names={"x": ["a", "b", "c", "d"]}
    ).fit(ds)
    assert isinstance(m, GradientBoostedTreeModel)
    batch = next(iter(get_dataloader(ds, 4, shuffle=False)))
    out = m(**batch)
    width = 3 if mode in ("multiclass", "multilabel") else 1
    assert out["y_prob"].shape == (4, width)
    assert torch.isfinite(out["loss"])
    shap = m.explain(**batch)
    total = shap["attributions"]["x"].sum(1) + shap["bias"]
    expected = out["logit"] if width > 1 else out["logit"].squeeze(-1)
    torch.testing.assert_close(total, expected, atol=1e-4, rtol=1e-4)
    trainer = Trainer(model=m, device="cpu", enable_logging=False)
    checkpoint = str(tmp_path / "model.ckpt")
    trainer.save_ckpt(checkpoint)
    restored = model(ds)
    Trainer(model=restored, device="cpu", enable_logging=False).load_ckpt(checkpoint)
    torch.testing.assert_close(
        restored(**batch)["y_prob"], out["y_prob"], rtol=0, atol=0
    )
    assert restored.feature_names == ["a", "b", "c", "d"]
    assert restored.categorical_feature == [1]


def test_native_regression_parity_and_trainer_evaluation():
    ds = dataset()
    m = model(ds, categorical_feature=[1]).fit(ds)
    X, y = m._collect(ds, "reference")
    reference = lgb.train(
        dict(m.lgb_params, objective="regression"),
        lgb.Dataset(X, label=y, categorical_feature=[1]),
        num_boost_round=4,
    )
    np.testing.assert_allclose(
        m.predict_numpy(X)[1][:, 0], reference.predict(X, num_threads=1)
    )
    trainer = Trainer(
        model=m, device="cpu", enable_logging=False, metrics=["mae", "mse"]
    )
    scores = trainer.evaluate(get_dataloader(ds, 19, shuffle=False))
    assert scores["mae"] >= 0 and scores["mse"] >= 0
    with pytest.raises(TypeError, match="fit"):
        trainer.train(train_dataloader=get_dataloader(ds, 16), epochs=1)


def test_early_stopping_requires_validation_and_checkpoint_keeps_best(tmp_path):
    ds = dataset()
    with pytest.raises(ValueError, match="val_data"):
        model(ds, early_stopping_rounds=2).fit(ds)
    m = model(ds, early_stopping_rounds=2).fit(ds, ds)
    assert m.estimators_[0]["booster"].best_iteration > 0
    X, _ = m._collect(ds, "test")
    restored = model(ds)
    restored.load_state_dict(m.state_dict())
    np.testing.assert_array_equal(m.predict_numpy(X)[1], restored.predict_numpy(X)[1])


def test_binary_weights_are_training_only_and_constant_multilabel_supported():
    train = dataset("binary")
    validation = dataset("binary", 20)
    m = model(train, scale_pos_weight="balanced").fit(train, validation)
    _, y = m._collect(train, "train")
    assert m.fitted_scale_pos_weight == [float((y == 0).sum() / (y == 1).sum())]
    ds = create_sample_dataset(
        [{"x": [float(i)], "y": ["always"]} for i in range(10)],
        {"x": "tensor"},
        {"y": "multilabel"},
    )
    m = model(ds).fit(ds)
    assert np.isfinite(m.predict_numpy(np.ones((3, 1)))[1]).all()


def test_bag_of_codes_and_drop_last():
    ds = create_sample_dataset(
        [{"codes": ["A"] * (i % 3 + 1), "y": float(i)} for i in range(10)],
        {"codes": "sequence"},
        {"y": "regression"},
    )
    with pytest.raises(ValueError, match="bag_of_codes"):
        model(ds)
    m = model(ds, bag_of_codes=True).fit(ds)
    assert m.feature_names == ["codes=A"]
    loader = torch.utils.data.DataLoader(list(ds), batch_size=5, drop_last=True)
    with pytest.raises(ValueError, match="drop_last"):
        m.fit(loader)


@pytest.mark.parametrize(
    "params",
    [
        {"objective": "poisson"},
        {"num_iterations": 9},
        {"num_thread": 2},
        {"sigmoid": 2},
        {"categorical_feature": [5]},
        {"categorical_feature": [1, 1]},
        {"categorical_feature": [1.5]},
    ],
)
def test_invalid_parameters(params):
    with pytest.raises(ValueError):
        model(dataset(), **params).fit(dataset())


def test_optional_dependency_error():
    original = importlib.import_module

    def missing(name, *args, **kwargs):
        if name == "lightgbm":
            raise ImportError("missing")
        return original(name, *args, **kwargs)

    with (
        patch("importlib.import_module", side_effect=missing),
        pytest.raises(ImportError, match=r"pyhealth\[lightgbm\]"),
    ):
        model(dataset())


def test_fractional_category_rejected():
    ds = dataset()
    with pytest.raises(ValueError, match="Categorical codes"):
        model(ds, categorical_feature=[0]).fit(ds)


@pytest.mark.parametrize("alias", ["boost", "boosting", "boosting_type"])
def test_dart_early_stopping_alias_rejected(alias):
    with pytest.raises(ValueError, match="DART"):
        model(dataset(), early_stopping_rounds=2, **{alias: "dart"})


@pytest.mark.parametrize(
    "params",
    [
        {"n_estimators": 0},
        {"n_estimators": 1.5},
        {"n_jobs": 0},
        {"num_leaves": 1},
        {"learning_rate": float("nan")},
        {"early_stopping_rounds": 1.5},
        {"linear_tree": True},
    ],
)
def test_configuration_validation(params):
    with pytest.raises(ValueError):
        LightGBMModel(dataset(), **params)


def test_prediction_validates_categories_and_no_backpropagation():
    ds = dataset()
    m = model(ds, categorical_feature=[1]).fit(ds)
    X, _ = m._collect(ds, "test")
    X[0, 1] = 0.5
    with pytest.raises(ValueError, match="Categorical codes"):
        m.predict_numpy(X)
    out = m(**next(iter(get_dataloader(ds, 4, shuffle=False))))
    assert not out["logit"].requires_grad
    assert not out["loss"].requires_grad


def test_fitting_changes_predictions_and_reduces_training_error():
    ds = create_sample_dataset(
        [{"x": [float(i)], "y": float(i)} for i in range(16)],
        {"x": "tensor"},
        {"y": "regression"},
    )
    m = model(ds)
    with pytest.raises(RuntimeError, match="not fitted"):
        m.predict_numpy(np.zeros((2, 1)))
    m.fit(ds)
    X, y = m._collect(ds, "train")
    pred = m.predict_numpy(X)[1].ravel()
    assert np.std(pred) > 0
    assert np.mean((pred - y) ** 2) < np.mean((y - y.mean()) ** 2)


def test_early_stopping_stops_before_limit_on_opposed_validation():
    train = create_sample_dataset(
        [{"x": [float(i)], "y": float(i)} for i in range(16)],
        {"x": "tensor"},
        {"y": "regression"},
    )
    val = create_sample_dataset(
        [{"x": [float(i)], "y": float(15 - i)} for i in range(16)],
        {"x": "tensor"},
        {"y": "regression"},
        input_processors=train.input_processors,
        output_processors=train.output_processors,
    )
    m = LightGBMModel(
        train,
        n_estimators=20,
        num_leaves=3,
        min_data_in_leaf=2,
        early_stopping_rounds=2,
    ).fit(train, val)
    assert 0 < m.estimators_[0]["booster"].best_iteration < 20
