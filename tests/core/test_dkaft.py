"""Fast synthetic tests for :class:`pyhealth.models.DKAFT`.

Contributors: Gayatri Gopavajhala and Abhinav Pasula
"""

import numpy as np
import pytest
import torch
from scipy.stats import norm

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DKAFT
from pyhealth.models.dkaft import (
    SparseGPLayer,
    dkaft_loss,
    mean_average_precision_at_r,
    semihard_triplets,
    snr_distance,
)
from pyhealth.tasks import InHospitalSurvivalMIMIC4, YAIBMortalityMIMIC3

SMALL = {"embedding_dim": 8, "n_seq_repr": 8, "n_sta_repr": 2}
HEAD_CONFIGS = [
    {"head": "svgp"},
    {"head": "ppgp"},
    {"head": "linear"},
    {"head": "linear", "mc_dropout": 0.2},
]


# ---------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def dense_dataset():
    """Eight patients with a dense ``[4, 3]`` series and two static values."""
    rng = np.random.default_rng(0)
    samples = [
        {
            "patient_id": f"p{i}",
            "seq": rng.normal(size=(4, 3)).tolist(),
            "static": rng.normal(size=2).tolist(),
            "duration": [1.0 + i],
            "event": [float(i % 3 != 0)],
        }
        for i in range(8)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema={"seq": "tensor", "static": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
        dataset_name="dkaft_dense",
    )


@pytest.fixture(scope="module")
def yaib_dataset():
    """Four patients in the YAIB MIMIC format; patient p1 has a shorter stay."""
    features = len(InHospitalSurvivalMIMIC4.DYNAMIC_FEATURES)
    rng = np.random.default_rng(0)
    samples = []
    for i in range(4):
        steps = 6 if i != 1 else 3
        values = rng.normal(size=(steps, features))
        values[rng.random(values.shape) < 0.5] = np.nan
        samples.append(
            {
                "patient_id": f"p{i}",
                "dynamic": {
                    "time": [float(h) for h in range(steps)],
                    "values": values,
                },
                "static": [60.0, 1.0, float("nan"), 70.0],
                "summary": rng.normal(size=features + 4).tolist(),
                "duration": [1.0 + i],
                "event": [float(i % 2)],
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema=InHospitalSurvivalMIMIC4.input_schema,
        output_schema=InHospitalSurvivalMIMIC4.output_schema,
        dataset_name="dkaft_yaib",
    )


def _batch(dataset, batch_size=8):
    return next(iter(get_dataloader(dataset, batch_size=batch_size, shuffle=False)))


def _model(dataset, **kwargs):
    """A small DKAFT whose inducing points are initialized from ``dataset``."""
    torch.manual_seed(0)
    config = {"num_inducing": 4, **SMALL, **kwargs}
    model = DKAFT(dataset, seq_keys=["seq"], static_keys=["static"], **config)
    loader = get_dataloader(dataset, batch_size=8, shuffle=False)
    model.initialize_inducing_points(loader)
    return model


# ------------------------------------------------- instantiation and forward
@pytest.mark.parametrize("config", HEAD_CONFIGS)
def test_instantiation(dense_dataset, config):
    model = _model(dense_dataset, **config)
    assert model.repr_dim == 2 + 8
    assert model.seq_embed["seq"].in_features == 3
    assert model.static_proj["static"].in_features == 2
    assert model.label_processors == {}
    assert hasattr(model, "gp") == (config["head"] != "linear")


@pytest.mark.parametrize("config", HEAD_CONFIGS)
def test_forward_outputs_and_shapes(dense_dataset, config):
    model = _model(dense_dataset, **config)
    out = model(**_batch(dense_dataset))
    expected = {"loss", "mean", "variance", "function_variance", "logit"}
    assert expected | {"y_prob", "y_true"} <= set(out)
    assert out["loss"].shape == torch.Size([])
    assert torch.isfinite(out["loss"])
    for key in ("mean", "variance", "function_variance", "y_prob"):
        assert out[key].shape == (8,)
    assert out["y_true"].shape == (8, 2)
    assert (out["variance"] > 0).all()
    torch.testing.assert_close(out["y_prob"], torch.exp(out["mean"]))
    torch.testing.assert_close(out["y_true"][:, 0], torch.arange(1.0, 9.0))


@pytest.mark.parametrize("config", HEAD_CONFIGS)
def test_gradients_reach_every_parameter(dense_dataset, config):
    model = _model(dense_dataset, **config)
    model.train()
    model(**_batch(dense_dataset))["loss"].backward()
    for name, param in model.named_parameters():
        if name == "_dummy_param":
            continue
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    grouped = model.feature_parameters() + model.head_parameters()
    named = [p for n, p in model.named_parameters() if n != "_dummy_param"]
    assert {id(p) for p in grouped} == {id(p) for p in named}


def test_gp_head_has_input_dependent_variance(dense_dataset):
    out = _model(dense_dataset, head="ppgp")(**_batch(dense_dataset))
    assert (out["function_variance"] > 0).all()
    linear = _model(dense_dataset, head="linear")(**_batch(dense_dataset))
    assert torch.all(linear["function_variance"] == 0)


def test_forward_without_labels(dense_dataset):
    model = _model(dense_dataset, head="svgp")
    batch = _batch(dense_dataset)
    unlabeled = {k: v for k, v in batch.items() if k not in ("duration", "event")}
    out = model(**unlabeled)
    assert "loss" not in out and "y_true" not in out
    torch.testing.assert_close(out["mean"], model(**batch)["mean"])


def test_without_event_key_all_samples_are_observed(dense_dataset):
    model = _model(dense_dataset, head="ppgp", event_key=None)
    out = model(**_batch(dense_dataset))
    assert torch.all(out["y_true"][:, 1] == 1)


# ------------------------------------------------------------- YAIB inputs
def test_yaib_sequence_input(yaib_dataset):
    torch.manual_seed(0)
    model = DKAFT(
        yaib_dataset, ["dynamic"], ["static"], head="ppgp", num_inducing=2, **SMALL
    )
    features = len(InHospitalSurvivalMIMIC4.DYNAMIC_FEATURES)
    # values plus the missing-value mask
    assert model.seq_embed["dynamic"].in_features == 2 * features
    batch = _batch(yaib_dataset, batch_size=4)
    _, missing, lengths = model._dense("dynamic", batch["dynamic"])
    assert lengths.tolist() == [6, 3, 6, 6]
    assert missing.shape == (4, 6, features)
    model.initialize_inducing_points(get_dataloader(yaib_dataset, batch_size=4))
    out = model(**batch)
    out["loss"].backward()
    assert out["mean"].shape == (4,)


def test_yaib_short_stay_does_not_depend_on_batch(yaib_dataset):
    torch.manual_seed(0)
    model = DKAFT(yaib_dataset, ["dynamic"], ["static"], head="linear", **SMALL)
    model.eval()
    with torch.no_grad():
        in_batch = model(**_batch(yaib_dataset, batch_size=4))["mean"][1]
        alone = list(get_dataloader(yaib_dataset, batch_size=1))[1]
        torch.testing.assert_close(in_batch, model(**alone)["mean"][0])


def test_yaib_mimic3_single_record_static():
    features = len(YAIBMortalityMIMIC3.DYNAMIC_FEATURES)
    rng = np.random.default_rng(0)
    samples = [
        {
            "patient_id": f"p{i}",
            "dynamic": {
                "time": [0.0, 1.0, 2.0],
                "values": rng.normal(size=(3, features)),
            },
            "static": {"values": [[60.0 + i, 1.0, float("nan"), 70.0]]},
            "duration": [1.0 + i],
            "event": [1.0],
        }
        for i in range(4)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        # YAIB tasks now emit lossless Records (``input_schema == {}``), so
        # declare the legacy jagged schema this test exercises directly:
        # a series of dynamic values and one single-record static row whose
        # NaN height gets a missing indicator (4 values + 4 mask entries).
        input_schema={
            "dynamic": (
                "jagged",
                {"levels": [{"ordering": "series", "values": [features]}]},
            ),
            "static": (
                "jagged",
                {
                    "levels": [
                        {
                            "ordering": "single",
                            "values": [4],
                            "impute": {"method": "zero"},
                            "missing_indicator": True,
                        }
                    ]
                },
            ),
        },
        output_schema={"duration": "tensor", "event": "tensor"},
        dataset_name="dkaft_yaib_mimic3",
    )
    model = DKAFT(dataset, ["dynamic"], ["static"], head="linear", **SMALL)
    # four values plus their missing-value mask
    assert model.static_proj["static"].in_features == 8
    batch = _batch(dataset, batch_size=4)
    static = model._static("static", batch["static"])
    assert static.shape == (4, 8)
    assert torch.all(static[:, 6] == 1)  # height is missing for everyone
    model(**batch)["loss"].backward()


def test_without_missing_indicators(yaib_dataset):
    model = DKAFT(
        yaib_dataset, ["dynamic"], [], head="linear", use_missing_indicators=False
    )
    features = len(InHospitalSurvivalMIMIC4.DYNAMIC_FEATURES)
    assert model.seq_embed["dynamic"].in_features == features


# -------------------------------------------------------------- objectives
def test_censored_loss_matches_lognormal_survival():
    mu = torch.tensor([0.5, 1.0, -0.2], dtype=torch.float64)
    var_f = torch.tensor([0.2, 0.5, 0.1], dtype=torch.float64)
    noise = torch.tensor(0.1, dtype=torch.float64)
    y = torch.tensor([1.2, 0.3, 0.4], dtype=torch.float64)
    event, kl = torch.zeros(3), torch.tensor(0.0)
    for censor_std, sd in [
        ("sum", var_f.sqrt() + noise.sqrt()),
        ("sqrt", (var_f + noise).sqrt()),
    ]:
        loss = dkaft_loss(
            mu, var_f, noise, y, event, kl, 1.0, "ppgp", 0.0, censor_std
        )
        expected = -norm.logsf(y.numpy(), loc=mu.numpy(), scale=sd.numpy()).mean()
        assert loss.item() == pytest.approx(expected, rel=1e-6)


def test_observed_losses_match_paper_equations():
    mu, var_f = torch.tensor([0.5, 1.0]), torch.tensor([0.2, 0.5])
    noise, y = torch.tensor(0.1), torch.tensor([1.2, 0.3])
    event, kl = torch.ones(2), torch.tensor(0.0)
    ppgp = dkaft_loss(mu, var_f, noise, y, event, kl, 1.0, "ppgp", 0.0)
    expected = -norm.logpdf(y, mu, (var_f + noise).sqrt()).mean()
    assert ppgp.item() == pytest.approx(expected, rel=1e-5)
    svgp = dkaft_loss(mu, var_f, noise, y, event, kl, 1.0, "svgp", 0.0)
    expected = -(norm.logpdf(y, mu, noise.sqrt()) - var_f.numpy() / 0.2).mean()
    assert svgp.item() == pytest.approx(expected, rel=1e-5)


def test_kl_term_is_scaled_by_dataset_size():
    args = (torch.zeros(2), torch.ones(2), torch.tensor(0.1), torch.zeros(2))
    base = dkaft_loss(*args, torch.ones(2), torch.tensor(0.0), 10.0)
    with_kl = dkaft_loss(*args, torch.ones(2), torch.tensor(5.0), 10.0, beta=2.0)
    assert (with_kl - base).item() == pytest.approx(1.0)


def test_objectives_give_different_losses(dense_dataset):
    batch = _batch(dense_dataset)
    losses = {
        name: _model(dense_dataset, **config)(**batch)["loss"].item()
        for name, config in {
            "svgp": {"head": "svgp"},
            "ppgp": {"head": "ppgp"},
            "sqrt": {"head": "ppgp", "censor_std": "sqrt"},
            "no_censoring": {"head": "ppgp", "event_key": None},
        }.items()
    }
    assert len({round(v, 6) for v in losses.values()}) == len(losses)


def test_invalid_loss_arguments():
    args = [torch.zeros(1)] * 5 + [torch.tensor(0.0), 1.0]
    with pytest.raises(ValueError, match="objective"):
        dkaft_loss(*args, objective="exact")
    with pytest.raises(ValueError, match="censor_std"):
        dkaft_loss(*args, censor_std="max")


# ---------------------------------------------------------------- GP layer
def test_sparse_gp_matches_exact_gp():
    torch.manual_seed(0)
    x_train = torch.randn(6, 3, dtype=torch.float64)
    x_test = torch.randn(4, 3, dtype=torch.float64)
    y, noise = torch.randn(6, dtype=torch.float64), 0.1
    layer = SparseGPLayer(x_train).double()
    k = layer.kernel(x_train, x_train).detach()
    eye = torch.eye(6, dtype=torch.float64)
    # optimal q(v) when the inducing points are the training inputs
    gain = k @ torch.linalg.inv(k + noise * eye)
    chol_inv = torch.linalg.inv(torch.linalg.cholesky(k + 1e-6 * eye))
    cov_v = chol_inv @ (k - gain @ k) @ chol_inv.T
    with torch.no_grad():
        layer.variational_mean.copy_(chol_inv @ gain @ y)
        layer.variational_chol.copy_(torch.linalg.cholesky(cov_v + 1e-9 * eye))
    k_star = layer.kernel(x_train, x_test).detach()
    inv = torch.linalg.inv(k + noise * eye)
    exact_mean = k_star.T @ inv @ y
    exact_var = layer.outputscale - (k_star * (inv @ k_star)).sum(0)
    mean, var = layer(x_test)
    torch.testing.assert_close(mean, exact_mean, atol=1e-4, rtol=0)
    torch.testing.assert_close(var, exact_var.detach(), atol=1e-4, rtol=0)


def test_sparse_gp_prior_and_kl():
    torch.manual_seed(0)
    layer = SparseGPLayer(torch.randn(5, 2))
    assert layer.kl_divergence().item() == pytest.approx(0.0, abs=1e-6)
    mean, var = layer(torch.randn(3, 2))
    torch.testing.assert_close(mean, torch.zeros(3))
    assert (var > 0).all() and (var <= layer.outputscale + 1e-6).all()
    # far from the inducing points the variance returns to the prior
    _, far = layer(torch.full((1, 2), 100.0))
    assert far.item() == pytest.approx(layer.outputscale.item(), rel=1e-4)
    with torch.no_grad():
        layer.variational_mean.fill_(1.0)
    assert layer.kl_divergence().item() == pytest.approx(2.5, rel=1e-5)


# --------------------------------------------------------- inducing points
def test_initialize_inducing_points(dense_dataset):
    torch.manual_seed(0)
    model = DKAFT(dense_dataset, ["seq"], ["static"], num_inducing=8, **SMALL)
    with pytest.raises(RuntimeError, match="initialize_inducing_points"):
        model(**_batch(dense_dataset))
    loader = get_dataloader(dense_dataset, batch_size=4, shuffle=False)
    model.initialize_inducing_points(loader, num_train=100)
    assert model.num_train.item() == 100
    model.eval()
    with torch.no_grad():
        encoded = model.encode(**_batch(dense_dataset))
    inducing = model.gp.inducing_points.detach()
    # every inducing point is one patient's representation, none repeated
    matches = torch.cdist(inducing, encoded) < 1e-5
    assert matches.any(1).all() and (matches.sum(0) == 1).all()


def test_too_few_samples_for_inducing_points(dense_dataset):
    model = DKAFT(dense_dataset, ["seq"], ["static"], num_inducing=20, **SMALL)
    with pytest.raises(ValueError, match="num_inducing"):
        model.initialize_inducing_points(get_dataloader(dense_dataset, batch_size=8))


# -------------------------------------------------- predictive distribution
def test_predict_distribution_gp_is_deterministic(dense_dataset):
    model = _model(dense_dataset, head="ppgp")
    batch = _batch(dense_dataset)
    mean, var = model.predict_distribution(**batch)
    torch.testing.assert_close(mean, model(**batch)["mean"])
    torch.testing.assert_close(var, model.predict_distribution(**batch)[1])


def test_mc_dropout_variance_and_seed(dense_dataset):
    model = _model(dense_dataset, head="linear", mc_dropout=0.2)
    batch = _batch(dense_dataset)
    torch.manual_seed(1)
    mean_1, var_1 = model.predict_distribution(mc_samples=10, **batch)
    torch.manual_seed(1)
    mean_2, var_2 = model.predict_distribution(mc_samples=10, **batch)
    torch.testing.assert_close(mean_1, mean_2)
    torch.testing.assert_close(var_1, var_2)
    assert (var_1 > model.noise_variance()).all()
    # the train/eval mode is restored, including the dropout layers
    model.eval()
    model.predict_distribution(mc_samples=2, **batch)
    assert not any(m.training for m in model.modules())


def test_survival_function(dense_dataset):
    model = _model(dense_dataset, head="svgp")
    times = torch.tensor([0.5, 2.0, 8.0])
    surv = model.survival_function(times, **_batch(dense_dataset))
    assert surv.shape == (8, 3)
    assert ((surv >= 0) & (surv <= 1)).all()
    assert (surv[:, 1:] <= surv[:, :-1]).all()


# --------------------------------------------------------------------- DML
def test_snr_distance():
    torch.manual_seed(0)
    emb = torch.randn(4, 6)
    dist = snr_distance(emb, emb)
    assert dist.shape == (4, 4)
    torch.testing.assert_close(torch.diagonal(dist), torch.zeros(4))
    # scale invariant (embeddings are L2-normalized)
    torch.testing.assert_close(snr_distance(3 * emb, emb), dist)


def test_semihard_triplets():
    dist = torch.tensor([[0.0, 0.1, 0.25], [0.1, 0.0, 0.2], [0.25, 0.2, 0.0]])
    labels = torch.tensor([0, 0, 1])
    anchor, positive, negative = semihard_triplets(dist, labels, margin=0.2)
    # (0, 1, 2): gap 0.15 is semihard; (1, 0, 2): gap 0.1 is semihard
    assert sorted(zip(anchor.tolist(), positive.tolist(), negative.tolist())) == [
        (0, 1, 2),
        (1, 0, 2),
    ]
    assert semihard_triplets(dist, labels, margin=0.05)[0].numel() == 0


def test_mean_average_precision_at_r():
    emb = torch.tensor([[0.0], [0.1], [5.0], [5.1]])
    assert mean_average_precision_at_r(emb, torch.tensor([0, 0, 1, 1])) == 1.0
    # every sample's nearest neighbour has the other label: AP@R = 0
    emb = torch.tensor([[0.0], [1.0], [3.0], [4.0]])
    assert mean_average_precision_at_r(emb, torch.tensor([0, 1, 1, 0])) == 0.0
    assert np.isnan(mean_average_precision_at_r(emb, torch.tensor([0, 1, 2, 3])))


def test_pretrain_encoder_updates_only_the_encoder(dense_dataset):
    model = DKAFT(dense_dataset, ["seq"], ["static"], num_inducing=4, **SMALL)
    loader = get_dataloader(dense_dataset, batch_size=8, shuffle=False)
    encoder = [p.detach().clone() for p in model.feature_parameters()]
    head = [p.detach().clone() for p in model.head_parameters()]
    torch.manual_seed(0)
    history = model.pretrain_encoder(
        loader, loader, n_bins=2, margin=1.0, lr=1e-2, epochs=2, restore_best=False
    )
    assert len(history) == 2 and all(0.0 <= s <= 1.0 for s in history)
    changed = [
        not torch.equal(a, b) for a, b in zip(encoder, model.feature_parameters())
    ]
    assert any(changed)
    for before, after in zip(head, model.head_parameters()):
        assert torch.equal(before, after)


def test_pretrain_encoder_skips_censored_samples(dense_dataset):
    model = DKAFT(dense_dataset, ["seq"], ["static"], num_inducing=4, **SMALL)
    batch = _batch(dense_dataset)
    edges = model._bin_edges([batch], n_bins=2)
    emb, labels = model._dml_batch(batch, edges)
    observed = int(model.observed_mask(batch).sum())
    assert observed < 8
    assert emb.shape[0] == labels.shape[0] == observed
    with pytest.raises(ValueError, match="n_bins"):
        model.pretrain_encoder([batch], n_bins=1)


# ------------------------------------------------------------ persistence
def test_state_dict_round_trip(dense_dataset, tmp_path):
    model = _model(dense_dataset, head="ppgp")
    path = tmp_path / "dkaft.pt"
    torch.save(model.state_dict(), path)
    torch.manual_seed(123)
    fresh = DKAFT(dense_dataset, ["seq"], ["static"], head="ppgp", num_inducing=4,
                  **SMALL)
    fresh.load_state_dict(torch.load(path))
    batch = _batch(dense_dataset)
    model.eval()
    fresh.eval()
    torch.testing.assert_close(fresh(**batch)["mean"], model(**batch)["mean"])


# ------------------------------------------------------------- validation
@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"head": "exact"}, "head"),
        ({"censor_std": "max"}, "censor_std"),
        ({"mc_dropout": 1.0}, "mc_dropout"),
        ({"head": "ppgp", "mc_dropout": 0.2}, "mc_dropout"),
        ({"num_inducing": 0}, "num_inducing"),
        ({"seq_keys": ["missing"]}, "input_schema"),
        ({"duration_key": "missing"}, "output_schema"),
        ({"seq_keys": [], "static_keys": []}, "at least one"),
    ],
)
def test_invalid_configuration(dense_dataset, kwargs, message):
    config = {"seq_keys": ["seq"], "static_keys": ["static"], **kwargs}
    with pytest.raises(ValueError, match=message):
        DKAFT(dense_dataset, **config)
