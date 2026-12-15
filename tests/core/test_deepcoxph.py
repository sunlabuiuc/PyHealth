"""Unit tests for DeepCoxPH and PyHealth Trainer integration.

Contributor: Shujie Chen, Sheng Cheng
"""

import math

import numpy as np
import pytest
import torch

from pyhealth.models import DeepCoxPH
from pyhealth.models.deepcoxph import cox_partial_llk_loss


def test_forward_and_gradients() -> None:
    """Forward returns documented keys and trainable parameters get gradients."""
    torch.manual_seed(2026)
    model = DeepCoxPH(None, input_dim=3, hidden_layers=(4,), dropout=0.0)
    x = torch.randn(5, 3)
    out = model(
        features=x,
        time=torch.arange(1.0, 6.0),
        event=torch.ones(5),
    )

    assert set(out) == {"log_risk", "risk_score", "y_prob", "loss", "y_true"}
    assert out["log_risk"].shape == (5,)
    assert out["risk_score"].shape == (5,)
    assert out["y_prob"].shape == (5,)
    assert out["y_true"].shape == (5, 2)
    assert out["loss"].ndim == 0

    out["loss"].backward()
    for name, param in model.named_parameters():
        if param.requires_grad and param.numel() > 0:
            assert param.grad is not None, f"Missing gradient: {name}"
            assert torch.isfinite(param.grad).all()


def test_breslow_ties_exact_and_permutation_invariant() -> None:
    """Vectorized Breslow tie loss matches closed form and is permutation-invariant."""
    risk = torch.tensor([2.0, 3.0, 4.0]).log().requires_grad_()
    t = torch.tensor([100.0, 100.0, 200.0])
    d = torch.ones(3)

    expected = -(math.log(2 / 9) + math.log(3 / 9)) / 3
    loss = cox_partial_llk_loss(risk, t, d)
    torch.testing.assert_close(loss, torch.tensor(expected))

    perm = torch.tensor([1, 2, 0])
    torch.testing.assert_close(
        loss, cox_partial_llk_loss(risk[perm], t[perm], d[perm])
    )

    loss.backward()
    assert torch.isfinite(risk.grad).all()


def test_censored_patient_in_risk_set() -> None:
    """Right-censored subjects at time t remain in the risk set at time t."""
    risk = torch.zeros(3)
    t = torch.tensor([1.0, 1.0, 2.0])
    d = torch.tensor([1.0, 0.0, 1.0])
    torch.testing.assert_close(
        cox_partial_llk_loss(risk, t, d), torch.tensor(math.log(3) / 2)
    )


def test_no_events_zero_loss_and_gradients() -> None:
    """All-censored batches produce finite zero loss and zero gradients."""
    risk = torch.zeros(3, requires_grad=True)
    loss = cox_partial_llk_loss(risk, torch.arange(1.0, 4.0), torch.zeros(3))
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(risk.grad, torch.zeros(3))


def test_breslow_hazard_and_step_prediction() -> None:
    """Breslow cumulative hazard and step-function survival match closed form."""
    model = DeepCoxPH(None, input_dim=1, hidden_layers=(), dropout=0.0)
    with torch.no_grad():
        model.net[0].weight.zero_()

    x = torch.zeros(3, 1)
    t = torch.tensor([1.0, 1.0, 3.0])
    d = torch.tensor([1.0, 1.0, 1.0])

    bt, bh = model.fit_baseline_hazard(x, t, d)
    np.testing.assert_allclose(bt, [1.0, 3.0])
    np.testing.assert_allclose(bh, [2 / 3, 5 / 3])

    pred = model.predict_survival(x, [0.0, 1.0, 2.0, 3.0])
    expected = np.tile(np.exp(-np.array([0.0, 2 / 3, 2 / 3, 5 / 3])), (3, 1))
    np.testing.assert_allclose(pred, expected)
    assert np.all(np.diff(pred, axis=1) <= 0)


def test_invalid_inputs_rejected() -> None:
    """Invalid dimensions, dropout, or survival targets raise ValueError."""
    with pytest.raises(ValueError):
        DeepCoxPH(None, input_dim=0)
    with pytest.raises(ValueError):
        DeepCoxPH(None, input_dim=3, dropout=1.0)

    model = DeepCoxPH(None, input_dim=2)
    with pytest.raises(RuntimeError, match="Baseline hazard not fitted"):
        model.predict_survival(torch.zeros(2, 2), [1.0, 2.0])
    with pytest.raises(ValueError):
        model(torch.zeros(2, 2), time=[0.0, 1.0], event=[1, 0])


def test_sample_dataset_and_trainer_integration() -> None:
    """Drive DeepCoxPH end-to-end through SampleDataset and PyHealth Trainer."""
    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.trainer import Trainer

    samples = [
        {
            "patient_id": f"patient-{i}",
            "features": [0.1 * i, -0.2 * i, 0.3],
            "time": 10.0 + 5.0 * i,
            "event": i % 2,
        }
        for i in range(6)
    ]
    dataset = create_sample_dataset(
        samples,
        input_schema={"features": "raw"},
        output_schema={"time": "raw", "event": "raw"},
    )
    model = DeepCoxPH(dataset, input_dim=3, hidden_layers=(8,), dropout=0.0)
    assert model.label_processors == {}
    assert model.mode is None

    loader = get_dataloader(dataset, batch_size=6, shuffle=False)
    trainer = Trainer(model, device="cpu", enable_logging=False)
    trainer.train(train_dataloader=loader, val_dataloader=loader, epochs=2)

    scores = trainer.evaluate(loader)
    assert set(scores) == {"loss"}
    assert math.isfinite(scores["loss"])

    model.fit_baseline_hazard(loader)
    surv = model.predict_survival(torch.zeros(2, 3), [12.0, 25.0])
    assert surv.shape == (2, 2)
    assert np.all((surv >= 0.0) & (surv <= 1.0))