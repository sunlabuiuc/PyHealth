import math
import numpy as np
import torch
from deepcoxph import DeepCoxPH, cox_partial_llk_loss, fit_breslow_hazard, predict_survival
from deepcoxph.training import train_dcph
from deepcoxph.censoring import simulate_additional_censoring


def test_forward_and_gradients():
    torch.manual_seed(2026)
    model = DeepCoxPH(3, (4,), 0.0)
    x = torch.randn(5, 3)
    risk = model(x)
    assert risk.shape == (5,)
    loss = cox_partial_llk_loss(risk, torch.arange(1., 6.), torch.ones(5))
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_breslow_ties():
    risk = torch.tensor([2., 3., 4.]).log().requires_grad_()
    t = torch.tensor([100., 100., 200.])
    d = torch.ones(3)
    expected = -(math.log(2/9) + math.log(3/9))/3
    loss = cox_partial_llk_loss(risk, t, d)
    torch.testing.assert_close(loss, torch.tensor(expected))
    perm = torch.tensor([1, 2, 0])
    torch.testing.assert_close(loss, cox_partial_llk_loss(risk[perm], t[perm], d[perm]))
    loss.backward()
    assert torch.isfinite(risk.grad).all()


def test_censored_patient_in_risk_set():
    risk = torch.zeros(3)
    t = torch.tensor([1., 1., 2.])
    d = torch.tensor([1., 0., 1.])
    torch.testing.assert_close(cox_partial_llk_loss(risk, t, d), torch.tensor(math.log(3)/2))


def test_no_events():
    risk = torch.zeros(3, requires_grad=True)
    loss = cox_partial_llk_loss(risk, torch.arange(3.), torch.zeros(3))
    assert loss.item() == 0
    loss.backward()
    assert torch.equal(risk.grad, torch.zeros(3))


def test_hazard_and_step_prediction():
    model = DeepCoxPH(1, (), 0.)
    with torch.no_grad():
        model.net[0].weight.zero_()
    x = torch.zeros(3, 1)
    t = torch.tensor([1., 1., 3.])
    d = torch.tensor([1., 1., 1.])
    bt, bh = fit_breslow_hazard(model, x, t, d)
    np.testing.assert_allclose(bt, [1, 3])
    np.testing.assert_allclose(bh, [2/3, 5/3])
    pred = predict_survival(model, x, [0, 1, 2, 3], bt, bh)
    np.testing.assert_allclose(pred, np.tile(np.exp(-np.array([0, 2/3, 2/3, 5/3])), (3, 1)))
    assert np.all(np.diff(pred, axis=1) <= 0)


def test_training_and_reload(tmp_path):
    torch.manual_seed(2026)
    x = torch.randn(8, 2)
    t = torch.arange(1., 9.)
    d = torch.ones(8)
    model, history = train_dcph(x[:5], t[:5], d[:5], x[5:], t[5:], d[5:], hidden_layers=(4,), max_epochs=3, verbose=False)
    assert 1 <= history['best_epoch'] <= 3
    path = tmp_path / 'model.pt'
    torch.save(model.state_dict(), path)
    restored = DeepCoxPH(2, (4,))
    restored.load_state_dict(torch.load(path, weights_only=True))
    restored.eval()
    torch.testing.assert_close(model(x), restored(x))


def test_censoring_reproducible():
    t = torch.arange(1., 101.)
    d = torch.ones(100)
    a, b = simulate_additional_censoring(t, d, .5)
    c, e = simulate_additional_censoring(t, d, .5)
    assert torch.equal(a, c) and torch.equal(b, e)
    assert torch.all(a <= t) and torch.all(b <= d)
    assert abs(float(1-b.mean())-.5) <= .02
