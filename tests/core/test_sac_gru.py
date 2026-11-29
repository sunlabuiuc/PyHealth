import torch
from pyhealth.models.sac_gru import SACGRU


def test_model_initialization():

    model = SACGRU()

    assert model is not None
    assert model.device == torch.device("cpu")


def test_forward():

    model = SACGRU()
    state = torch.randn(8, 48, 2)
    output = model(state=state)
    assert "action_mean" in output
    assert "action_std" in output
    assert "action_log_std" in output

    assert output["action_mean"].shape == (8, 1)
    assert output["action_std"].shape == (8, 1)


def test_select_action():

    model = SACGRU()
    state = torch.randn(8, 48, 2)
    action = model.select_action(state, deterministic=True)

    assert action.shape == (8, 1)

    assert torch.all(action >= -1)
    assert torch.all(action <= 1)


def test_train_eval_mode():

    model = SACGRU()
    model.train()
    assert model.training

    model.eval()
    assert not model.training
