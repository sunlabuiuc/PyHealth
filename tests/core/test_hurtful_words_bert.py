"""Fast, offline tests of the Hurtful Words BERT classifier."""

import io
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import HurtfulWordsBERT


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=3, num_hidden_layers=4, pad_token_id=0
        )
        self.embedding = nn.Embedding(8, 3)

    def forward(self, input_ids, attention_mask, **kwargs):
        states = self.embedding(input_ids) * attention_mask.unsqueeze(-1)
        return SimpleNamespace(
            hidden_states=tuple(states + offset for offset in range(5))
        )


@pytest.fixture(scope="module")
def dataset():
    return create_sample_dataset(
        [
            {
                "patient_id": "p1",
                "input_ids": [[2, 4, 3], [2, 3]],
                "acuity": [50.0, 5.0, 3.0, 2.0],
                "label": 0,
            },
            {
                "patient_id": "p2",
                "input_ids": [[2, 5, 6, 3]],
                "acuity": [60.0, 8.0, 6.0, 4.0],
                "label": 1,
            },
        ],
        {"input_ids": "raw", "acuity": "tensor"},
        {"label": "binary"},
    )


@pytest.fixture(autouse=True, scope="module")
def one_torch_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize(
    "hidden,depth,dropout", [(4, 1, 0.0), (6, 2, 0.2), (8, 3, 0.4)]
)
def test_forward_shapes_and_head_settings(dataset, hidden, depth, dropout):
    model = HurtfulWordsBERT(
        dataset,
        hidden_dim=hidden,
        num_layers=depth,
        dropout=dropout,
        encoder=TinyEncoder(),
        encoder_batch_size=2,
    )
    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    output = model(**batch)
    assert (
        output["y_prob"].shape
        == output["y_true"].shape
        == output["logit"].shape
        == (2, 1)
    )
    assert output["loss"].ndim == 0
    assert output["y_true"].flatten().tolist() == [0, 1]
    assert model.head[0].in_features == 4 * model.encoder.config.hidden_size + 4
    assert model.head[0].out_features == hidden
    assert [layer.p for layer in model.head if isinstance(layer, nn.Dropout)] == [
        dropout
    ] * depth


def test_equation_one_and_repeated_chunk_labels(dataset):
    class FixedHead(nn.Module):
        weight = nn.Parameter(torch.zeros(1))

        def forward(self, inputs):
            return torch.logit(inputs.new_tensor([[0.2], [0.8], [0.3]]))

    batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
    model = HurtfulWordsBERT(dataset, encoder=TinyEncoder(), c=2).eval()
    model.head = nn.Sequential(FixedHead())
    result = model(**batch)
    # Two chunks at c=2 give equal weight to max and mean. A single chunk is unchanged.
    torch.testing.assert_close(result["y_prob"], torch.tensor([[0.65], [0.3]]))
    expected = nn.functional.binary_cross_entropy(
        torch.tensor([0.2, 0.8, 0.3]), torch.tensor([0.0, 0.0, 1.0])
    )
    torch.testing.assert_close(result["loss"], expected)
    batch.pop("label")
    assert set(model(**batch)) == {"y_prob", "logit"}


def test_frozen_encoder_has_no_gradients_and_checkpoint_round_trips(dataset):
    model = HurtfulWordsBERT(dataset, hidden_dim=8, encoder=TinyEncoder())
    model.train()
    assert model.head.training and not model.encoder.training
    batch = next(iter(get_dataloader(dataset, batch_size=1, shuffle=False)))
    model(**batch)["loss"].backward()
    assert all(
        not parameter.requires_grad and parameter.grad is None
        for parameter in model.encoder.parameters()
    )
    assert all(parameter.grad is not None for parameter in model.head.parameters())
    state = io.BytesIO()
    torch.save(model.state_dict(), state)
    state.seek(0)
    clone = HurtfulWordsBERT(dataset, hidden_dim=8, encoder=TinyEncoder()).eval()
    clone.load_state_dict(torch.load(state, weights_only=True))
    with torch.no_grad():
        torch.testing.assert_close(
            clone(**batch)["y_prob"], model.eval()(**batch)["y_prob"]
        )


@pytest.mark.parametrize("kwargs", [{"dropout": 1}, {"c": 0}, {"num_layers": 0}])
def test_invalid_configuration(dataset, kwargs):
    with pytest.raises(ValueError):
        HurtfulWordsBERT(dataset, encoder=TinyEncoder(), **kwargs)
