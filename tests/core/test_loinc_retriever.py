import pytest
import torch

from pyhealth.models.loinc_retriever import LOINCRetriever


def test_cosine_ranking_and_stable_ties():
    model = LOINCRetriever(torch.tensor([[2.0, 0.0], [0.0, 3.0], [1.0, 0.0]]))
    result = model(source_embedding=torch.tensor([[2.0, 0.0], [0.0, 5.0]]))
    torch.testing.assert_close(
        result["cosine_similarity"], torch.tensor([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    )
    assert result["ranking"].tolist() == [[0, 2, 1], [1, 0, 2]]
    assert result["logit"].shape == (2, 3)
    torch.testing.assert_close(result["y_prob"].sum(dim=1), torch.ones(2))
    assert "loss" not in result
    assert "candidate_embeddings" in model.state_dict()


def test_supervised_loss_has_source_gradients():
    model = LOINCRetriever(torch.eye(2), temperature=0.5)
    source = torch.tensor([[1.0, 1.0]], requires_grad=True)
    label = torch.tensor([1])
    result = model.forward_from_embedding(source, label)
    assert result["y_true"].tolist() == [1]
    assert result["loss"].item() == pytest.approx(0.693147)
    result["loss"].backward()
    assert torch.isfinite(source.grad).all()
    assert source.grad.abs().sum() > 0


@pytest.mark.parametrize("temperature", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="temperature"):
        LOINCRetriever(torch.eye(2), temperature=temperature)


def test_rejects_invalid_embeddings_and_labels():
    with pytest.raises(ValueError, match="nonzero"):
        LOINCRetriever(torch.zeros(2, 2))
    model = LOINCRetriever(torch.eye(2))
    with pytest.raises(ValueError, match="dimensions"):
        model(torch.ones(1, 3))
    with pytest.raises(ValueError, match="finite"):
        model(torch.tensor([[float("nan"), 1.0]]))
    with pytest.raises(ValueError, match="torch.long"):
        model(torch.ones(1, 2), torch.tensor([1.0]))
    with pytest.raises(ValueError, match="catalog"):
        model(torch.ones(1, 2), torch.tensor([2]))
