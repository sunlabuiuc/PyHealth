import pytest
import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import SAMIL


@pytest.fixture
def model():
    dataset = create_sample_dataset(
        [{"patient_id": "1", "severity": 0}],
        input_schema={},
        output_schema={"severity": ("multiclass", {"labels": 3})},
    )
    return SAMIL(dataset, channels=(2, 2, 3, 4), embedding_dim=8, attention_dim=4)


def test_samil_masks_padding_and_backpropagates(model):
    pixels = torch.rand(2, 3, 3, 112, 112)
    pixels[1, 1:] = torch.nan
    mask = torch.tensor([[True, True, True], [True, False, False]])
    scores = torch.tensor([[0.9, 0.1, 0.2], [0.5, -1, -1]])
    out = model(image_bag=(pixels, mask, scores), severity=torch.tensor([0, 2]))
    assert out["logit"].shape == (2, 3)
    torch.testing.assert_close(out["attention"].sum(dim=1), torch.ones(2))
    assert (out["attention"][~mask] == 0).all()
    assert torch.isfinite(out["loss"])
    assert out["attention_loss"] > 0
    out["loss"].backward()
    assert model.attention_V[0].weight.grad is not None
    assert torch.isfinite(model.classifier[0].weight.grad).all()


def test_samil_inference_is_permutation_invariant(model):
    images = torch.rand(1, 3, 3, 112, 112)
    mask = torch.ones(1, 3, dtype=torch.bool)
    missing_scores = torch.full((1, 3), -1.0)
    order = [2, 0, 1]
    model.eval()
    with torch.no_grad():
        original = model(image_bag=(images, mask, missing_scores))
        permutation = model(
            image_bag=(images[:, order], mask[:, order], missing_scores[:, order])
        )
    torch.testing.assert_close(original["logit"], permutation["logit"])
    torch.testing.assert_close(
        original["attention"][:, order], permutation["attention"]
    )


def test_samil_rejects_missing_training_scores_and_empty_bag(model):
    images = torch.zeros(1, 1, 3, 112, 112)
    missing = torch.full((1, 1), -1.0)
    with pytest.raises(ValueError, match="view score"):
        model(image_bag=(images, missing < 0, missing), severity=torch.tensor([1]))
    with pytest.raises(ValueError, match="at least one"):
        model(image_bag=(images, missing > 0, missing))


def test_samil_loads_moco_backbone_only(model):
    initial_classifier = model.classifier[0].weight.clone()
    source = {
        f"module.encoder_q.{name}": torch.ones_like(value)
        for name, value in model.state_dict().items()
    }
    model.load_reference_weights(source, pretraining=True)
    torch.testing.assert_close(model.classifier[0].weight, initial_classifier)
    assert (model.attention_V[0].weight == 1).all()
    with pytest.raises(ValueError, match="Missing"):
        model.load_reference_weights({}, pretraining=True)


def test_samil_loads_full_reference_weights_and_rejects_wrong_shape(model):
    source = {
        f"module.{name}": torch.ones_like(value)
        for name, value in model.state_dict().items()
        if name != "_dummy_param"
    }
    model.load_reference_weights(source)
    torch.testing.assert_close(
        model.classifier[0].weight, source["module.classifier.0.weight"]
    )
    source["module.classifier.0.weight"] = torch.zeros(1, 1)
    with pytest.raises(ValueError, match=r"Shape mismatch:.*classifier\.0\.weight"):
        model.load_reference_weights(source)


def test_samil_combines_view_and_diagnosis_attentions(model) -> None:
    images = torch.rand(1, 2, 3, 112, 112)
    mask = torch.ones(1, 2, dtype=torch.bool)
    scores = torch.tensor([[0.9, 0.1]])
    model.eval()
    with torch.inference_mode():
        frame = model.feature_extractor_part2(
            model.feature_extractor_part1(images[0]).flatten(1)
        )
        diagnostic = model.feature_extractor_part3(frame)
        attention = model.attention_V(frame).flatten().softmax(0) * model.attention_U(
            diagnostic
        ).flatten().softmax(0)
        expected = attention / attention.sum()
        reference_logits = model.classifier(expected @ diagnostic)
        result = model(image_bag=(images, mask, scores), severity=torch.tensor([0]))
        changed = model(image_bag=(images, mask, scores.flip(1)))
    torch.testing.assert_close(result["attention"][0], expected)
    torch.testing.assert_close(result["logit"][0], reference_logits)
    torch.testing.assert_close(result["y_prob"], changed["y_prob"])
    assert "attention_loss" not in result
