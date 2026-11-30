"""Small synthetic fixtures for the CaMCheX models."""

import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CaMCheXMultiView, CaMCheXSingleView
from pyhealth.models.camchex import pad_study_images


@pytest.fixture(scope="module", autouse=True)
def single_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(scope="module")
def fixture():
    dataset = create_sample_dataset(
        samples=[
            {"patient_id": "p0", "images": [0], "views": [1, 2], "labels": ["a"]},
            {"patient_id": "p1", "images": [0], "views": [2], "labels": ["b"]},
        ],
        input_schema={"images": "tensor", "views": "tensor"},
        output_schema={"labels": ("multilabel", {"labels": ["a", "b"]})},
    )
    batch = next(iter(get_dataloader(dataset, batch_size=2)))
    gen = torch.Generator().manual_seed(598)
    batch["images"] = [
        (torch.rand(n, 1, 16, 16, generator=gen), torch.zeros(n), "image")
        for n in (2, 1)
    ]
    return dataset, batch


def test_padding_and_output(fixture):
    dataset, batch = fixture
    model = CaMCheXMultiView(dataset, backbone="tiny_cnn", embed_dim=16).eval()
    padded, mask = pad_study_images(batch["images"])
    assert padded.shape == (2, 2, 1, 16, 16)
    assert mask.tolist() == [[True, True], [True, False]]
    with torch.no_grad():
        result = model(**batch)
        alone = model(images=[batch["images"][1]], views=batch["views"][1:2, :1])
    assert set(result) == {"logit", "loss", "y_prob", "y_true"}
    assert result["y_prob"].shape == (2, 2)
    assert result["loss"].ndim == 0 and torch.isfinite(result["loss"])
    assert set(alone) == {"logit", "y_prob"}
    torch.testing.assert_close(result["y_prob"][1:], alone["y_prob"])


def test_gradients_and_view_specific_encoding(fixture):
    dataset, batch = fixture
    torch.manual_seed(12)
    model = CaMCheXMultiView(dataset, backbone="tiny_cnn", embed_dim=16)
    model(**batch)["loss"].backward()
    assert model.frontal_encoder is not model.lateral_encoder
    for layer in (
        model.frontal_encoder.features[0],
        model.lateral_encoder.features[0],
        model.head,
    ):
        assert layer.weight.grad is not None
        assert torch.count_nonzero(layer.weight.grad) > 0
    model.eval()
    swapped = batch["views"].clone()
    swapped[0] = swapped[0].flip(0)
    with torch.no_grad():
        normal = model(**batch)["y_prob"][0]
        changed = model(**(batch | {"views": swapped}))["y_prob"][0]
    assert not torch.allclose(normal, changed)


def test_dropout_preserves_real_view_and_is_disabled_for_evaluation(fixture):
    dataset, batch = fixture
    model = CaMCheXMultiView(
        dataset,
        backbone="tiny_cnn",
        embed_dim=16,
        view_dropout=0.99,
        shared_encoder=True,
    )
    assert model.frontal_encoder is model.lateral_encoder
    mask = torch.tensor([[True, False, False], [True, True, False], [True, True, True]])
    for _ in range(12):
        kept = model.drop_views(mask)
        assert torch.all(kept.any(dim=1))
        assert not (kept & ~mask).any()
    model.eval()
    with torch.no_grad():
        with_dropout = model(**batch)["y_prob"]
        model.view_dropout = 0.0
        without_dropout = model(**batch)["y_prob"]
    torch.testing.assert_close(with_dropout, without_dropout)
    assert torch.equal(model.drop_views(mask), mask)


def test_invalid_view_codes_are_rejected(fixture):
    dataset, batch = fixture
    model = CaMCheXMultiView(dataset, backbone="tiny_cnn", embed_dim=16)
    for views in (
        torch.tensor([[1, 2], [2, 3]]),
        torch.tensor([[1, 3], [2, 0]]),
        batch["views"][:, :1],
    ):
        with pytest.raises(ValueError, match="view code"):
            model(**(batch | {"views": views}))
    with pytest.raises(ValueError, match="view_dropout"):
        CaMCheXMultiView(dataset, backbone="tiny_cnn", view_dropout=1.0)


def test_single_view_ignores_additional_images(fixture):
    dataset, batch = fixture
    model = CaMCheXSingleView(dataset, backbone="tiny_cnn").eval()
    first_only = [
        (images[:1], times[:1], tag) for images, times, tag in batch["images"]
    ]
    with torch.no_grad():
        torch.testing.assert_close(
            model(**batch)["y_prob"], model(images=first_only)["y_prob"]
        )
