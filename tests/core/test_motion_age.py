"""Tests for MotionAgeRiskModel."""

from pathlib import Path
from typing import TypedDict, cast

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.testing import assert_close

from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.models import MotionAgeRiskModel
from pyhealth.tasks import NHANES60MonthMortality

_POS_WEIGHT = 2.0


class _WearableBatch(TypedDict):
    patient_id: list[str]
    intensity: torch.Tensor
    hour: torch.Tensor
    day: torch.Tensor
    wear_mask: torch.Tensor
    static_numeric: torch.Tensor
    mortality_60m: torch.Tensor


@pytest.fixture
def wearable_samples() -> SampleDataset:
    task = NHANES60MonthMortality(seq_len=3, features="age", pos_weight=_POS_WEIGHT)
    return create_sample_dataset(
        [
            {
                "patient_id": "a",
                "intensity": [1.0, 30.0, 3.0],
                "hour": [1, 2, 3],
                "day": [0, 1, 1],
                "wear_mask": [True, False, True],
                "static_numeric": [65.0],
                "mortality_60m": 1,
            },
            {
                "patient_id": "b",
                "intensity": [2.0, 4.0, 6.0],
                "hour": [2, 3, 4],
                "day": [2, 2, 2],
                "wear_mask": [False, False, False],
                "static_numeric": [40.0],
                "mortality_60m": 0,
            },
        ],
        task.input_schema,
        task.output_schema,
    )


@pytest.fixture
def wearable_batch(wearable_samples: SampleDataset) -> _WearableBatch:
    loader = get_dataloader(wearable_samples, batch_size=2)
    return cast(_WearableBatch, next(iter(loader)))


def test_tensor_contract_and_wear_only_pooling(
    wearable_samples: SampleDataset,
    wearable_batch: _WearableBatch,
) -> None:
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(42)
        model = MotionAgeRiskModel(wearable_samples, hidden_size=4, dropout=0.0)

    out: dict[str, torch.Tensor] = model(**wearable_batch)
    assert out["logit"].shape == out["y_true"].shape == out["y_prob"].shape == (2, 1)

    targets = wearable_batch["mortality_60m"].reshape(-1, 1)
    assert_close(out["y_true"], targets)

    hour: torch.Tensor = model.hour_embedding(wearable_batch["hour"])
    day: torch.Tensor = model.day_embedding(wearable_batch["day"])

    intensity = wearable_batch["intensity"].unsqueeze(-1)
    features = torch.cat([intensity, hour, day], dim=-1)

    encoded: tuple[torch.Tensor, torch.Tensor] = model.encoder(features)
    states, _ = encoded
    pooled = torch.stack(
        [(states[0, 0] + states[0, 2]) / 2, torch.zeros_like(states[1, 0])]
    )
    expected: torch.Tensor = model.head(pooled)
    assert_close(out["logit"], expected)
    assert_close(out["y_prob"], expected.sigmoid())
    assert_close(
        out["loss"],
        binary_cross_entropy_with_logits(
            expected,
            targets,
            pos_weight=torch.tensor(_POS_WEIGHT),
            reduction="mean",
        ),
    )

    out["loss"].backward()
    for gradient in (
        model.encoder.get_parameter("weight_ih_l0").grad,
        model.hour_embedding.weight.grad,
    ):
        assert gradient is not None
        assert torch.isfinite(gradient).all()
        assert (gradient != 0).any()


def test_checkpoint_round_trip_for_unlabeled_inference(
    wearable_samples: SampleDataset,
    wearable_batch: _WearableBatch,
    tmp_path: Path,
) -> None:
    model = MotionAgeRiskModel(wearable_samples, hidden_size=5).eval()
    restored = MotionAgeRiskModel(wearable_samples, hidden_size=5).eval()
    batch = {
        key: value for key, value in wearable_batch.items() if key != "mortality_60m"
    }

    path = tmp_path / "model.pt"
    torch.save(model.state_dict(), path)
    restored.load_state_dict(torch.load(path, weights_only=True))

    with torch.inference_mode():
        expected: dict[str, torch.Tensor] = model(**batch)
        actual: dict[str, torch.Tensor] = restored(**batch)
        assert set(expected) == {"logit", "y_prob"}
        assert_close(actual, expected)
