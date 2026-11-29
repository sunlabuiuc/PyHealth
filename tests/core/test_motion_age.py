"""Tests for MotionAgeRiskModel."""

from pathlib import Path
from typing import Literal, TypedDict, cast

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
    mortality_60m: torch.Tensor


@pytest.fixture
def wearable_samples() -> SampleDataset:
    task = NHANES60MonthMortality(seq_len=3, pos_weight=_POS_WEIGHT)
    return create_sample_dataset(
        [
            {
                "patient_id": "a",
                "intensity": [1.0, 30.0, 3.0],
                "hour": [1, 2, 3],
                "day": [0, 1, 1],
                "wear_mask": [True, False, True],
                "mortality_60m": 1,
            },
            {
                "patient_id": "b",
                "intensity": [2.0, 4.0, 6.0],
                "hour": [2, 3, 4],
                "day": [2, 2, 2],
                "wear_mask": [False, False, False],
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


@pytest.mark.parametrize("features", ["age", "routine"])
def test_baseline_covariates_change_predictions(
    features: Literal["age", "routine"],
) -> None:
    task = NHANES60MonthMortality(seq_len=1, features=features)
    older_age, younger_age = 65.0, 40.0
    routine_covariates = []
    if features == "routine":
        routine_covariates = [
            float("nan"),  # missing BMI
            81.0,  # waist circumference (cm)
            120.0,  # systolic blood pressure (mmHg)
            80.0,  # diastolic blood pressure (mmHg)
        ]

    # All patients share the same wearable window. Each variant changes just one group
    # of model inputs relative to the reference patient
    reference: dict[str, object] = {
        "patient_id": "reference",
        "intensity": [1.0],
        "hour": [0],
        "day": [0],
        "wear_mask": [True],
        "baseline_numeric": [older_age, *routine_covariates],
        "mortality_60m": 1,
    }
    if features == "routine":
        missing_code = 0
        reference["baseline_categorical"] = [missing_code, missing_code]

    younger = dict(
        reference,
        patient_id="younger",
        baseline_numeric=[younger_age, *routine_covariates],
        mortality_60m=0,  # Fitting the binary label processor requires both classes
    )
    samples = [reference, younger]
    if features == "routine":
        female_code = 2
        highest_income_code = 13
        samples.append(
            dict(
                reference,
                patient_id="reported_categories",
                baseline_categorical=[female_code, highest_income_code],
            )
        )

    dataset = create_sample_dataset(samples, task.input_schema, task.output_schema)
    batch = next(iter(get_dataloader(dataset, batch_size=len(samples))))
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(420)
        model = MotionAgeRiskModel(dataset, hidden_size=4, dropout=0.0).eval()

    unlabeled_batch = {
        key: value for key, value in batch.items() if key != "mortality_60m"
    }
    with torch.inference_mode():
        output: dict[str, torch.Tensor] = model(**batch)
        inference_output: dict[str, torch.Tensor] = model(**unlabeled_batch)

    assert torch.isfinite(output["loss"])
    assert_close(inference_output["y_prob"], output["y_prob"])

    probabilities = inference_output["y_prob"].flatten()
    assert torch.isfinite(probabilities).all()

    reference_matches = torch.isclose(probabilities, probabilities[0])
    assert reference_matches.sum().item() == 1, (
        "Each covariate variant should change the reference prediction"
    )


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
