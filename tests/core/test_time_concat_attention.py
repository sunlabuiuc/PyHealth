"""BTY-73 attention-only model on ICUReadmissionMIMIC3-style inputs."""

import pytest
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import TimeConcatAttention, TimeConcatAttentionLayer
from pyhealth.trainer import Trainer


def test_masked_attention_is_exact_weighted_mean():
    layer = TimeConcatAttentionLayer(2, dropout=0)
    with torch.no_grad():
        layer.context.zero_()  # equal scores over valid positions
    x = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [float("nan"), 0.0]]])
    t = torch.tensor([[4.0, 0.0, float("inf")]])
    pooled, weights = layer(x, t, torch.tensor([[True, True, False]]))
    torch.testing.assert_close(pooled, torch.tensor([[2.0, 4.0, 2.0]]))
    torch.testing.assert_close(weights, torch.tensor([[0.5, 0.5, 0.0]]))


def test_empty_padding_and_backward_are_finite():
    torch.manual_seed(3)
    layer = TimeConcatAttentionLayer(2, dropout=0)
    x = torch.randn(2, 3, 2, requires_grad=True)
    t = torch.tensor([[3.0, 0.0, float("nan")], [float("nan"), 0.0, 99.0]])
    mask = torch.tensor([[True, True, False], [False, False, False]])
    pooled, weights = layer(x, t, mask)
    torch.testing.assert_close(weights.sum(dim=1), torch.tensor([1.0, 0.0]))
    torch.testing.assert_close(pooled[1], torch.zeros(3))
    pooled.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert all(torch.isfinite(p.grad).all() for p in layer.parameters())
    empty, empty_weights = layer(
        torch.zeros(2, 0, 2), torch.zeros(2, 0), torch.zeros(2, 0).bool()
    )
    assert empty.shape == (2, 3)
    assert empty_weights.shape == (2, 0)
    assert empty.count_nonzero() == 0


def test_padding_cannot_change_valid_result():
    torch.manual_seed(3)
    layer = TimeConcatAttentionLayer(2, dropout=0)
    x = torch.randn(1, 2, 2)
    t = torch.tensor([[3.0, 1.0]])
    expected, weights = layer(x, t, torch.ones_like(t).bool())
    observed, extended = layer(
        torch.cat([x, torch.full((1, 2, 2), float("nan"))], dim=1),
        torch.tensor([[3.0, 1.0, float("inf"), float("nan")]]),
        torch.tensor([[True, True, False, False]]),
    )
    torch.testing.assert_close(expected, observed)
    torch.testing.assert_close(weights, extended[:, :2])
    assert extended[:, 2:].count_nonzero() == 0


def test_time_changes_attention_even_with_identical_codes():
    layer = TimeConcatAttentionLayer(1, dropout=0)
    with torch.no_grad():
        layer.hidden.weight.zero_()
        layer.hidden.bias.zero_()
        layer.hidden.weight[-1, -1] = 1
        layer.context.copy_(torch.tensor([0.0, 1.0]))
    x = torch.ones(1, 2, 1)
    mask = torch.ones(1, 2).bool()
    _, weights_a = layer(x, torch.tensor([[4.0, 0.0]]), mask)
    _, weights_b = layer(x, torch.tensor([[0.0, 0.0]]), mask)
    assert weights_a[0, 0] > weights_a[0, 1]
    torch.testing.assert_close(weights_b, torch.tensor([[0.5, 0.5]]))


@pytest.mark.parametrize("invalid", [-1.0, float("nan"), float("inf")])
def test_invalid_observed_times_rejected(invalid):
    layer = TimeConcatAttentionLayer(1, dropout=0)
    with pytest.raises(ValueError, match="Valid event times"):
        layer(torch.zeros(1, 1, 1), torch.tensor([[invalid]]), torch.tensor([[True]]))


def sample(n):
    return {
        "patient_id": f"p{n}",
        "visit_id": f"v{n}",
        "stat": [float(n), 1.0],
        "dp": ([4.0, 0.0], ["DIAG_1", "DIAG_2"]) if n % 2 else ([0.0], []),
        "cp": ([3.0, 1.0], ["MED_1", "CHART_1"]) if n % 3 else ([0.0], []),
        "readmission": n % 2,
    }


@pytest.fixture
def train_test():
    schema = {"dp": "stagenet", "cp": "stagenet", "stat": "tensor"}
    output = {"readmission": "binary"}
    train = create_sample_dataset(
        samples=[sample(n) for n in range(6)],
        input_schema=schema,
        output_schema=output,
    )
    test = create_sample_dataset(
        samples=[sample(n) for n in range(6, 10)],
        input_schema=schema,
        output_schema=output,
        input_processors=train.input_processors,
        output_processors=train.output_processors,
    )
    return train, test


def test_model_dataloader_and_optional_prediction_label(train_test):
    train, _ = train_test
    torch.manual_seed(3)
    model = TimeConcatAttention(train, embedding_dim=4, dropout=0)
    batch = next(iter(get_dataloader(train, batch_size=6, shuffle=False)))
    result = model(**batch, embed=True, return_attention=True)
    assert result["logit"].shape == (6, 1)
    assert result["embed"].shape == (6, 4)
    assert torch.isfinite(result["loss"])
    for key in ("dp", "cp"):
        valid = batch[key][1] != 0
        assert result[f"{key}_attention"][~valid].count_nonzero() == 0
    result["loss"].backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    no_label = {k: v for k, v in batch.items() if k != "readmission"}
    assert set(model(**no_label)) == {"logit", "y_prob"}


def test_real_trainer_with_patient_disjoint_samples(train_test):
    train, test = train_test
    torch.manual_seed(3)
    model = TimeConcatAttention(train, embedding_dim=4, dropout=0)
    trainer = Trainer(
        model, device="cpu", metrics=["pr_auc", "roc_auc", "f1"], enable_logging=False
    )
    trainer.train(
        get_dataloader(train, batch_size=3, shuffle=True),
        epochs=1,
        load_best_model_at_last=False,
    )
    metrics = trainer.evaluate(get_dataloader(test, batch_size=2, shuffle=False))
    assert all(0 <= metrics[key] <= 1 for key in ("pr_auc", "roc_auc", "f1"))


def test_time_scales_are_persistent_and_validate(train_test):
    train, _ = train_test
    model = TimeConcatAttention(train, time_scales=(30.0, 24.0))
    torch.testing.assert_close(
        model.state_dict()["time_scales"], torch.tensor([30.0, 24.0])
    )
    with pytest.raises(ValueError, match="time_scales"):
        TimeConcatAttention(train, time_scales=(0.0, 2.0))
    with pytest.raises(ValueError, match="time_scales"):
        TimeConcatAttention(train, time_scales=(float("nan"), 2.0))


def test_real_task_and_trainer_smoke(tmp_path, monkeypatch):
    from pathlib import Path

    # The example can also be invoked directly as a Python script.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "examples"))
    from mimic3_icu_readmission_time_concat_attention import (
        run,
        training_time_scales,
        write_synthetic_events,
    )

    assert training_time_scales(
        [
            {
                "dp": ([2.0, 500.0], [1, 0]),
                "cp": ([4.0, 999.0], [2, 0]),
            }
        ]
    ) == (2.0, 4.0)
    write_synthetic_events(tmp_path)
    result = run(tmp_path, tmp_path / "cache", epochs=1, batch_size=128, seed=123)
    assert (result["train_patients"], result["test_patients"]) == (36, 4)
    assert (result["train_stays"], result["test_stays"]) == (72, 8)
    assert result["train_time_scales"] == [59.0, 119.0]
    assert result["positive_weight"] == 2.0
    assert all(0 <= result[k] <= 1 for k in ("average_precision", "auroc", "f1_at_0_5"))
