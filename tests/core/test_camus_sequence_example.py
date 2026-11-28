import numpy as np
import torch

from examples.camus_ef_samil import (
    FRAME_COLUMNS,
    configure_model,
    fold_indices,
    select_intermediate,
)


def test_development_folds_cover_every_patient_once():
    labels = np.arange(500) % 2
    held_out = []
    for fold in "12345":
        fit, val, test = map(set, fold_indices(labels, fold))
        assert (len(fit), len(val), len(test)) == (288, 72, 90)
        assert not (fit & val or fit & test or val & test)
        assert fit | val | test == set(range(450))
        held_out.extend(test)
    assert sorted(held_out) == list(range(450))
    assert list(fold_indices(labels, "official")[2]) == list(range(450, 500))


def test_sampled_budgets_are_nested_and_preserve_phase_frames():
    sequence = np.arange(9, -1, -1, dtype=np.float32).reshape(1, 1, -1)
    six = [
        image.item()
        for image in select_intermediate(sequence, sequence[..., -1], sequence[..., 0])
    ]
    assert len(six) == len(set(six)) == 6
    assert six == sorted(six)
    assert not ({0, 9} & set(six))
    assert set(FRAME_COLUMNS[4]) < set(FRAME_COLUMNS[8]) < set(FRAME_COLUMNS[16])


def test_mlp_accepts_all_budgets_with_one_schema():
    frames = torch.arange(2 * 2 * 8 * 112 * 112, dtype=torch.int32).to(torch.uint8)
    model, batch = configure_model(
        "mlp", frames.reshape(2, 2, 8, 112, 112), np.array([0]), torch.device("cpu")
    )
    for budget in FRAME_COLUMNS:
        output = model(**batch(torch.tensor([0, 1]), budget))
        assert output["y_prob"].shape == (2, 2)
        assert torch.isfinite(output["y_prob"]).all()
