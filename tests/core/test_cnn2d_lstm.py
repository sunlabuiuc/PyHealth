
import numpy as np

from pyhealth.datasets import (
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models import CNN2DLSTM


def create_eeg_dataset():
    """Create a small synthetic EEG dataset."""

    np.random.seed(42)

    samples = []

    for i in range(4):
        signal = np.random.randn(
            18,
            800,
        ).astype(np.float32)

        samples.append(
            {
                "patient_id": f"patient-{i}",
                "visit_id": f"window-{i}",
                "signal": signal.tolist(),
                "label": i % 2,
            }
        )

    return create_sample_dataset(
        samples=samples,
        input_schema={
            "signal": "tensor",
        },
        output_schema={
            "label": "binary",
        },
        dataset_name="synthetic_eeg_test",
    )


def test_cnn2d_lstm_forward():
    dataset = create_eeg_dataset()

    loader = get_dataloader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    model = CNN2DLSTM(
        dataset=dataset,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
    )

    output = model(**batch)

    assert "loss" in output
    assert "y_prob" in output
    assert "y_true" in output
    assert "logit" in output

    assert output["logit"].shape == (4, 1)
    assert output["y_prob"].shape == (4, 1)


def test_cnn2d_lstm_backward():
    dataset = create_eeg_dataset()

    loader = get_dataloader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    model = CNN2DLSTM(
        dataset=dataset,
        hidden_dim=16,
        num_layers=2,
        dropout=0.1,
    )

    output = model(**batch)

    output["loss"].backward()

    assert (
        model.encoder
        .conv1[0]
        .weight
        .grad
        is not None
    )

    assert (
        model.lstm
        .weight_ih_l0
        .grad
        is not None
    )

    assert (
        model.classifier
        .weight
        .grad
        is not None
    )


def test_single_layer_ablation():
    dataset = create_eeg_dataset()

    loader = get_dataloader(
        dataset,
        batch_size=4,
        shuffle=False,
    )

    batch = next(iter(loader))

    model = CNN2DLSTM(
        dataset=dataset,
        hidden_dim=16,
        num_layers=1,
        dropout=0.1,
    )

    output = model(**batch)

    assert (
        output["logit"].shape
        == (4, 1)
    )
