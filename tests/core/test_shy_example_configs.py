"""Tests for the run groups of the SHy next-visit diagnosis example."""

from types import SimpleNamespace

import pytest

from examples import mimic3_next_visit_diagnosis_prediction_shy as example


def _args(epochs=300, epochs_given=False, batch_size=128):
    return SimpleNamespace(
        epochs=epochs, epochs_given=epochs_given, batch_size=batch_size
    )


def test_retain_tuned_uses_its_own_settings():
    """Both rows ignore the script's learning rate and carry their batch."""
    tuned, best = example.experiment_configs("retain_tuned", {}, lr=1e-4)

    assert tuned[:3] == ("RETAIN tuned", "RETAIN", example.RETAIN_TUNED)
    assert tuned[3] == {"_batch_size": 23, "_epochs": 500}
    assert tuned[4] == 5e-4
    assert best[3] == {"_batch_size": 12, "_epochs": 500}
    assert best[4] == 2e-4
    assert example.RETAIN_TUNED == {"embedding_dim": 128, "dropout": 0.6}


def test_retain_hparams_is_a_5_by_7_grid_plus_two_embedding_runs():
    runs = example.experiment_configs("retain_hparams", {}, lr=1e-4)
    grid, embedding = runs[:35], runs[35:]

    assert len(runs) == 37
    cells = {(run[4], run[3]["_batch_size"]) for run in grid}
    assert cells == {
        (lr, batch)
        for lr in (1e-4, 2e-4, 3e-4, 5e-4, 1e-3)
        for batch in (4, 6, 8, 12, 16, 23, 32)
    }
    assert (example.RETAIN_TUNED_LR, example.RETAIN_TUNED_BATCH) in cells
    assert (example.RETAIN_BEST_LR, example.RETAIN_BEST_BATCH) in cells
    assert all(run[2] == example.RETAIN_TUNED for run in grid)
    assert [run[2]["embedding_dim"] for run in embedding] == [90, 180]
    assert all(run[4] == example.RETAIN_BEST_LR for run in embedding)
    assert all(run[1] == "RETAIN" and run[3]["_epochs"] == 500 for run in runs)
    assert len({run[0] for run in runs}) == 37


def test_run_settings_applies_the_per_run_batch_size_and_epoch_cap():
    given = {"_batch_size": 23, "_epochs": 500, "max_visits": 3}

    task_kwargs, protocol, batch_size, epochs = example.run_settings(given, _args())

    assert task_kwargs == {"max_visits": 3}
    assert (protocol, batch_size, epochs) == ("validation", 23, 500)
    assert given == {"_batch_size": 23, "_epochs": 500, "max_visits": 3}


def test_run_settings_defaults_to_the_command_line():
    task_kwargs, protocol, batch_size, epochs = example.run_settings(
        {"_protocol": "authors"}, _args(epochs=300, batch_size=64)
    )

    assert task_kwargs == {}
    assert (protocol, batch_size, epochs) == ("authors", 64, 300)


@pytest.mark.parametrize("epochs", [2, 50])
def test_epochs_or_quick_override_the_per_run_cap(epochs):
    """``--quick`` (2 epochs) and ``--epochs`` both set ``epochs_given``."""
    _, _, batch_size, used = example.run_settings(
        {"_batch_size": 12, "_epochs": 500}, _args(epochs=epochs, epochs_given=True)
    )

    assert (batch_size, used) == (12, epochs)


@pytest.mark.parametrize(
    "flags, batches_and_epochs, dev",
    [
        (["retain_tuned"], [(23, 500), (12, 500)], False),
        (["retain_tuned", "--epochs", "50"], [(23, 50), (12, 50)], False),
        (["retain_tuned", "--quick"], [(23, 2), (12, 2)], True),
        (["baseline", "--batch-size", "64"], [(64, 300), (64, 300)], False),
    ],
)
def test_main_passes_quick_and_epochs_through_to_each_run(
    flags, batches_and_epochs, dev, tmp_path, monkeypatch
):
    """``main()`` end to end, with the dataset and the training replaced."""
    seen = []
    datasets = []

    def fake_dataset(**kwargs):
        datasets.append(kwargs)
        return object()

    def fake_run(dataset, config, args, cache, experiment):
        seen.append(example.run_settings(config[3], args)[2:])
        return {"configuration": config[0]}

    monkeypatch.setattr(example, "MIMIC3Dataset", fake_dataset)
    monkeypatch.setattr(example, "run", fake_run)
    argv = ["shy_example", "--experiments", *flags, "--output", str(tmp_path)]
    monkeypatch.setattr("sys.argv", argv)

    example.main()

    assert seen == batches_and_epochs
    assert datasets[0]["dev"] is dev
    rows = (tmp_path / "results.csv").read_text().strip().splitlines()
    assert len(rows) == 1 + len(batches_and_epochs)
