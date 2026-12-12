"""Hyperparameter ablation for UtilizationLSTM on synthetic visits.

Paper: Kumar et al., PMLR 116:93-111, 2020.
https://proceedings.mlr.press/v116/kumar20a.html
Contribution: model. The AvoHilmo register is not public, so this script
uses synthetic histories. Results are feasibility numbers, not the paper's
R^2 on 1.4 million patients.

Run from the repository root, with PyHealth installed::

    python examples/synthetic_utilization_lstm.py

Protocol
--------
One hundred sixty training patients and forty held-out patients. Each
history is two to five visits of diagnosis codes. The label is
``1.5 * n_visits + 4 * n_high_risk + noise``. Forty epochs, batch size 8,
Adam, weight decay 1e-4, one CPU thread. No early stopping and no
test-set model selection.

Baseline: embedding 16, hidden 32, 4 heads, 2 LSTM layers, dropout 0,
learning rate 1e-3, convolutional visit aggregator, multi-head attention,
max pool, learned gate, mean squared error, nonnegative outputs, fully
connected width 8 (the released code's bottleneck).

One factor changes at a time. Hidden size, dropout, and learning rate are
sensitivity checks. ``layers=1`` matches the released repository, which
does not pass ``num_layers`` even though the paper says two layers.
``sum_codes`` and ``no_attention`` repeat comparisons from the paper.
Smooth L1 is the extension: the paper minimizes squared error and only
notes that counts are skewed. It does not train with Smooth L1.

Metrics are mean absolute error and R^2 on the held-out patients, in visit
counts. ``MAE_typical`` drops held-out labels above 15 so the error on
shorter histories is visible beside the full-set score.

Measured results
----------------
One CPU run, seed 0, forty epochs, 200 patients. Numbers are copied
from this script.

| Configuration | MAE | MAE_typical | R2 |
| --- | ---: | ---: | ---: |
| baseline | 1.322 | 0.839 | 0.820 |
| hidden=16 | 12.325 | 10.125 | -5.777 |
| dropout=0.3 | 1.634 | 0.638 | 0.682 |
| lr=3e-4 | 8.584 | 6.442 | -2.691 |
| layers=1 | 1.331 | 0.795 | 0.807 |
| sum_codes | 1.457 | 0.993 | 0.803 |
| no_attention | 1.193 | 0.675 | 0.828 |
| smooth_l1 | 0.746 | 0.405 | 0.931 |

Findings
--------
The baseline reaches R^2 0.820 and MAE 1.322. The label is the visit
formula plus noise of standard deviation 0.25, so this R^2 means the
network learned that formula. The paper reports R^2 about 0.31 to 0.37
and MAE about 2.3 to 2.7 on 1.4 million people. The two settings are
different tasks. A higher score here does not reproduce the paper.

Hidden size 16 fails (R^2 -5.777). Learning rate 0.0003 does not fit in
40 epochs (R^2 -2.691). Dropout 0.3 lowers R^2 to 0.682. One LSTM layer
and summed codes stay near the baseline. Dropping attention is slightly
higher (R^2 0.828) on a label that only counts visits and one code.
Smooth L1 is the best row on this run (R^2 0.931, MAE 0.746).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, r2_score

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import UtilizationLSTM

EPOCHS = 40
BATCH_SIZE = 8
SEED = 0
TYPICAL_MAX = 15.0


@dataclass
class Split:
    """Train and held-out sample lists."""

    train: list[dict]
    test: list[dict]


def make_cohort(seed: int = SEED) -> Split:
    """Build a tiny longitudinal cohort with a known utilization rule.

    Args:
        seed: NumPy seed for visits, codes, and noise.

    Returns:
        One hundred sixty training samples and forty held-out samples.
    """
    rng = np.random.default_rng(seed)
    samples: list[dict] = []
    for index in range(200):
        n_visits = int(rng.integers(2, 6))
        visits: list[list[str]] = []
        n_high = 0
        for _ in range(n_visits):
            width = int(rng.integers(1, 4))
            codes = [f"c{int(rng.integers(0, 6))}" for _ in range(width)]
            if rng.random() < 0.45:
                codes[0] = "HX"
                n_high += 1
            visits.append(codes)
        label = 1.5 * n_visits + 4.0 * n_high
        label += float(rng.normal(0.0, 0.25))
        samples.append(
            {
                "patient_id": f"p{index}",
                "visits": visits,
                "visit_count": max(0.0, float(label)),
            }
        )
    return Split(train=samples[:160], test=samples[160:])


def loaders(split: Split):
    """Fit processors on the training split and batch both splits.

    Args:
        split: Train and test samples. Test codes use the training vocab.

    Returns:
        Training and evaluation dataloaders.
    """
    train_ds = create_sample_dataset(
        samples=split.train,
        input_schema={"visits": "nested_sequence"},
        output_schema={"visit_count": "regression"},
        dataset_name="synthetic_utilization_train",
    )
    test_ds = create_sample_dataset(
        samples=split.test,
        input_schema={"visits": "nested_sequence"},
        output_schema={"visit_count": "regression"},
        dataset_name="synthetic_utilization_test",
        input_processors=train_ds.input_processors,
        output_processors=train_ds.output_processors,
    )
    return (
        train_ds,
        get_dataloader(train_ds, batch_size=BATCH_SIZE, shuffle=True, seed=SEED),
        get_dataloader(test_ds, batch_size=BATCH_SIZE, shuffle=False),
    )


def run_config(split: Split, name: str, **overrides) -> dict[str, float]:
    """Train one configuration and score the held-out patients.

    Args:
        split: Fixed cohort shared by every configuration.
        name: Row name for the printed table.
        **overrides: UtilizationLSTM or optimizer arguments. ``lr`` is
            popped and given to Adam. Remaining keys build the model.

    Returns:
        MAE, MAE on ordinary patients, and R^2.
    """
    torch.manual_seed(SEED)
    spec = {
        "embedding_dim": 16,
        "hidden_dim": 32,
        "num_layers": 2,
        "dropout": 0.0,
        "num_heads": 4,
        "use_conv": True,
        "use_attention": True,
        "pool": "max",
        "combine": "gate",
        "fc_dim": 8,
        "conv_channels": 8,
        "nonnegative": True,
        "robust_loss": False,
    }
    learning_rate = overrides.pop("lr", 1e-3)
    spec.update(overrides)
    train_ds, train_loader, test_loader = loaders(split)
    model = UtilizationLSTM(dataset=train_ds, **spec)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=1e-4
    )
    model.train()
    for _ in range(EPOCHS):
        for batch in train_loader:
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
    model.eval()
    predictions: list[float] = []
    targets: list[float] = []
    with torch.no_grad():
        for batch in test_loader:
            output = model(**batch)
            predictions.extend(output["y_prob"].view(-1).tolist())
            targets.extend(output["y_true"].view(-1).tolist())
    pred = np.asarray(predictions, dtype=np.float64)
    true = np.asarray(targets, dtype=np.float64)
    ordinary = true <= TYPICAL_MAX
    mae_typical = (
        float(mean_absolute_error(true[ordinary], pred[ordinary]))
        if ordinary.any()
        else float("nan")
    )
    return {
        "name": name,
        "mae": float(mean_absolute_error(true, pred)),
        "mae_typical": mae_typical,
        "r2": float(r2_score(true, pred)),
    }


def main() -> None:
    """Train every configuration and print a Markdown table."""
    torch.set_num_threads(1)
    split = make_cohort()
    configs: list[tuple[str, dict]] = [
        ("baseline", {}),
        ("hidden=16", {"hidden_dim": 16, "num_heads": 4}),
        ("dropout=0.3", {"dropout": 0.3}),
        ("lr=3e-4", {"lr": 3e-4}),
        ("layers=1", {"num_layers": 1}),
        ("sum_codes", {"use_conv": False}),
        ("no_attention", {"use_attention": False}),
        ("smooth_l1", {"robust_loss": True}),
    ]
    rows = [
        run_config(copy.deepcopy(split), name, **kwargs) for name, kwargs in configs
    ]
    header = "| Configuration | MAE | MAE_typical | R2 |"
    rule = "| --- | ---: | ---: | ---: |"
    print(header)
    print(rule)
    for row in rows:
        print(
            f"| {row['name']} | {row['mae']:.3f} | "
            f"{row['mae_typical']:.3f} | {row['r2']:.3f} |"
        )


if __name__ == "__main__":
    main()
