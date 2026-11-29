"""Compare four supervised DuETT configurations for in-hospital mortality.

Run the example from an installed PyHealth checkout:

    python examples/mimic4_mortality_duett.py

With no arguments, the script generates patient-disjoint synthetic splits
and trains each configuration for three epochs.

To run the 30-epoch MIMIC-IV Demo v2.2 experiment on preprocessed splits:

    python examples/mimic4_mortality_duett.py \
        --data-dir /path/to/processed_data --epochs 30

The directory must contain train.npz, val.npz, and test.npz. Each file
must include x_ts (measurement values followed by observation counts),
x_static, times, y, subject_id, stay_id, hadm_id, admittime, dischtime,
and intime. For each prior hospital admission that ended before the
current admission began, the earliest eligible ICU stay represents that
admission in the patient's history.

The four configurations use the same splits, initial encoder weights
(seed 42), training batch order, batch size (7), and AdamW settings.
For each configuration, the script selects the epoch with the highest
validation average precision (AP) and reports AP and AUROC on the test set.

MIMIC-IV Demo results (49 training, 14 validation, and 11 test ICU stays):

    Model                  Test AP    Test AUROC
    baseline                0.2917        0.6111
    pooling                 0.1409        0.0000
    attention_4heads        0.5833        0.8889
    attention_2heads        0.3250        0.6667

Four-head attention achieved the highest AP and AUROC on this split.
Both positive test stays belonged to the same hospital admission and
each had one eligible prior admission. The nine negative stays had none.
No test stay had multiple prior admissions, so this experiment could
not assess how well attention selects among them. Results from this
small cohort and single seed are exploratory.
"""

import argparse
from copy import deepcopy
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.models.duett import DuETT

SEED = 42
FIELDS = ("x_ts", "x_static", "times")
VARIANTS = (
    ("baseline", "baseline", 4),
    ("pooling", "pooling", 4),
    ("attention_4heads", "attention", 4),
    ("attention_2heads", "attention", 2)
)


def make_sample(
    patient_id: str,
    stay_id: str,
    label: int,
    tensors: dict[str, torch.Tensor],
    idx: int,
    history: list[int]
) -> dict[str, Any]:
    """Group a target stay's inputs and completed prior stays as one sample."""
    indices = torch.tensor(history, dtype=torch.long)
    sample = {
        "patient_id": patient_id,
        "visit_id": stay_id,
        "y": label,
        "history_mask": torch.ones(len(history), dtype=torch.bool)
    }
    for key, value in tensors.items():
        sample[key] = value[idx]
        sample["history_" + key.removeprefix("x_")] = value[indices]
    return sample


def load_split(path: Path) -> list[dict[str, Any]]:
    """Build per-stay samples from one preprocessed MIMIC-IV split."""
    with np.load(path, allow_pickle=False) as data:
        meta = pd.DataFrame({
                k: data[k] for k in (
                    "subject_id", "stay_id", "hadm_id", 
                    "admittime", "dischtime", "intime"
                )}
        )
        tensors = {k: torch.from_numpy(data[k]).float() for k in FIELDS}
        labels = data["y"].reshape(-1)
    first = meta.sort_values(["intime", "stay_id"]).drop_duplicates("hadm_id")
    by_patient = {
        pid: rows.sort_values(["admittime", "hadm_id"])
        for pid, rows in first.groupby("subject_id")
    }
    samples = []
    for i, stay in enumerate(meta.itertuples()):
        prior = by_patient[stay.subject_id]
        valid = (prior.hadm_id != stay.hadm_id) & (prior.dischtime < stay.admittime)
        samples.append(
            make_sample(
                str(stay.subject_id),
                str(stay.stay_id),
                int(labels[i]),
                tensors,
                i,
                prior.index[valid].tolist()
            )
        )
    return samples


def synthetic_split(name: str, patients: int, seed: int) -> list[dict[str, Any]]:
    """Generate distinct patients with one to three stays and noisy measurements."""
    rng = torch.Generator().manual_seed(seed)
    samples = []
    for patient in range(patients):
        visits = 1 + patient % 3
        terminal_outcome = patient % 2
        shape = (visits, 4, 3)
        counts = torch.randint(0, 4, shape, generator=rng)
        values = torch.randn(shape, generator=rng)
        values[-1, :, 0] += 0.4 * terminal_outcome
        tensors = {
            "x_ts": torch.cat((values.masked_fill(counts == 0, 0), counts), dim=-1),
            "x_static": torch.randn(visits, 2, generator=rng),
            "times": torch.arange(1, 5).float().expand(visits, -1) / 16
        }
        pid = f"{name}-{patient}"
        for i in range(visits):
            label = terminal_outcome if i == visits - 1 else 0
            samples.append(
                make_sample(pid, f"{pid}-{i}", label, tensors, i, list(range(i)))
            )
    return samples


@torch.inference_mode()
def scores(model: DuETT, loader: DataLoader) -> tuple[list[float], list[float]]:
    """Parse arguments and run all four DuETT variants on the same splits."""
    model.eval()
    labels, probabilities = [], []
    for batch in loader:
        result = model(**batch)
        labels.extend(result["y_true"].flatten().tolist())
        probabilities.extend(result["y_prob"].flatten().tolist())
    return labels, probabilities


def train(model: DuETT, dataset: SampleDataset, val: DataLoader, epochs: int) -> None:
    """Train the model and keep the weights with the best validation AP."""
    loader = get_dataloader(dataset, batch_size=7, shuffle=True, seed=SEED)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-5)
    best_ap = -1.0
    for _ in range(epochs):
        model.train()
        for batch in loader:
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        ap = average_precision_score(*scores(model, val))
        if ap > best_ap:
            best_ap = ap
            best_weights = deepcopy(model.state_dict())
    model.load_state_dict(best_weights)


def main() -> None:
    """Run the four model configurations using identical splits and initialization."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir", type=Path, help="Folder with preprocessed NPZ splits."
    )
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    torch.set_num_threads(1)
    names = ("train", "val", "test")
    if args.data_dir is None:
        splits = [
            synthetic_split(name, n, SEED + i)
            for i, (name, n) in enumerate(zip(names, (16, 8, 8)))
        ]
        source = "synthetic"
    else:
        splits = [load_split(args.data_dir / f"{name}.npz") for name in names]
        source = str(args.data_dir)
    schema = {
        key: "tensor"
        for key in splits[0][0]
        if key not in {"patient_id", "visit_id", "y"}
    }
    train_data = create_sample_dataset(splits[0], schema, {"y": "binary"})
    val, test = [
        get_dataloader(
            create_sample_dataset(
                split,
                schema,
                {"y": "binary"},
                input_processors=train_data.input_processors,
                output_processors=train_data.output_processors
            ),
            batch_size=7
        )
        for split in splits[1:]
    ]
    first = splits[0][0]
    bins, channels = first["x_ts"].shape
    pos_frac = float(np.mean([row["y"] for row in splits[0]]))
    print(f"Data: {source} | random initialization | {args.epochs} epochs")
    print(f"{'Model':<20} {'Test AP':>10} {'Test AUROC':>12}")
    for name, kind, heads in VARIANTS:
        torch.manual_seed(SEED)
        model = DuETT(
            train_data,
            n_features=channels // 2,
            static_dim=first["x_static"].numel(),
            n_bins=bins,
            model_kind=kind,
            hidden_dim=32,
            num_heads=heads,
            depth=1,
            embedding_dim=8,
            ff_dim=64,
            dropout=0.1,
            pos_frac=pos_frac
        )
        train(model, train_data, val, args.epochs)
        labels, probabilities = scores(model, test)
        print(
            f"{name:<20} {average_precision_score(labels, probabilities):>10.4f}"
            f"{roc_auc_score(labels, probabilities):>12.4f}"
        )


if __name__ == "__main__":
    main()
