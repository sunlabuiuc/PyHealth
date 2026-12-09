"""Train a subsequence MLP and select it using ICU-stay validation predictions."""

import argparse
from bisect import bisect_right
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve
from torch import nn
from torch.utils.data import DataLoader, Dataset

from mortality_fairness import fairness_audit
from mortality_features import (
    CLINICAL_FIELDS, EMBEDDING_DIM, ClinicalTransform, choose_device, extract_stay_embeddings,
    load_clinical_encoder,
)
from preprocess_mimic_mortality import DEMOGRAPHIC_FIELDS, build_samples, make_pyhealth_datasets


@dataclass(frozen=True)
class MLPConfig:
    layers: int
    width_ratio: float
    dropout: float


class MortalityMLP(nn.Module):
    def __init__(self, config, input_dim=EMBEDDING_DIM + len(CLINICAL_FIELDS)):
        super().__init__()
        if config.layers < 1 or not 0 < config.width_ratio <= 1 or not 0 <= config.dropout < 1:
            raise ValueError("Invalid MLP depth, width ratio, or dropout")
        blocks = []
        width = input_dim
        for _ in range(config.layers):
            next_width = max(1, round(width * config.width_ratio))
            blocks.extend([
                nn.Linear(width, next_width), nn.BatchNorm1d(next_width), nn.ReLU(), nn.Dropout(config.dropout)
            ])
            width = next_width
        self.network = nn.Sequential(*blocks, nn.Linear(width, 1))

    def forward(self, features):
        # Train with stable BCE on logits. Apply sigmoid when predicting probabilities.
        return self.network(features).squeeze(-1)


class ChunkDataset(Dataset):
    """Each chunk receives its stay's numeric covariates and mortality label."""

    def __init__(self, samples, embeddings, clinical_transform):
        if len(samples) != len(embeddings):
            raise ValueError("Samples and embeddings must be aligned in the same stay order")
        if any(matrix.ndim != 2 or matrix.shape[1] != EMBEDDING_DIM or not len(matrix) for matrix in embeddings):
            raise ValueError("Each stay needs a nonempty (chunks, 3072) embedding matrix")
        self.embeddings = embeddings
        self.clinical = clinical_transform(samples)
        self.labels = torch.tensor([sample["label"] for sample in samples], dtype=torch.float32)
        self.counts = np.asarray([len(matrix) for matrix in embeddings], dtype=np.int64)
        self.offsets = np.r_[0, self.counts.cumsum()].tolist()

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        stay = bisect_right(self.offsets, index) - 1
        vector = self.embeddings[stay][index - self.offsets[stay]]
        return torch.cat((vector, self.clinical[stay])), self.labels[stay]


@dataclass
class MortalityFit:
    model: MortalityMLP
    clinical_transform: ClinicalTransform
    best_config: MLPConfig
    epoch: int
    c: float
    threshold: float
    validation_auprc: float
    validation_f1: float
    search_results: pd.DataFrame


def aggregate_stay_probabilities(chunk_probs, counts, c):
    """Eq. 1 on contiguous groups of chunks, one group per stay."""
    probs = np.asarray(chunk_probs, dtype=float)
    counts = np.asarray(counts, dtype=np.int64)
    if probs.ndim != 1 or counts.ndim != 1 or np.any(counts <= 0) or counts.sum() != len(probs):
        raise ValueError("Chunk counts must be positive and match the probability vector")
    if not np.isfinite(c) or c <= 0:
        raise ValueError("c must be finite and positive")
    if not len(counts):
        return np.empty(0)
    starts = np.r_[0, counts.cumsum()[:-1]]
    maxima = np.maximum.reduceat(probs, starts)
    means = np.add.reduceat(probs, starts) / counts
    # Multiply numerator and denominator by c for a stable equivalent of n / c.
    weight = c / (c + counts)
    return weight * maxima + (1 - weight) * means


def best_f1_threshold(labels, probabilities):
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision, recall = precision[:-1], recall[:-1]  # Last point has no threshold.
    total = precision + recall
    f1 = np.divide(2 * precision * recall, total, out=np.zeros_like(total), where=total > 0)
    best = np.flatnonzero(f1 == f1.max())[-1]  # On ties choose the higher threshold.
    return float(thresholds[best]), float(f1[best])


@torch.no_grad()
def predict_chunks(model, loader):
    model.eval()
    device = next(model.parameters()).device
    batches = [model(features.to(device)).sigmoid().cpu() for features, _ in loader]
    return torch.cat(batches).numpy() if batches else np.empty(0)


def require_both_labels(samples, split):
    if {sample["label"] for sample in samples} != {0, 1}:
        raise ValueError(f"{split} needs at least one positive and one negative stay for model selection")


def fit_mortality_classifier(
    train_samples, train_embeddings, val_samples, val_embeddings, configs, c_values,
    epochs=10, batch_size=128, learning_rate=1e-3, seed=42, device=None,
):
    """Select MLP, epoch, and c by validation average precision, then choose the F1 threshold."""
    require_both_labels(train_samples, "Training")
    require_both_labels(val_samples, "Validation")
    configs, c_values = list(configs), list(c_values)
    if not configs or not c_values or epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("Provide a nonempty grid, positive epochs/learning rate, and batch size >= 2")

    device = choose_device(device)
    transform = ClinicalTransform(train_samples)
    train_data = ChunkDataset(train_samples, train_embeddings, transform)
    val_data = ChunkDataset(val_samples, val_embeddings, transform)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    val_labels = val_data.labels.numpy()
    search_rows = []
    best_ap = -np.inf

    for config in configs:
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        model = MortalityMLP(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        loss_fn = nn.BCEWithLogitsLoss()
        config_best = -np.inf

        for epoch in range(1, epochs + 1):
            shuffled = torch.randperm(len(train_data), generator=generator).tolist()
            batches = [shuffled[i:i + batch_size] for i in range(0, len(shuffled), batch_size)]
            # BatchNorm needs two or more rows. Merge any singleton into the previous batch.
            if len(batches[-1]) == 1:
                last = batches.pop()
                batches[-1].extend(last)
            model.train()
            for features, labels in DataLoader(train_data, batch_sampler=batches):
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(features.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()

            raw = predict_chunks(model, val_loader)
            for c in c_values:
                probabilities = aggregate_stay_probabilities(raw, val_data.counts, c)
                ap = float(average_precision_score(val_labels, probabilities))
                if ap > config_best:
                    config_best = ap
                    config_row = dict(**asdict(config), epoch=epoch, c=c, validation_auprc=ap)
                if ap > best_ap:
                    best_ap = ap
                    best_config, best_epoch, best_c = config, epoch, float(c)
                    best_probabilities = probabilities
                    best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

        search_rows.append(config_row)

    threshold, validation_f1 = best_f1_threshold(val_labels, best_probabilities)
    model = MortalityMLP(best_config).to(device)
    model.load_state_dict(best_state)
    model.eval()
    return MortalityFit(
        model, transform, best_config, best_epoch, best_c, threshold, best_ap, validation_f1,
        pd.DataFrame(search_rows).sort_values("validation_auprc", ascending=False, kind="stable"),
    )


def predict_stays(fit, samples, embeddings, batch_size=128):
    """Apply the selected model, c, and threshold once per stay."""
    dataset = ChunkDataset(samples, embeddings, fit.clinical_transform)
    raw = predict_chunks(fit.model, DataLoader(dataset, batch_size=batch_size, shuffle=False))
    probabilities = aggregate_stay_probabilities(raw, dataset.counts, fit.c)
    rows = []
    for sample, n_chunks, probability in zip(samples, dataset.counts, probabilities):
        demographics = sample.get("demographics", sample)
        rows.append(dict(
            patient_id=sample["patient_id"], visit_id=sample["visit_id"], label=sample["label"],
            chunks=n_chunks, probability=probability, prediction=int(probability >= fit.threshold),
            **{field: demographics[field] for field in DEMOGRAPHIC_FIELDS},
        ))
    columns = ["patient_id", "visit_id", "label", "chunks", "probability", "prediction", *DEMOGRAPHIC_FIELDS]
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing the four MIMIC-III CSVs")
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--width-ratios", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--dropouts", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0, 10.0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--min-denominator", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda:0")
    args = parser.parse_args()

    samples = build_samples(args.data_dir)
    _, train_split, val_split, test_split = make_pyhealth_datasets(samples, seed=args.seed)
    train, val, test = ([samples[index] for index in split.indices] for split in (train_split, val_split, test_split))
    require_both_labels(train, "Training")
    require_both_labels(val, "Validation")
    if not test:
        raise ValueError("No eligible test stays")

    tokenizer, encoder = load_clinical_encoder(args.device)
    print(f"Encoding {len(train):,} training and {len(val):,} validation stays", flush=True)
    train_embeddings = extract_stay_embeddings(train, tokenizer, encoder, args.encoder_batch_size)
    val_embeddings = extract_stay_embeddings(val, tokenizer, encoder, args.encoder_batch_size)
    fit = fit_mortality_classifier(
        train, train_embeddings, val, val_embeddings,
        [MLPConfig(*values) for values in product(args.layers, args.width_ratios, args.dropouts)],
        args.c_values, epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device,
    )
    del train_embeddings, val_embeddings
    print(fit.search_results.to_string(index=False))
    print(f"Validation AUPRC {fit.validation_auprc:.4f} | F1 {fit.validation_f1:.4f} | "
          f"threshold {fit.threshold:.4f} | c {fit.c:g}")
    print(f"Encoding {len(test):,} test stays", flush=True)
    test_embeddings = extract_stay_embeddings(test, tokenizer, encoder, args.encoder_batch_size)
    predictions = predict_stays(fit, test, test_embeddings, batch_size=args.batch_size)
    if predictions["label"].nunique() == 2:
        ap = average_precision_score(predictions["label"], predictions["probability"])
        f1 = f1_score(predictions["label"], predictions["prediction"], zero_division=0)
        print(f"Test AUPRC {ap:.4f} | F1 {f1:.4f}")
    else:
        print("Test AUPRC and F1 omitted because only one outcome is present")
    rates, gaps = fairness_audit(predictions, min_denominator=args.min_denominator, seed=args.seed)
    print("Test subgroup rates\n" + rates.to_string(index=False))
    print("Test subgroup gaps\n" + gaps.to_string(index=False))


if __name__ == "__main__":
    main()
