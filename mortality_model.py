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

from binary_training import fit_binary_classifier, save_checkpoint
from mortality_fairness import fairness_audit
from mortality_features import (
    EMBEDDING_DIM, FEATURE_DIM, ClinicalTransform, choose_device, prepare_mortality_features,
)
from preprocess_mimic_mortality import (
    DEMOGRAPHIC_FIELDS,
    TOKENIZER_NAME,
    build_samples,
    make_pyhealth_datasets,
)


@dataclass(frozen=True)
class MLPConfig:
    layers: int
    width_ratio: float
    dropout: float


class MortalityMLP(nn.Module):
    def __init__(self, config, input_dim=FEATURE_DIM):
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

    def __init__(self, samples, embeddings, clinical_transform=None):
        if len(samples) != len(embeddings):
            raise ValueError("Samples and embeddings must be aligned in the same stay order")
        width = EMBEDDING_DIM if clinical_transform is not None else FEATURE_DIM
        if any(matrix.ndim != 2 or matrix.shape[1] != width or not len(matrix) for matrix in embeddings):
            raise ValueError(f"Each stay needs a nonempty (chunks, {width}) feature matrix")
        self.features = embeddings
        if clinical_transform is not None:
            clinical = clinical_transform(samples)
            self.features = [torch.cat((matrix, row.expand(len(matrix), -1)), dim=1)
                             for matrix, row in zip(embeddings, clinical)]
        self.labels = torch.tensor([sample["label"] for sample in samples], dtype=torch.float32)
        self.counts = np.asarray([len(matrix) for matrix in embeddings], dtype=np.int64)
        self.offsets = np.r_[0, self.counts.cumsum()].tolist()

    def __len__(self):
        return self.offsets[-1]

    def __getitem__(self, index):
        stay = bisect_right(self.offsets, index) - 1
        return self.features[stay][index - self.offsets[stay]], self.labels[stay]


class ChunkBatchSampler:
    """Shuffle each epoch and merge the final singleton for BatchNorm."""

    def __init__(self, size, batch_size, seed):
        self.size = size
        self.batch_size = batch_size
        self.generator = torch.Generator().manual_seed(seed)

    def __iter__(self):
        indices = torch.randperm(self.size, generator=self.generator).tolist()
        batches = [indices[i:i + self.batch_size] for i in range(0, self.size, self.batch_size)]
        if len(batches[-1]) == 1:
            last = batches.pop()
            batches[-1].extend(last)
        return iter(batches)

    def __len__(self):
        full, remainder = divmod(self.size, self.batch_size)
        return full + int(remainder > 1)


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
    epochs=10, batch_size=128, learning_rate=1e-3, seed=42, device=None, **training_options,
):
    """Build full features from the existing API's raw 3072-dimensional CLS matrices."""
    require_both_labels(train_samples, "Training")
    require_both_labels(val_samples, "Validation")
    transform = ClinicalTransform(train_samples)
    return _fit_chunk_classifier(
        ChunkDataset(train_samples, train_embeddings, transform), ChunkDataset(val_samples, val_embeddings, transform),
        transform, configs, c_values, epochs=epochs, batch_size=batch_size, learning_rate=learning_rate,
        seed=seed, device=device, **training_options,
    )


def fit_cached_mortality_classifier(
    train_samples, train_features, val_samples, val_features, clinical_transform, configs, c_values, **training_options,
):
    """Train from prebuilt 3076-dimensional features and use validation stays for selection."""
    require_both_labels(train_samples, "Training")
    require_both_labels(val_samples, "Validation")
    return _fit_chunk_classifier(
        ChunkDataset(train_samples, train_features), ChunkDataset(val_samples, val_features),
        clinical_transform, configs, c_values, **training_options,
    )


def _fit_chunk_classifier(
    train_data, val_data, clinical_transform, configs, c_values, *, epochs=10, batch_size=128,
    learning_rate=1e-3, seed=42, device=None, patience=3, max_grad_norm=1.0, selection_c=1.0,
    checkpoint_path=None,
):
    """Select the MLP using a fixed c, then calibrate c and the F1 threshold on validation."""
    configs, c_values = list(configs), list(c_values)
    if not configs or not c_values or epochs < 1 or batch_size < 2 or learning_rate <= 0:
        raise ValueError("Provide a nonempty grid, positive epochs/learning rate, and batch size >= 2")
    if any(not np.isfinite(c) or c <= 0 for c in [selection_c, *c_values]):
        raise ValueError("All c values must be finite and positive")

    device = choose_device(device)
    # Chunks are contiguous by stay in validation. The training sampler can freely shuffle them.
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
    val_labels = val_data.labels.numpy()
    search_rows = []
    best_selection_ap = -np.inf

    def stay_metrics(validation):
        probabilities = aggregate_stay_probabilities(validation.probabilities, val_data.counts, selection_c)
        return {"validation_auprc": float(average_precision_score(val_labels, probabilities))}

    for config in configs:
        torch.manual_seed(seed)
        sampler = ChunkBatchSampler(len(train_data), batch_size, seed)
        train_loader = DataLoader(train_data, batch_sampler=sampler)
        model = MortalityMLP(config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        trial = fit_binary_classifier(
            model, train_loader, val_loader, optimizer=optimizer, epochs=epochs, device=device,
            patience=patience, max_grad_norm=max_grad_norm, validation_metrics=stay_metrics,
            monitor="validation_auprc", mode="max",
        )
        ap = trial.best_metrics["validation_auprc"]
        search_rows.append(dict(**asdict(config), epoch=trial.best_epoch, c=selection_c, validation_auprc=ap))
        if ap > best_selection_ap:
            best_selection_ap = ap
            best_config, best_epoch, best_model = config, trial.best_epoch, model

    # The selected model's weights are fixed. Tune Eq. 1's c, then choose the F1 threshold.
    raw = predict_chunks(best_model, val_loader)
    best_ap = -np.inf
    for c in c_values:
        probabilities = aggregate_stay_probabilities(raw, val_data.counts, c)
        ap = float(average_precision_score(val_labels, probabilities))
        if ap > best_ap:
            best_ap, best_c, best_probabilities = ap, float(c), probabilities
    threshold, validation_f1 = best_f1_threshold(val_labels, best_probabilities)
    fit = MortalityFit(
        best_model, clinical_transform, best_config, best_epoch, best_c, threshold, best_ap, validation_f1,
        pd.DataFrame(search_rows).sort_values("validation_auprc", ascending=False, kind="stable"),
    )
    if checkpoint_path is not None:
        save_mortality_fit(fit, checkpoint_path)
    return fit


def save_mortality_fit(fit, path):
    """Save everything needed to generate the same stay predictions after reload."""
    save_checkpoint({
        "model_state_dict": {key: tensor.detach().cpu() for key, tensor in fit.model.state_dict().items()},
        "clinical_transform": fit.clinical_transform.state_dict(), "config": asdict(fit.best_config),
        "epoch": fit.epoch, "c": fit.c, "threshold": fit.threshold,
        "validation_auprc": fit.validation_auprc, "validation_f1": fit.validation_f1,
        "search_results": fit.search_results.to_dict(orient="records"),
    }, path)


def load_mortality_fit(path, device=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = MLPConfig(**checkpoint["config"])
    model = MortalityMLP(config)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(choose_device(device)).eval()
    return MortalityFit(
        model, ClinicalTransform.from_state_dict(checkpoint["clinical_transform"]), config,
        checkpoint["epoch"], checkpoint["c"], checkpoint["threshold"], checkpoint["validation_auprc"],
        checkpoint["validation_f1"], pd.DataFrame(checkpoint["search_results"]),
    )


def predict_stays(fit, samples, embeddings, batch_size=128):
    """Predict once per stay from cached full features or legacy raw CLS embeddings."""
    raw_cls = len(embeddings) > 0 and embeddings[0].shape[-1] == EMBEDDING_DIM
    dataset = ChunkDataset(samples, embeddings, fit.clinical_transform if raw_cls else None)
    raw = predict_chunks(fit.model, DataLoader(dataset, batch_size=batch_size, shuffle=False))
    probabilities = aggregate_stay_probabilities(raw, dataset.counts, fit.c)
    rows = []
    for sample, n_chunks, probability in zip(samples, dataset.counts, probabilities):
        demographics = sample.get("demographics", sample)
        rows.append(dict(
            patient_id=sample["patient_id"], visit_id=sample["visit_id"], label=sample["label"],
            chunks=n_chunks, probability=probability, prediction=int(probability >= fit.threshold),
            **{field: demographics[field] for field in [*DEMOGRAPHIC_FIELDS, "age"]},
        ))
    columns = ["patient_id", "visit_id", "label", "chunks", "probability", "prediction", *DEMOGRAPHIC_FIELDS, "age"]
    return pd.DataFrame(rows, columns=columns)


def run_mortality_experiment(
    train, val, test, *, configs, c_values, cache_dir=None, encoder_batch_size=8, device=None, **training_options,
):
    """Run the experiment from PyHealth subsets or lists of stay dictionaries."""
    train, val, test = list(train), list(val), list(test)
    require_both_labels(train, "Training")
    require_both_labels(val, "Validation")
    if not test:
        raise ValueError("No eligible test stays")
    patient_sets = [{sample["patient_id"] for sample in split} for split in (train, val, test)]
    if sum(map(len, patient_sets)) != len(set.union(*patient_sets)):
        raise ValueError("A patient appears in more than one split")

    transform, features = prepare_mortality_features(
        train, val, test, cache_dir=cache_dir, batch_size=encoder_batch_size, device=device,
    )
    fit = fit_cached_mortality_classifier(
        train, features["train"], val, features["val"], transform, configs, c_values,
        device=device, **training_options,
    )
    predictions = predict_stays(fit, test, features["test"], batch_size=training_options.get("batch_size", 128))
    return fit, predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing the four MIMIC-III CSVs")
    parser.add_argument("--tokenizer", default=TOKENIZER_NAME, help="SciBERT tokenizer name or local directory")
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--width-ratios", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--dropouts", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0, 10.0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--selection-c", type=float, default=1.0, help="Fixed c for selecting MLP architecture and epoch")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--cache-dir", type=Path, help="Optional directory for reusable 3076-dimensional feature caches")
    parser.add_argument("--checkpoint", type=Path, default=Path("mortality_best.pt"))
    parser.add_argument("--predictions-csv", type=Path, help="Optional path for the per-stay test predictions")
    parser.add_argument("--min-denominator", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda:0")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    samples = build_samples(args.data_dir, tokenizer)
    _, train, val, test = make_pyhealth_datasets(samples, seed=args.seed)
    print(f"Preparing features for {len(train):,} training, {len(val):,} validation, and {len(test):,} test stays", flush=True)
    fit, predictions = run_mortality_experiment(
        train, val, test,
        configs=[MLPConfig(*values) for values in product(args.layers, args.width_ratios, args.dropouts)],
        c_values=args.c_values, cache_dir=args.cache_dir, encoder_batch_size=args.encoder_batch_size,
        epochs=args.epochs, batch_size=args.batch_size, seed=args.seed, device=args.device,
        patience=args.patience, max_grad_norm=args.max_grad_norm, selection_c=args.selection_c,
        checkpoint_path=args.checkpoint,
    )
    print(fit.search_results.to_string(index=False))
    print(f"Validation AUPRC {fit.validation_auprc:.4f} | F1 {fit.validation_f1:.4f} | "
          f"threshold {fit.threshold:.4f} | c {fit.c:g}")
    print(f"Best checkpoint {args.checkpoint}")
    if args.predictions_csv is not None:
        args.predictions_csv.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(args.predictions_csv, index=False)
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
