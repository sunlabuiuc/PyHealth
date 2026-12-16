"""EBCL pretraining context-length ablation for ICU LOS prediction.

Contributors:
    Benjamin Bachrach (bbachrach3@gatech.edu)
    Kanzah Jamil (kjamil3@gatech.edu)

Paper:
    Event-Based Contrastive Learning for Medical Time Series.
    https://arxiv.org/abs/2312.10308

This example demonstrates contrastive pretraining and supervised
fine-tuning using synthetic event-centered observations.

Real MIMIC-IV experimental results are documented separately in
mimic4_los_ebcl_results.md.
"""

import random

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import EBCL

# Experiment configuration
SEED = 42
PRETRAIN_CONTEXTS = [32, 128, 512]
DOWNSTREAM_CONTEXT = 512
PRETRAIN_BATCH_SIZE = 16
DOWNSTREAM_BATCH_SIZE = 8
LEARNING_RATE = 3e-4

# Reduced training settings for the runnable synthetic example.
PRETRAIN_EPOCHS = 5
FINETUNE_EPOCHS = 5

# Transfer the pretrained encoder and PRE projection.
ENCODER_PREFIXES = (
    "date_embedder.",
    "cont_value_embedder.",
    "cat_value_embedder.",
    "variable_embedder.",
    "encoder.",
    "attention.",
    "pre_projection.",
)


def set_seed(seed):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)



def create_synthetic_samples(n_samples, seed):
    """Generate paired synthetic PRE and POST observations."""
    rng = np.random.default_rng(seed)
    samples = []

    for i in range(n_samples):
        label = i % 2
        severity = rng.normal(loc=0.5 * label, scale=1.0)

        pre = {
            "cont": {
                "date": np.linspace(-1, -0.01, 512).tolist(),
                "variable": rng.integers(0, 370, 512).tolist(),
                "value": rng.normal(severity, 1, 512).tolist(),
            },
            "cat": {"date": [], "variable": [], "value": []},
        }

        post = {
            "cont": {
                "date": np.linspace(0.01, 1, 512).tolist(),
                "variable": rng.integers(0, 370, 512).tolist(),
                "value": rng.normal(severity, 1, 512).tolist(),
            },
            "cat": {"date": [], "variable": [], "value": []},
        }

        samples.append({
            "patient_id": f"patient_{seed}_{i}",
            "record_id": f"event_{seed}_{i}",
            "pre": pre,
            "post": post,
            "label": label,
        })

    return samples


def truncate_context(observations, context_length, side):
    """Select observations closest to the index event."""
    if side == "pre":
        selection = slice(-context_length, None)
    elif side == "post":
        selection = slice(None, context_length)
    else:
        raise ValueError("side must be 'pre' or 'post'")

    return {
        group: {
            key: values[selection]
            for key, values in data.items()
        }
        for group, data in observations.items()
    }


def collate_samples(samples):
    """Convert a list of samples into a batch dictionary."""
    return {
        key: [sample[key] for sample in samples]
        for key in samples[0]
    }


def create_model(dataset, context_length):
    """Initialize the PyHealth EBCL model."""
    return EBCL(
        dataset=dataset,
        n_variable=370,
        n_cat_value=1,
        embed_size=32,
        seq_len=context_length,
        dim_feedforward=128,
        projection_dim=32,
        nhead=4,
        num_layers=2,
        dropout=0.5,
    )


def pretrain_model(model, samples, context_length):
    """Pretrain EBCL using paired PRE and POST observations."""
    pretrain_samples = [
        {
            "patient_id": sample["patient_id"],
            "pre": truncate_context(
                sample["pre"], context_length, "pre"
            ),
            "post": truncate_context(
                sample["post"], context_length, "post"
            ),
        }
        for sample in samples
    ]

    loader = DataLoader(
        pretrain_samples,
        batch_size=PRETRAIN_BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        collate_fn=collate_samples,
        generator=torch.Generator().manual_seed(SEED),
    )

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    model.train()

    for epoch in range(PRETRAIN_EPOCHS):
        total_loss = 0.0
        num_batches = 0

        for batch in loader:
            if len(set(batch["patient_id"])) < 2:
                continue

            optimizer.zero_grad(set_to_none=True)

            output = model.pretrain_forward(
                pre=batch["pre"],
                post=batch["post"],
                patient_id=batch["patient_id"],
            )

            loss = output["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite pretraining loss")

            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        if num_batches == 0:
            raise RuntimeError("No valid pretraining batches")

        print(
            f"Context {context_length} | "
            f"Pretraining epoch {epoch + 1}/{PRETRAIN_EPOCHS} | "
            f"Loss: {total_loss / num_batches:.4f}"
        )

    return model



def transfer_encoder(pretrained_model, downstream_model):
    """Transfer pretrained encoder and PRE projection weights."""
    source = pretrained_model.state_dict()
    target = downstream_model.state_dict()

    for name in target:
        if name.startswith(ENCODER_PREFIXES):
            if name not in source:
                raise KeyError(f"Missing pretrained parameter: {name}")

            if source[name].shape != target[name].shape:
                raise ValueError(f"Parameter shape mismatch: {name}")

            target[name] = source[name].detach().clone()

    downstream_model.load_state_dict(target, strict=True)

    return downstream_model


def create_supervised_loader(samples, shuffle=False):
    """Create a loader using the fixed downstream context."""
    supervised_samples = [
        {
            "patient_id": sample["patient_id"],
            "record_id": sample["record_id"],
            "pre": truncate_context(
                sample["pre"], DOWNSTREAM_CONTEXT, "pre"
            ),
            "label": sample["label"],
        }
        for sample in samples
    ]

    return DataLoader(
        supervised_samples,
        batch_size=DOWNSTREAM_BATCH_SIZE,
        shuffle=shuffle,
        collate_fn=collate_samples,
        generator=torch.Generator().manual_seed(SEED),
    )


def finetune_model(model, samples):
    """Train the model for binary LOS prediction."""
    loader = create_supervised_loader(samples, shuffle=True)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE
    )

    model.train()

    for epoch in range(FINETUNE_EPOCHS):
        total_loss = 0.0
        total_samples = 0

        for batch in loader:
            optimizer.zero_grad(set_to_none=True)

            output = model(**batch)
            loss = output["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite supervised loss")

            loss.backward()
            optimizer.step()

            batch_size = len(batch["label"])
            total_loss += loss.item() * batch_size
            total_samples += batch_size

        print(
            f"Supervised epoch {epoch + 1}/{FINETUNE_EPOCHS} | "
            f"Loss: {total_loss / total_samples:.4f}"
        )

    return model



def evaluate_model(model, samples):
    """Evaluate downstream predictions on held-out samples."""
    loader = create_supervised_loader(samples)
    model.eval()

    labels = []
    probabilities = []

    with torch.no_grad():
        for batch in loader:
            output = model(**batch)

            labels.extend(
                output["y_true"].cpu().reshape(-1).tolist()
            )
            probabilities.extend(
                output["y_prob"].cpu().reshape(-1).tolist()
            )

    predictions = (np.asarray(probabilities) >= 0.5).astype(int)

    return {
        "auroc": roc_auc_score(labels, probabilities),
        "auprc": average_precision_score(labels, probabilities),
        "accuracy": accuracy_score(labels, predictions),
    }


def main():
    """Compare supervised and contrastively pretrained EBCL models."""
    set_seed(SEED)
    torch.set_num_threads(2)

    # Independent synthetic training and test cohorts.
    train_samples = create_synthetic_samples(64, SEED)
    test_samples = create_synthetic_samples(32, SEED + 1)

    dataset = create_sample_dataset(
        samples=[
            {
                "patient_id": sample["patient_id"],
                "record_id": sample["record_id"],
                "pre": sample["pre"],
                "label": sample["label"],
            }
            for sample in train_samples
        ],
        input_schema={"pre": "raw"},
        output_schema={"label": "binary"},
    )

    results = {}

    # Supervised baseline without contrastive pretraining.
    print("\nSupervised baseline")
    set_seed(SEED)

    baseline = create_model(dataset, DOWNSTREAM_CONTEXT)
    baseline = finetune_model(baseline, train_samples)
    results["Supervised"] = evaluate_model(baseline, test_samples)

    # Ablation: vary pretraining context only.
    for context_length in PRETRAIN_CONTEXTS:
        print(f"\nEBCL context length: {context_length}")
        set_seed(SEED)

        pretrained = create_model(dataset, context_length)
        pretrained = pretrain_model(
            pretrained, train_samples, context_length
        )

        set_seed(SEED)
        downstream = create_model(dataset, DOWNSTREAM_CONTEXT)
        downstream = transfer_encoder(pretrained, downstream)
        downstream = finetune_model(downstream, train_samples)

        results[f"EBCL-{context_length}"] = evaluate_model(
            downstream, test_samples
        )

    print("\nSynthetic ablation results")
    print(f"{'Model':<16}{'AUROC':>10}{'AUPRC':>10}{'Accuracy':>10}")

    for name, metrics in results.items():
        print(
            f"{name:<16}"
            f"{metrics['auroc']:>10.4f}"
            f"{metrics['auprc']:>10.4f}"
            f"{metrics['accuracy']:>10.4f}"
        )


if __name__ == "__main__":
    main()