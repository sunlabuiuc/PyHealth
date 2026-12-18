"""TCGA cancer classification using BulkRNABert fine-tuning.

Overview
--------
This example evaluates three fine-tuning configurations using
pretrained BulkRNABert:

1. Frozen: Train only the classification head.
2. Last-block: Train the final Transformer block and
   classification head.
3. Full: Fine-tune the pretrained encoder and classification
   head, excluding the unused language modeling head.

Experimental Setup
------------------
Dataset:               TCGA RNA-seq
Total patients:        500
Cancer classes:        5
Cancer cohorts:        BLCA, BRCA, GBMLGG, LUAD, UCEC
Patients per cohort:   100
Training patients:     350
Validation patients:   50
Testing patients:      100
Patient split:         Stratified 70/10/20
Random seed:           42

Model Configuration
-------------------
Input genes:           19,062
Expression bins:       64
Optimizer:             AdamW
Maximum epochs:        5 and 15
Batch size:            1
Learning rate:         0.0001
Gradient accumulation: 8
Gradient clipping:     1.0
Hardware:              NVIDIA A10 GPU
Precision:             BF16 mixed precision
Validation metric:     Macro F1
Checkpoint selection:  Best validation macro F1

Test Results: 5 Epochs
----------------------
Metric               Frozen       Last-block    Full
Test accuracy        0.6700       0.8900        0.9800
Test macro F1        0.6624       0.8860        0.9800
Test weighted F1     0.6624       0.8860        0.9800
Trainable params     33,541       560,645       6,022,709
Training time (s)    63.20        94.94         195.57
GPU memory (MiB)     125          265           788

Test Results: 15 Epochs
-----------------------
Metric               Frozen       Last-block    Full
Test accuracy        0.7300       0.9900        0.9800
Test macro F1        0.7322       0.9900        0.9800
Test weighted F1     0.7322       0.9900        0.9800
Trainable params     33,541       560,645       6,022,709
Training time (s)    190.92       285.95        597.36
GPU memory (MiB)     126          265           788

Validation Results: 15 Epochs
-----------------------------
Metric               Frozen       Last-block    Full
Best val macro F1    0.8042       0.9599        0.9799
Best val accuracy    0.8000       0.9600        0.9800
Best epoch           6            14            2

Training time includes validation. GPU memory represents
peak allocated CUDA memory during training and validation.

Computational Efficiency
------------------------
Compared with full fine-tuning over 15 epochs, last-block
fine-tuning achieved:

- 90.7% fewer trainable parameters.
- 52.1% reduction in total training time.
- 66.3% reduction in peak allocated GPU memory.

Findings
--------
Full fine-tuning converged faster in terms of epochs,
achieving a test macro F1 of 0.9800 after five epochs.

Increasing the training duration from 5 to 15 epochs improved
the test macro F1 of both frozen and last-block configurations,
while full fine-tuning maintained the same test performance.

After 15 epochs, last-block fine-tuning achieved comparable
test performance while requiring fewer trainable parameters,
less training time, and less GPU memory than full fine-tuning
over the same number of epochs.

Both fine-tuning configurations outperformed the frozen
encoder at both epoch budgets.

These results are based on a single split and random seed.
The small difference in test performance between last-block
and full fine-tuning does not establish statistical superiority.

The efficiency comparison is based on equal epoch budgets,
not necessarily equal time to reach a target performance.

Related Experiments
-------------------
The accompanying example
tcga_rna_seq_tcga_cancer_classification_mlp.py
documents SVM and MLP classification using cached
BulkRNABert embeddings from 10,400 patients across
33 cancer classes.

These experiments are reported separately because their
patient populations, input features, and evaluation
protocols differ. Their results should not be directly
compared.

Synthetic Demo
--------------
Running without --data uses 40 synthetic patients and a
small randomly initialized encoder. No pretrained model
or real dataset download is required.

Run from the repository root:

Frozen encoder:

    python examples/tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py \
        --mode frozen --epochs 2 --seed 42 \
        --output results/demo_frozen

Last-block fine-tuning:

    python examples/tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py \
        --mode last_block --epochs 2 --seed 42 \
        --output results/demo_last_block

Full fine-tuning:

    python examples/tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py \
        --mode full --epochs 2 --seed 42 \
        --output results/demo_full

All synthetic configurations can run on CPU without
requiring a CUDA GPU.

Synthetic experiments demonstrate pipeline functionality
rather than reproducing the reported scientific results.

Real Data Experiment
--------------------
Real-data fine-tuning requires a CUDA-enabled GPU with
BF16 support. The pretrained model was tested with
transformers==4.57.6.

Prepare the TCGA inputs from the repository root:

    python examples/prepare_tcga_finetuning.py \
        --per-cohort 100 --seed 42 \
        --output data/tcga_tokens.npz

Run this example with the following arguments:

python examples/tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py \
    --data data/tcga_tokens.npz \
    --mode last_block --epochs 15 \
    --batch-size 1 --seed 42 \
    --output results/last_block_15

Repeat with --mode frozen or --mode full and adjust
--epochs to evaluate the remaining configurations.
Use a separate output directory for each experiment.

Each run saves evaluation metrics, patient splits, training
history, and the best validation checkpoint.
"""

import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.bulk_rna_bert_classifier import BulkRNABertClassifier


class TinyAttention(nn.Module):
    """Small, offline attention fixture with the checkpoint's projection API."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.num_heads = 2
        self.key_size = self.value_size = dim // self.num_heads
        self.w_q, self.w_k, self.w_v = (nn.Linear(dim, dim) for _ in range(3))
        self.output = nn.Linear(dim, dim)


class TinyBlock(nn.Module):
    """Minimal pre-normalized residual attention block for synthetic checks."""

    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.mha = TinyAttention(dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, 16), nn.GELU(), nn.Linear(16, dim))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        z = self.norm1(x)
        x = x + self.mha(z, z, z)["embeddings"]
        return {"embeddings": x + self.ffn(self.norm2(x))}


class TinyEncoder(nn.Module):
    """Random four-block encoder, for tests only; never used for real data."""

    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(n_genes=12, n_expressions_bins=8, embed_dim=8,
                                      use_gene_embedding=True, project_gene_embedding=True)
        self.expression_embedding_layer = nn.Embedding(8, 8)
        self.gene_embedding_layer = nn.Embedding(12, 4)
        self.fc_gene_embedding = nn.Linear(4, 8)
        self.transformer_layers = nn.ModuleList([TinyBlock() for _ in range(4)])
        self.lm_head = nn.Linear(8, 8)


def make_dataset(ids: np.ndarray, labels: np.ndarray, patients: np.ndarray,
                 indices: np.ndarray, classes: list[str]):
    """Create raw-token samples with a fixed, common label vocabulary.

    This path constructs samples directly and bypasses set_task().
    The registered TCGACancerClassification task uses cached embeddings,
    and no registered task currently supplies raw tokens to BulkRNABertClassifier.
    """
    samples = [{"patient_id": str(patients[i]), "input_ids": ids[i].tolist(),
                "cancer_type": str(labels[i])} for i in indices]
    return create_sample_dataset(
        samples=samples, input_schema={"input_ids": "tensor"},
        output_schema={"cancer_type": ("multiclass", {"labels": classes})},
        dataset_name="TCGA", task_name="TCGACancerClassification",
    )


def evaluate(model: BulkRNABertClassifier, loader, device: torch.device,
             classes: list[str]) -> dict[str, float]:
    """Evaluate one partition without retaining gradients."""
    model.eval()
    predictions, targets = [], []
    with torch.no_grad():
        for batch in loader:
            with amp_context(device):
                out = model(**batch)
            predictions.extend(out["y_prob"].argmax(-1).cpu().tolist())
            targets.extend(out["y_true"].cpu().tolist())
    indices = list(range(len(classes)))
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "f1_macro": float(f1_score(targets, predictions, labels=indices,
                                   average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(targets, predictions, labels=indices,
                                      average="weighted", zero_division=0)),
    }


def amp_context(device: torch.device):
    """Use BF16 on the A10, FP32 for CPU synthetic tests."""
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" else nullcontext())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--mode", choices=["last_block", "full", "frozen"],
                        default="last_block")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accumulation", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.accumulation) < 1:
        parser.error("epochs, batch size and accumulation must be positive")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    if args.data:
        with np.load(args.data, allow_pickle=False) as data:
            ids, labels, patients = data["input_ids"], data["labels"], data["patient_ids"]
            revision = str(data["revision"].item())
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Real training requires a CUDA GPU with BF16 support.")
        if ids.ndim != 2 or ids.shape[1] != 19062 or ids.min() < 0 or ids.max() >= 64:
            raise ValueError("Invalid BulkRNABert expression token matrix.")
        encoder = None
        device = torch.device("cuda")
    else:
        torch.set_num_threads(1)
        ids = rng.integers(0, 8, size=(40, 12))
        labels = np.repeat(["A", "B"], 20)
        ids[:20, :4] = 0
        ids[20:, :4] = 7
        patients = np.array([f"synthetic-{i}" for i in range(40)])
        encoder, revision = TinyEncoder(), "synthetic"
        device = torch.device("cpu")
        print("SYNTHETIC SMOKE TEST — not a scientific result.", flush=True)
    if len(ids) != len(labels) or len(ids) != len(patients):
        raise ValueError("Inconsistent patient, label and input lengths.")
    if len(set(patients)) != len(patients):
        raise ValueError("Duplicate patient IDs are not allowed.")
    classes = sorted(set(labels.tolist()))
    train, rest = train_test_split(np.arange(len(ids)), test_size=round(0.3 * len(ids)),
                                   random_state=args.seed, stratify=labels)
    val, test = train_test_split(rest, test_size=round(0.2 * len(ids)), random_state=args.seed,
                                stratify=labels[rest])
    partitions = {"train": train, "val": val, "test": test}
    for name, indices in partitions.items():
        if set(labels[indices]) != set(classes):
            raise ValueError(f"{name} is missing a cancer class.")
    pd.DataFrame([{"patient_id": patients[i], "cancer_type": labels[i], "split": name}
                  for name, indices in partitions.items() for i in indices]).to_csv(
        args.output / "splits.csv", index=False)
    datasets = {name: make_dataset(ids, labels, patients, ix, classes)
                for name, ix in partitions.items()}
    loaders = {name: get_dataloader(ds, batch_size=args.batch_size,
                                    shuffle=name == "train", seed=args.seed)
               for name, ds in datasets.items()}
    # Reset immediately before creating the head so all modes use the same seed.
    torch.manual_seed(args.seed)
    model = BulkRNABertClassifier(datasets["train"], finetune_mode=args.mode,
                                  revision=revision, encoder=encoder).to(device)
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    print("Trainable parameter names:", [name for name, _ in trainable], flush=True)
    count = sum(p.numel() for _, p in trainable)
    print(f"Trainable parameters: {count:,}", flush=True)
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=args.lr)
    best, history = -1.0, []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    start = time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running, seen = 0.0, 0
        steps = len(loaders["train"])
        for i, batch in enumerate(loaders["train"]):
            group_start = (i // args.accumulation) * args.accumulation
            group_size = min(args.accumulation, steps - group_start)
            with amp_context(device):
                out = model(**batch)
                loss = out["loss"]
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            (loss / group_size).backward()
            n = out["y_true"].numel()
            running += loss.item() * n
            seen += n
            if (i + 1) % args.accumulation == 0 or i + 1 == steps:
                torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0,
                                              error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        metrics = evaluate(model, loaders["val"], device, classes)
        entry = {"epoch": epoch + 1, "train_loss": running / seen, **metrics}
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if metrics["f1_macro"] > best:
            best = metrics["f1_macro"]
            torch.save({"model": model.state_dict(), "classes": classes,
                        "mode": args.mode, "revision": revision},
                       args.output / "best.pt")
    if device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    peak = torch.cuda.max_memory_allocated() if device.type == "cuda" else None
    checkpoint = torch.load(args.output / "best.pt", map_location=device,
                            weights_only=True)
    model.load_state_dict(checkpoint["model"])
    result = {"mode": args.mode, "synthetic": args.data is None,
              "seed": args.seed, "revision": revision, "classes": classes,
              "epochs": args.epochs, "learning_rate": args.lr,
              "batch_size": args.batch_size, "accumulation": args.accumulation,
              "trainable_parameters": count, "train_seconds_including_validation": seconds,
              "peak_cuda_allocated_bytes": peak,
              "split_sizes": {name: len(ix) for name, ix in partitions.items()},
              "test": evaluate(model, loaders["test"], device, classes), "history": history}
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
