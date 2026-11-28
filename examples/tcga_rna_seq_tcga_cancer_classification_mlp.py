"""TCGA cancer classification using cached BulkRNABert embeddings.

Overview
--------
This example evaluates two classification configurations using
cached 256-dimensional BulkRNABert embeddings:

1. SVM: RBF support vector machine.
2. MLP: PyHealth multilayer perceptron classifier.

Experimental Setup
------------------
Dataset:               TCGA RNA-seq cached embeddings
Total patients:        10,400
Cancer classes:        33
Training patients:     7,279
Validation patients:   1,041
Testing patients:      2,080
Patient split:         70/10/20
Random seed:           42

Model Configuration: MLP
------------------------
Embedding dimension:   256
Hidden dimension:      128
Number of layers:      2
Maximum epochs:        15
Batch size:            32
Learning rate:         0.001
Early stopping:        Patience of 5
Validation metric:     Macro F1

Model Configuration: SVM
------------------------
Kernel:                RBF
C:                     1.0
Gamma:                 Scale
Class weights:         Balanced

Test Results
------------
Metric               SVM          MLP
Test accuracy        0.7312       0.9053
Test macro F1        0.7269       0.8765
Test weighted F1     0.7428       0.8980

Validation Results
------------------
Metric               SVM          MLP
Best val macro F1    N/A          0.8650
Best epoch           N/A          13

Separate SVM validation metrics were not recorded.

Findings
--------
The MLP outperformed the RBF SVM across all three test
metrics on the cached BulkRNABert embedding dataset.

The MLP achieved a test accuracy of 0.9053 and a test
macro F1 of 0.8765, demonstrating the effectiveness of
the MLP classifier on pretrained BulkRNABert embeddings.

Related Experiments
-------------------
The accompanying example
tcga_rna_seq_tcga_cancer_classification_bulk_rna_bert_classifier.py
documents frozen, last-block, and full fine-tuning
experiments using raw RNA-seq data from 500 patients
across five cancer classes.

These experiments are reported separately because their
patient populations, input features, and evaluation
protocols differ. Their results should not be directly
compared.

Synthetic Demo
--------------
Running without --download or --data-dir uses 120 synthetic
patients across three cancer cohorts.

Run from the repository root:

    python examples/tcga_rna_seq_tcga_cancer_classification_mlp.py \
        --epochs 2 --batch-size 32 --seed 42

Synthetic experiments demonstrate pipeline functionality
rather than reproducing the reported scientific results.

Real Data Experiment
--------------------
Run from the repository root:

    python examples/tcga_rna_seq_tcga_cancer_classification_mlp.py \
        --download --epochs 15 --batch-size 32 --seed 42

Both synthetic and real-data experiments can run on CPU.
A CUDA-enabled GPU is not required.
"""

from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import SVC

from pyhealth.datasets import PatientSplit, TCGARNASeqDataset, get_dataloader
from pyhealth.metrics import multiclass_metrics_fn
from pyhealth.models import MLP
from pyhealth.tasks import TCGACancerClassification
from pyhealth.trainer import Trainer


def _write_synthetic_csv(
    root: Path,
    n_per_cohort: int = 40,
    seed: int = 0,
) -> None:
    rng = np.random.default_rng(seed)
    cohorts = ["TCGA-BRCA", "TCGA-LUAD", "TCGA-KIRC"]
    rows = []

    for ci, cohort in enumerate(cohorts):
        for i in range(n_per_cohort):
            emb = rng.standard_normal(256).astype(np.float32)

            # Add a class-specific signal to the embedding.
            emb[ci] += 3.0

            rows.append({
                "patient_id": f"{cohort}-{i:04d}",
                "cohort": cohort,
                "duration": float(rng.uniform(100, 2000)),
                "event": int(rng.random() < 0.6),
                "embedding": json.dumps(emb.tolist()),
            })

    import pandas as pd
    pd.DataFrame(rows).to_csv(root / "tcga_rna_seq.csv", index=False)


def train_and_evaluate(
    train_ds,
    test_ds,
    val_ds,
    epochs: int = 20,
    batch_size: int = 32,
    seed: int = 0,
):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)

    model = MLP(
        dataset=train_ds,
        feature_keys=["embedding"],
        label_key="cancer_type",
        mode="multiclass",
        embedding_dim=256,
        hidden_dim=128,
        n_layers=2,
    )

    trainer = Trainer(model=model, metrics=["f1_macro"], enable_logging=False)

    train_loader = get_dataloader(
        train_ds, batch_size=batch_size, shuffle=True
    )
    test_loader = get_dataloader(
        test_ds, batch_size=batch_size, shuffle=False
    )

    # trainer.train(train_loader, epochs=epochs)
    val_loader = get_dataloader(
        val_ds, batch_size=batch_size, shuffle=False
    )

    trainer.train(
        train_loader,
        val_dataloader=val_loader,
        epochs=epochs,
        monitor="f1_macro",
        monitor_criterion="max",
        patience=5,
    )

    y_true, y_prob, _ = trainer.inference(test_loader)

    metrics = multiclass_metrics_fn(
        y_true,
        y_prob,
        metrics=["accuracy", "f1_macro", "f1_weighted"],
    )

    return metrics


def evaluate_svm(train_ds, test_ds, batch_size=32):
    def collect_data(ds):
        loader = get_dataloader(
            ds, batch_size=batch_size, shuffle=False
        )
        features = []
        labels = []

        for batch in loader:
            features.append(batch["embedding"].cpu().numpy())
            labels.append(batch["cancer_type"].cpu().numpy())

        return np.concatenate(features), np.concatenate(labels)

    X_train, y_train = collect_data(train_ds)
    X_test, y_test = collect_data(test_ds)

    model = SVC(
        kernel="rbf",
        C=1.0,
        gamma="scale",
        class_weight="balanced",
    )
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "f1_weighted": f1_score(y_test, predictions, average="weighted"),
    }



def main():
    parser = argparse.ArgumentParser(description=__doc__)

    data_group = parser.add_mutually_exclusive_group()
    data_group.add_argument("--data-dir", type=Path, default=None)
    data_group.add_argument("--download", action="store_true")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=0)

    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)

        if args.data_dir is not None:
            dataset = TCGARNASeqDataset(
                root=str(args.data_dir),
                cache_dir=str(tmp_path / "cache"),
            )
        elif args.download:
            dataset = TCGARNASeqDataset.from_huggingface(
                cache_dir=str(tmp_path / "cache"),
            )
        else:
            print("Using synthetic TCGA data.")
            _write_synthetic_csv(tmp_path)
            dataset = TCGARNASeqDataset(
                root=str(tmp_path),
                cache_dir=str(tmp_path / "cache"),
            )

        task = TCGACancerClassification()

        train_ds, val_ds, test_ds = dataset.set_task(
            task,
            split=PatientSplit(
                ratios=(0.7, 0.1, 0.2),
                seed=args.seed,
            ),
        )

        print(
            f"Train: {len(train_ds)} | "
            f"Validation: {len(val_ds)} | "
            f"Test: {len(test_ds)}"
        )

        metrics = train_and_evaluate(
            train_ds=train_ds,
            test_ds=test_ds,
            val_ds=val_ds,
            epochs=args.epochs,
            batch_size=args.batch_size,
            seed=args.seed,
        )

        print("\nTest results:")
        for name, value in metrics.items():
            print(f"{name}: {float(value):.4f}")

        svm_metrics = evaluate_svm(
            train_ds,
            test_ds,
            batch_size=args.batch_size,
        )

        print("\nSVM baseline results:")
        for name, value in svm_metrics.items():
            print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()


