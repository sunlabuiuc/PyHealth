"""Example ablation study demonstrating TaskAug across configurations on PTB-XL.

Paper: Data Augmentation for Electrocardiograms (Raghu et al., 2022).

Experimental Setup:
    Constructs a lightweight synthetic dataset in a temporary directory so the
    script runs offline without requiring external downloads or missing local
    fixture paths.

Configurations Compared:
    1. single_stage_multilabel: num_stages=1 on a 3-class multi-label ECG setup.
    2. two_stage_diagnostic_scp: num_stages=2 on PTBXLDiagnosticSCPClassification.
"""

import tempfile
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from pyhealth.models import TaskAug
from pyhealth.tasks.ptbxl_71_scp import PTBXLDiagnosticSCPClassification


class _SampleListWithSchema(list):
    """Lightweight list wrapper providing input_schema and output_schema for BaseModel."""

    def __init__(self, samples, input_schema, output_schema):
        super().__init__(samples)
        self.input_schema = input_schema
        self.output_schema = output_schema


def _dict_collate(
    batch: list[tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, torch.Tensor]:
    signals = torch.stack([item[0] for item in batch])
    labels = torch.stack([item[1] for item in batch])
    return {"signal": signals, "labels": labels}


def run_ablation_config(
    name: str,
    num_stages: int,
    num_classes: int,
    lr: float = 1e-3,
    epochs: int = 2,
) -> dict[str, float]:
    """Runs a single TaskAug configuration and returns summary metrics."""
    # Create synthetic 12-lead ECG samples (batch=8, leads=12, length=250)
    signals = torch.randn(8, 12, 250)
    labels = (torch.rand(8, num_classes) > 0.7).float()
    # Guarantee at least one positive label per sample for clean metric evaluation
    labels[:, 0] = 1.0

    samples = _SampleListWithSchema(
        [{"signal": signals[i], "labels": labels[i]} for i in range(len(signals))],
        input_schema={"signal": "tensor"},
        output_schema={"labels": "multilabel"},
    )
    train_ds = TensorDataset(signals[:6], labels[:6])
    val_ds = TensorDataset(signals[6:], labels[6:])

    train_loader = DataLoader(
        train_ds, batch_size=2, shuffle=True, collate_fn=_dict_collate
    )
    val_loader = DataLoader(
        val_ds, batch_size=2, shuffle=False, collate_fn=_dict_collate
    )

    model = TaskAug(
        dataset=samples,
        feature_keys=["signal"],
        label_key="labels",
        mode="multilabel",
        num_stages=num_stages,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for _ in range(epochs):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(**batch)
            out["loss"].backward()
            optimizer.step()

    model.eval()
    val_losses = []
    with torch.no_grad():
        for batch in val_loader:
            out = model(**batch)
            if out["loss"] is not None:
                val_losses.append(float(out["loss"].item()))

    mean_val_loss = sum(val_losses) / max(len(val_losses), 1)
    return {
        "num_stages": float(num_stages),
        "num_classes": float(num_classes),
        "val_loss": mean_val_loss,
    }


def main() -> None:
    """Executes the ablation study across stage counts and diagnostic label sizes."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        scp_path = Path(tmp_dir) / "scp_statements.csv"
        pd.DataFrame(
            {
                "diagnostic": [1, 1, 1, 0],
                "description": ["Normal", "Inferior MI", "Anterior MI", "Artifact"],
            },
            index=["NORM", "IMI", "AMI", "ART"],
        ).to_csv(scp_path)

        task = PTBXLDiagnosticSCPClassification(scp_statements_path=str(scp_path))
        diag_class_count = max(1, len(task.valid_codes))

        configs = [
            ("stage1_3class", 1, 3, 1e-3),
            ("stage2_diag_scp", 2, diag_class_count, 1e-3),
        ]

        results = {}
        for name, stages, n_classes, lr in configs:
            results[name] = run_ablation_config(
                name=name,
                num_stages=stages,
                num_classes=n_classes,
                lr=lr,
                epochs=2,
            )

        print("\nAblation Comparison Summary:")
        for name, metrics in results.items():
            print(
                f"{name}: stages={int(metrics['num_stages'])}, "
                f"classes={int(metrics['num_classes'])}, "
                f"val_loss={metrics['val_loss']:.4f}"
            )
        print("TaskAug ablation study completed successfully!")


if __name__ == "__main__":
    main()
