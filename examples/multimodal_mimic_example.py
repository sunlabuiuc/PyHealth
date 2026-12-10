"""Example: Training MultimodalMIMIC on irregular vitals/labs and clinical notes.

Demonstrates PyHealth 2.0 usage of :class:`~pyhealth.models.MultimodalMIMIC`
(Zhang et al., ICML 2023) on synthetic irregular ICU time series and clinical
note embeddings for binary in-hospital mortality prediction.
"""

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient
from pyhealth.models import MultimodalMIMIC
from pyhealth.trainer import Trainer


def main() -> None:
    torch.manual_seed(42)

    samples = []
    for i in range(20):
        label = i % 2
        samples.append(
            {
                "patient_id": f"patient_{i}",
                "ts": (torch.randn(10, 17) + 0.5 * label).tolist(),
                "ts_mask": (torch.rand(10, 17) > 0.3).float().tolist(),
                "ts_tt": torch.linspace(0.05, 0.95, 10).tolist(),
                "text": (torch.randn(4, 32) + 0.3 * label).tolist(),
                "text_tt": [0.15, 0.4, 0.65, 0.9],
                "text_mask": [1.0, 1.0, 1.0, 1.0],
                "label": label,
            }
        )

    dataset = create_sample_dataset(
        samples=samples,
        input_schema={
            "ts": "tensor",
            "ts_mask": "tensor",
            "ts_tt": "tensor",
            "text": "tensor",
            "text_tt": "tensor",
            "text_mask": "tensor",
        },
        output_schema={"label": "binary"},
        dataset_name="multimodal_mimic_example",
    )

    train_ds, val_ds, test_ds = split_by_patient(dataset, [0.6, 0.2, 0.2], seed=42)
    train_loader = get_dataloader(train_ds, batch_size=4, shuffle=True)
    val_loader = get_dataloader(val_ds, batch_size=4, shuffle=False)
    test_loader = get_dataloader(test_ds, batch_size=4, shuffle=False)

    model = MultimodalMIMIC(
        dataset=dataset,
        embed_dim=32,
        embed_time=16,
        num_time_heads=4,
        num_heads=4,
        num_layers=2,
        cross_layers=2,
        tt_max=16,
        cross_method="self_cross",
        mixup_level="batch_seq",
    )

    trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"])
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=3,
        monitor="roc_auc",
    )
    print("Test metrics:", trainer.evaluate(test_loader))


if __name__ == "__main__":
    main()
