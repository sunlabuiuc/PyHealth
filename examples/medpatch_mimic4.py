"""MedPatch on MIMIC-IV: in-hospital mortality and phenotyping.

Trains MedPatch (Al Jorf and Shamout, MLHC 2025) through its four stages
(unimodal encoders, token confidence, temperature calibration, confidence-
guided fusion), then its main baseline MedFuse on the same split (without
``--no-medfuse``), and reports test AUROC and AUPRC, the paper's metrics.

Paper: https://arxiv.org/abs/2508.09182
Official code: https://github.com/nyuad-cai/MedPatch

Real data (credentialed PhysioNet access to MIMIC-IV 2.2, MIMIC-CXR-JPG 2.0.0
and MIMIC-IV-Note 2.2); downloads Bio_ClinicalBERT and ImageNet ViT-B/16:

    python examples/medpatch_mimic4.py --task mortality \\
        --ehr-root /data/mimic-iv/2.2 --cxr-root /data/mimic-cxr-jpg/2.0.0 \\
        --note-root /data/mimic-iv-note/2.2

The paper's mortality task uses the time series, the image and the radiology
reports; its phenotyping task adds the discharge note. Its hyperparameters:
batch size 16, Adam, up to 100 epochs with early stopping (patience 15) on
validation AUROC, and a learning rate searched in [1e-5, 1e-3]; the official
scripts use 1e-3, the default here.

Without data paths the script runs on a small synthetic cohort with a tiny
BERT and ViT, in about a minute on a CPU, to show the pipeline end to end:

    python examples/medpatch_mimic4.py
"""

from __future__ import annotations

import argparse
import os
import tempfile

import torch
from torchvision.models import VisionTransformer

from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient
from pyhealth.models import MedFuse, MedPatch
from pyhealth.trainer import Trainer

WORDS = ["effusion", "edema", "pneumonia", "clear", "stable", "improved",
         "worse", "fever", "septic", "discharged", "home", "expired"]


def synthetic_dataset(task: str, n: int = 96, seed: int = 0):
    """Stays whose label shifts every modality a little; some modalities missing."""
    g = torch.Generator().manual_seed(seed)
    samples = []
    for i in range(n):
        label = int(torch.rand(1, generator=g) < 0.4)
        steps = int(torch.randint(24, 49, (1,), generator=g))
        has_cxr = bool(torch.rand(1, generator=g) < 0.6)
        has_rr = bool(torch.rand(1, generator=g) < 0.7)
        words = WORDS[6:] if label else WORDS[:6]
        picks = torch.randint(0, len(words), (12,), generator=g).tolist()
        noise = torch.randint(0, len(WORDS), (12,), generator=g).tolist()
        text = " ".join(words[a] if j % 3 else WORDS[b] for j, (a, b) in enumerate(zip(picks, noise)))
        sample = {
            "patient_id": f"p{i}",
            "ehr": (torch.randn(steps, 34, generator=g) + 0.1 * label).tolist(),
            "cxr": (torch.randn(3, 32, 32, generator=g) + 0.1 * label).tolist()
            if has_cxr
            else torch.zeros(3, 32, 32).tolist(),
            "cxr_mask": float(has_cxr),
            "radiology": text if has_rr else "",
        }
        if task == "mortality":
            sample["mortality"] = label
        else:
            sample["discharge"] = text
            sample["phenotypes"] = ["sepsis", "shock"] if label else ["chf"]
        samples.append(sample)
    schema = {"ehr": "tensor", "cxr": "tensor", "cxr_mask": "tensor", "radiology": "text"}
    if task == "mortality":
        output = {"mortality": "binary"}
    else:
        schema["discharge"] = "text"
        output = {"phenotypes": ("multilabel", {"labels": ["chf", "sepsis", "shock"]})}
    dataset = create_sample_dataset(
        samples=samples, input_schema=schema, output_schema=output,
        dataset_name=f"medpatch_synthetic_{task}",
    )
    return split_by_patient(dataset, [0.6, 0.2, 0.2], seed=seed)


def tiny_encoders(tmp: str):
    """A one-layer BERT over the synthetic vocabulary and a small ViT."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    path = os.path.join(tmp, "vocab.txt")
    with open(path, "w") as f:
        f.write("\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]))
    tokenizer = BertTokenizerFast(vocab_file=path)
    bert = BertModel(BertConfig(
        vocab_size=len(WORDS) + 5, hidden_size=32, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=64, max_position_embeddings=64,
    ))
    vit = VisionTransformer(
        image_size=32, patch_size=8, num_layers=2, num_heads=2,
        hidden_dim=32, mlp_dim=64,
    )
    return bert, tokenizer, vit


def mimic4_dataset(args):
    from pyhealth.datasets import MIMIC4Dataset, PatientSplit
    from pyhealth.tasks import MedPatchMortalityMIMIC4, MedPatchPhenotypingMIMIC4

    ehr_tables = ["chartevents", "labevents"]
    note_tables = ["radiology"]
    if args.task == "mortality":
        task = MedPatchMortalityMIMIC4(image_size=224)
    else:
        # The paper's four-modality setting; the discharge note leaks the labels.
        task = MedPatchPhenotypingMIMIC4(image_size=224, discharge_note=True)
        ehr_tables.append("diagnoses_icd")
        note_tables.append("discharge")
    dataset = MIMIC4Dataset(
        ehr_root=args.ehr_root, cxr_root=args.cxr_root, note_root=args.note_root,
        ehr_tables=ehr_tables, cxr_tables=["metadata"], note_tables=note_tables,
        dev=args.dev,
    )
    return dataset.set_task(
        task, split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=args.seed)
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--task", choices=["mortality", "phenotyping"], default="mortality")
    parser.add_argument("--ehr-root")
    parser.add_argument("--cxr-root")
    parser.add_argument("--note-root")
    parser.add_argument("--dev", action="store_true", help="MIMIC-IV dev subset")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-medfuse", action="store_true", help="skip the baseline")
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    real = bool(args.ehr_root and args.cxr_root and args.note_root)
    tmp = tempfile.TemporaryDirectory()
    if real:
        train, val, test = mimic4_dataset(args)
        # The official temperature tables: 48 hourly steps, or 2646 for stays.
        model = MedPatch(train, max_ehr_length=48 if args.task == "mortality" else 2646)
        epochs = args.epochs or 100
    else:
        train, val, test = synthetic_dataset(args.task, seed=args.seed)
        bert, tokenizer, vit = tiny_encoders(tmp.name)
        model = MedPatch(
            train, embed_dim=32, cxr_encoder=vit, text_encoder=bert,
            tokenizer=tokenizer, text_max_length=16,
        )
        epochs = args.epochs or 5
    print(f"Modalities: {model.modalities}")

    loaders = [
        get_dataloader(ds, batch_size=args.batch_size, shuffle=(ds is train))
        for ds in (train, val, test)
    ]
    metrics = ["roc_auc", "pr_auc"] if args.task == "mortality" else ["roc_auc_macro", "pr_auc_macro"]
    monitor = metrics[0]
    trainer = Trainer(model=model, metrics=metrics, enable_logging=False)
    patience = 15 if real else None
    for stage in ("unimodal", "confidence", "fusion"):
        model.set_stage(stage)
        print(f"\n== Stage: {stage}")
        # As the official trainer: keep the confidence stage's lowest loss.
        confidence = stage == "confidence"
        trainer.train(
            train_dataloader=loaders[0], val_dataloader=loaders[1], epochs=epochs,
            optimizer_params={"lr": args.lr},
            monitor="loss" if confidence else monitor,
            monitor_criterion="min" if confidence else "max",
            patience=patience,
        )
        if confidence:
            eces = model.calibrate(loaders[1], epochs=100 if real else 10)
            for m, ece in eces.items():
                print(f"Calibration ECE ({m}): {ece[0]:.4f} -> {min(ece):.4f}")
    results = {"MedPatch": trainer.evaluate(loaders[2])}

    if not args.no_medfuse:
        # MedFuse reads the time series and the image; it ignores the notes.
        print("\n== MedFuse")
        medfuse = MedFuse(train, cxr_pretrained=real)
        baseline = Trainer(model=medfuse, metrics=metrics, enable_logging=False)
        baseline.train(
            train_dataloader=loaders[0], val_dataloader=loaders[1], epochs=epochs,
            optimizer_params={"lr": args.lr}, monitor=monitor, patience=patience,
        )
        results["MedFuse"] = baseline.evaluate(loaders[2])

    print(f"\nTest ({args.task}):")
    for name, scores in results.items():
        print(f"  {name:<9}" + "  ".join(f"{k}={scores[k]:.3f}" for k in metrics))
    tmp.cleanup()


if __name__ == "__main__":
    main()
