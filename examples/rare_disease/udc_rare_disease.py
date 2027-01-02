"""UDC (WWW 2025) staged rare-disease prediction example.

Demonstrates the complete three-stage UDC pipeline using PyHealth 2.0's
:class:`~pyhealth.models.UDC`, :class:`~pyhealth.models.UDCDisentangledAligner`,
and the common/rare split (``eta = 20%``) across MIMIC-III, MIMIC-IV, eICU,
or a self-contained synthetic cohort with the paper's Transformer
hyperparameters (``DIM=128``, ``HIDDEN=128``, ``DROPOUT=0.1``, ``LR=1e-3``,
``FINE_LR=1e-4``, ``BATCH=16``, ``ETA=0.20``, ``TOPK=20``).

Note:
    For simplicity this standalone script calls Stage 2 alignment without
    optional ``pcf_cond``, ``plm_cond``, or external reference tensors, so
    condition-aware calibration remains inactive while
    ``TaskAwareContrastiveLoss`` runs in self-referential mode against each
    view's detached quantized output. Without ``--use-sapbert``, random
    placeholder vectors are used in place of SapBERT PLM embeddings for smoke
    testing only, and the Stage 3 rare/common split is computed directly from
    training samples.

Usage:
    python examples/rare_disease/udc_rare_disease.py --dataset synthetic
    python examples/rare_disease/udc_rare_disease.py --dataset synthetic --use-sapbert
    python examples/rare_disease/udc_rare_disease.py --dataset mimic3 --root /path/to/mimic3
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch

from pyhealth.datasets import (
    eICUDataset,
    MIMIC3Dataset,
    MIMIC4Dataset,
    create_sample_dataset,
    get_dataloader,
    split_by_patient,
)
from pyhealth.models import UDC, UDCDisentangledAligner, extract_sapbert_embeddings
from pyhealth.tasks import (
    RareDiseaseDiagnosisEICU,
    RareDiseaseDiagnosisMIMIC3,
    RareDiseaseDiagnosisMIMIC4,
    RareDiseaseDrugRecommendationEICU,
    RareDiseaseDrugRecommendationMIMIC3,
    RareDiseaseDrugRecommendationMIMIC4,
    compute_rare_disease_metrics,
    split_common_rare_codes,
)


def _decode_raw_code_samples(
    subset: Any,
    key: str,
    vocab: Mapping[str, int],
    is_multihot: bool = False,
) -> list[dict[str, list[str]]]:
    """Recovers raw string codes per sample from a PyHealth SampleDataset subset.

    Works on both synthetic and real MIMIC/eICU subsets where ``subset[i][key]``
    contains processed token index tensors or multi-hot label vectors.
    """
    inv_vocab = {idx: code for code, idx in vocab.items()}
    special = {"<pad>", "<unk>", "<none>"}
    decoded: list[dict[str, list[str]]] = []
    for i in range(len(subset)):
        val = subset[i][key]
        codes: list[str] = []
        if isinstance(val, torch.Tensor):
            if is_multihot:
                indices = torch.nonzero(val > 0, as_tuple=False).flatten().tolist()
            else:
                indices = val.flatten().tolist()
            for idx in indices:
                code = inv_vocab.get(int(idx))
                if code is not None and code not in special:
                    codes.append(code)
        elif isinstance(val, (list, tuple)):
            for item in val:
                if isinstance(item, (int, np.integer)):
                    code = inv_vocab.get(int(item))
                else:
                    code = str(item)
                if code is not None and code not in special:
                    codes.append(code)
        decoded.append({key: codes})
    return decoded


def _build_synthetic_dataset(n_patients: int = 80) -> Any:
    rng = np.random.default_rng(42)
    common_codes = [f"C{i:02d}" for i in range(16)]
    rare_codes = [f"R{i:02d}" for i in range(4)]
    procs = [f"P{i:02d}" for i in range(10)]
    drugs = [f"D{i:02d}" for i in range(12)]

    samples: list[dict[str, Any]] = []
    for p in range(n_patients):
        n_c = int(rng.integers(2, 5))
        c_list = rng.choice(common_codes, size=n_c, replace=False).tolist()
        if p % 8 == 0:
            c_list.append(rare_codes[p % len(rare_codes)])
        y_list = rng.choice(common_codes, size=2, replace=False).tolist()
        if p % 10 == 0:
            y_list.append(rare_codes[(p // 10) % len(rare_codes)])
        samples.append(
            {
                "patient_id": f"p{p}",
                "visit_id": f"v{p}",
                "conditions": c_list,
                "procedures": rng.choice(procs, size=2, replace=False).tolist(),
                "drugs": rng.choice(drugs, size=2, replace=False).tolist(),
                "labels": y_list,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={
            "conditions": "sequence",
            "procedures": "sequence",
            "drugs": "sequence",
        },
        output_schema={"labels": "multilabel"},
        dataset_name="udc_synthetic_rare",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="UDC Rare-Disease Prediction (WWW 2025)")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "mimic3", "mimic4", "eicu"],
        default="synthetic",
    )
    parser.add_argument("--task", choices=["diag", "rec"], default="diag")
    parser.add_argument("--root", type=str, default="")
    parser.add_argument("--use-sapbert", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--drl-epochs", type=int, default=15)
    parser.add_argument("--fine-epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--fine-lr", type=float, default=1e-4)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--eta", type=float, default=0.20)
    parser.add_argument("--topk", type=int, default=20)
    args = parser.parse_args()

    task = None
    if args.dataset == "synthetic":
        sample_ds = _build_synthetic_dataset()
        label_key = "labels"
        if args.epochs == 30:
            args.epochs = 3
        if args.drl_epochs == 15:
            args.drl_epochs = 3
        if args.fine_epochs == 50:
            args.fine_epochs = 3
    else:
        if args.dataset == "mimic3":
            base_ds = MIMIC3Dataset(
                root=args.root,
                tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
            )
            task = (
                RareDiseaseDiagnosisMIMIC3(eta=args.eta)
                if args.task == "diag"
                else RareDiseaseDrugRecommendationMIMIC3(eta=args.eta)
            )
        elif args.dataset == "mimic4":
            base_ds = MIMIC4Dataset(
                ehr_root=args.root,
                ehr_tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
            )
            task = (
                RareDiseaseDiagnosisMIMIC4(eta=args.eta)
                if args.task == "diag"
                else RareDiseaseDrugRecommendationMIMIC4(eta=args.eta)
            )
        else:
            base_ds = eICUDataset(
                root=args.root,
                tables=["diagnosis", "treatment", "medication"],
            )
            task = (
                RareDiseaseDiagnosisEICU(eta=args.eta)
                if args.task == "diag"
                else RareDiseaseDrugRecommendationEICU(eta=args.eta)
            )
        sample_ds = base_ds.set_task(task)
        label_key = "labels" if args.task == "diag" else "drugs"

    train_ds, _, test_ds = split_by_patient(sample_ds, [0.7, 0.1, 0.2], seed=42)
    train_loader = get_dataloader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = get_dataloader(test_ds, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UDC(
        dataset=sample_ds,
        embedding_dim=args.dim,
        hidden_dim=args.dim,
        n_codebooks=3,
        codebook_size=64,
        temporal_model="transformer",
        num_layers=2,
        dropout=0.1,
    ).to(device)

    cond_vocab = sample_ds.input_processors["conditions"].code_vocab
    cond_emb = UDCDisentangledAligner._find_embedding_layer(model, "conditions")
    n_codes = cond_emb.num_embeddings
    if args.use_sapbert:
        inv_cond = {idx: code for code, idx in cond_vocab.items()}
        code_names = [inv_cond.get(i, "blank") for i in range(n_codes)]
        plm_table = extract_sapbert_embeddings(code_names, device=device).to(device)
    else:
        if args.dataset != "synthetic":
            print(
                "Warning: running without --use-sapbert uses random placeholder "
                "vectors in place of SapBERT PLM embeddings."
            )
        # Offline fallback: deterministic random normal vectors stand in for PLM embeddings.
        # Pass --use-sapbert to extract real SapBERT text embeddings.
        torch.manual_seed(42)
        plm_table = torch.randn(n_codes, 768, device=device)

    aligner = UDCDisentangledAligner(
        pcf_dim=args.dim,
        plm_dim=plm_table.shape[1],
        hidden_dim=args.dim,
        n_codebook=3,
        n_embeddings=64,
        dropout=0.1,
    ).to(device)

    # Stage 1: Base EHR pretraining
    opt1 = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    model.train()
    for _ in range(args.epochs):
        for batch in train_loader:
            opt1.zero_grad()
            out = model(**batch)
            out["loss"].backward()
            opt1.step()

    # Stage 2: Shared EMA codebook + condition calibration + vq_to_pcf + contrastive DRL
    opt2 = torch.optim.AdamW(aligner.parameters(), lr=args.lr)
    aligner.train()
    for _ in range(args.drl_epochs):
        opt2.zero_grad()
        drl_out = aligner(cond_emb.weight.detach(), plm_table)
        drl_out["loss"].backward()
        opt2.step()

    # Stage 3: Compute rare condition split strictly on training samples only and replace
    train_cond_samples = _decode_raw_code_samples(
        train_ds, "conditions", cond_vocab, is_multihot=False
    )
    split_info = split_common_rare_codes(train_cond_samples, label_key="conditions", eta=args.eta)
    rare_ids = [cond_vocab[c] for c in split_info["rare_codes"] if c in cond_vocab]
    if rare_ids:
        aligner.replace_rare_embeddings(model, "conditions", rare_ids, plm_table[rare_ids])

    opt3 = torch.optim.AdamW(model.parameters(), lr=args.fine_lr, weight_decay=1e-4)
    model.train()
    for _ in range(args.fine_epochs):
        for batch in train_loader:
            opt3.zero_grad()
            out = model(**batch)
            out["loss"].backward()
            opt3.step()

    # Evaluate Acc@K, Pres@K, AUPRC, AUROC using rare/common partition from training split only
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in test_loader:
            out = model(**batch)
            ys.append(out["y_true"].cpu().numpy())
            ps.append(out["y_prob"].cpu().numpy())
    y_true = np.concatenate(ys, axis=0)
    y_prob = np.concatenate(ps, axis=0)

    label_vocab = sample_ds.output_processors[label_key].label_vocab
    train_label_samples = _decode_raw_code_samples(
        train_ds, label_key, label_vocab, is_multihot=True
    )
    k_cutoffs = tuple(sorted({min(10, y_true.shape[1]), min(args.topk, y_true.shape[1])}))
    if task is not None:
        metrics = task.evaluate_rare_common(
            y_true, y_prob, train_label_samples, label_vocab, k_values=k_cutoffs
        )
    else:
        label_split = split_common_rare_codes(
            train_label_samples,
            label_key=label_key,
            eta=args.eta,
            vocab=label_vocab.keys(),
        )
        rare_mask = np.zeros(len(label_vocab), dtype=bool)
        for code, idx in label_vocab.items():
            if code in label_split["rare_codes"]:
                rare_mask[idx] = True
        metrics = compute_rare_disease_metrics(
            y_true, y_prob, rare_mask=rare_mask, k_values=k_cutoffs
        )
    for k, v in sorted(metrics.items()):
        print(f"{k}: {v:.4f}")


if __name__ == "__main__":
    main()
