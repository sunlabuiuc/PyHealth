"""Cross-coding-system EHR transfer with LLMCodeTransfer.

Demonstrates training ``LLMCodeTransfer`` on a source coding system (e.g., ICD-9)
via PyHealth's standard ``Trainer`` and transferring zero-shot to an unseen target
coding system (e.g., ICD-10 / OMOP) without retraining.

Reference:
    Kirchler et al., "Transferring EHR predictors across coding systems via
    large language model embeddings", npj Digital Medicine (2026).
    https://doi.org/10.1038/s41746-026-02363-5
"""

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient
from pyhealth.models import LLMCodeTransfer, build_llm_code_embeddings
from pyhealth.trainer import Trainer


def _synthetic_semantic_encoder(texts: list[str]) -> np.ndarray:
    """Deterministic toy text encoder mapping clinical keywords to 8-D vectors.

    In real workflows, replace this function with any OpenAI, HuggingFace, or
    SentenceTransformers batch embedding call.
    """
    cardiac_kw = ("hypertension", "coronary", "heart", "cardiac", "angina")
    respiratory_kw = ("pneumonia", "asthma", "copd", "respiratory", "bronchitis")
    vecs = np.zeros((len(texts), 8), dtype=np.float32)
    for i, text in enumerate(texts):
        lower = text.lower()
        if any(k in lower for k in cardiac_kw):
            vecs[i, :4] = 1.0
        elif any(k in lower for k in respiratory_kw):
            vecs[i, 4:] = 1.0
        else:
            vecs[i] = 0.1
    return vecs


def main() -> None:
    torch.manual_seed(0)

    icd9_descriptions = {
        "401.9": "Unspecified essential hypertension",
        "414.01": "Coronary atherosclerosis of native coronary artery",
        "428.0": "Congestive heart failure unspecified",
        "486": "Pneumonia organism unspecified",
        "493.90": "Asthma unspecified",
        "496": "Chronic airway obstruction COPD",
    }
    icd10_descriptions = {
        "I10": "Essential (primary) hypertension",
        "I25.10": "Atherosclerotic heart disease without angina pectoris",
        "I50.9": "Heart failure unspecified",
        "J18.9": "Pneumonia unspecified organism",
        "J45.909": "Unspecified asthma uncomplicated",
        "J44.9": "Chronic obstructive pulmonary disease unspecified",
    }

    icd9_embs = build_llm_code_embeddings(
        icd9_descriptions.keys(),
        encoder_fn=_synthetic_semantic_encoder,
        code_descriptions=icd9_descriptions,
        normalize=True,
    )
    icd10_embs = build_llm_code_embeddings(
        icd10_descriptions.keys(),
        encoder_fn=_synthetic_semantic_encoder,
        code_descriptions=icd10_descriptions,
        normalize=True,
    )

    # Build a small ICD-9 source dataset (label=1 for cardiac history, 0 for respiratory)
    cardiac_icd9 = ["401.9", "414.01", "428.0"]
    resp_icd9 = ["486", "493.90", "496"]
    source_samples = []
    for i in range(40):
        pos = i % 2 == 0
        codes = cardiac_icd9 if pos else resp_icd9
        source_samples.append(
            {
                "patient_id": f"src_{i}",
                "codes": codes[: 2 + (i % 2)],
                "label": int(pos),
            }
        )

    source_ds = create_sample_dataset(
        samples=source_samples,
        input_schema={"codes": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="icd9_source_demo",
    )
    train_ds, val_ds, _ = split_by_patient(source_ds, [0.75, 0.25, 0.0], seed=42)
    train_loader = get_dataloader(train_ds, batch_size=8, shuffle=True)
    val_loader = get_dataloader(val_ds, batch_size=8, shuffle=False)

    model = LLMCodeTransfer(
        dataset=source_ds,
        code_embeddings=icd9_embs,
        embed_dim=16,
        depth=2,
        num_heads=4,
    )
    trainer = Trainer(model=model, metrics=["roc_auc", "accuracy"])
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=15,
        optimizer_params={"lr": 5e-3},
        monitor="roc_auc",
    )

    # Zero-shot transfer to ICD-10 without retraining on target labels
    cardiac_icd10 = ["I10", "I25.10", "I50.9"]
    resp_icd10 = ["J18.9", "J45.909", "J44.9"]
    target_samples = [
        {
            "patient_id": f"tgt_{i}",
            "codes": (cardiac_icd10 if i % 2 == 0 else resp_icd10)[: 2 + (i % 2)],
            "label": int(i % 2 == 0),
        }
        for i in range(20)
    ]
    target_ds = create_sample_dataset(
        samples=target_samples,
        input_schema={"codes": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="icd10_target_demo",
    )
    target_model = model.transfer_to_dataset(target_ds, icd10_embs)
    target_loader = get_dataloader(target_ds, batch_size=8, shuffle=False)
    zero_shot_metrics = Trainer(
        model=target_model, metrics=["roc_auc", "accuracy"]
    ).evaluate(target_loader)
    print(f"Zero-shot ICD-9 -> ICD-10 metrics: {zero_shot_metrics}")


if __name__ == "__main__":
    main()
