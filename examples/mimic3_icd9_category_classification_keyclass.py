"""KeyClass Weak Supervision & Ablation Study on MIMIC-III Clinical Notes.

Reproduces KeyClass ("Classifying Unstructured Clinical Notes via Automatic
Weak Supervision", Gao et al., MLHC 2022) using PyHealth's ``KeyClass`` model
and ``MIMIC3ICD9CategoryClassification`` task.

By default, runs on a synthetic clinical note corpus (containing realistic
clinical negation cases such as "denies chest pain") so the script executes
in seconds without PhysioNet credentials. Pass ``--mimic3-root`` to run on
the full MIMIC-III v1.4 dataset.

Novel Ablations Implemented:
    1. Clinical Negation Filter (``use_negation_filter=False`` vs ``True``):
       Measures whether NegEx-style negation filtering curbs false-positive
       labeling function hits on negated clinical findings.
    2. Label Aggregation (``majority_vote`` vs ``generative``):
       Compares unweighted majority voting against EM generative data
       programming.
    3. Encoder Choice (``--encoders``):
       Supports comparing general-domain encoders (e.g., ``roberta-base``)
       against biomedical encoders (e.g., ``emilyalsentzer/Bio_ClinicalBERT``).

Observed Results (MIMIC-III v1.4, ``--max-samples 500 --epochs 3``):
    - ``roberta-base | MV + NoNeg``:       Micro-F1 0.0358, Prec 0.5714, Rec 0.0185
    - ``roberta-base | Gen + NoNeg``:      Micro-F1 0.0357, Prec 0.5217, Rec 0.0185
    - ``roberta-base | Gen + NegEx``:      Micro-F1 0.0363, Prec 1.0000, Rec 0.0185
    - ``Bio_ClinicalBERT | MV + NoNeg``:   Micro-F1 0.2280, Prec 0.3772, Rec 0.1633
    - ``Bio_ClinicalBERT | Gen + NoNeg``:  Micro-F1 0.1374, Prec 0.2810, Rec 0.0909
    - ``Bio_ClinicalBERT | Gen + NegEx``:  Micro-F1 0.0446, Prec 0.2353, Rec 0.0247

    Key takeaway: ``Bio_ClinicalBERT`` outperforms ``roberta-base`` by >6x
    Micro-F1, and NegEx increases precision on ``roberta-base`` (0.52 -> 1.00)
    at the expense of lower recall on small-sample splits.

Usage:
    # Fast synthetic run (no credentials needed):
    python examples/mimic3_icd9_category_classification_keyclass.py

    # Full MIMIC-III v1.4 run:
    python examples/mimic3_icd9_category_classification_keyclass.py \\
        --mimic3-root /path/to/mimiciii/1.4 \\
        --encoders roberta-base emilyalsentzer/Bio_ClinicalBERT \\
        --epochs 3
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import tempfile

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from pyhealth.datasets import (
    MIMIC3Dataset,
    SampleDataset,
    create_sample_dataset,
)
from pyhealth.models import KeyClass
from pyhealth.tasks import MIMIC3ICD9CategoryClassification

DEFAULT_TINY_ENCODER = "hf-internal-testing/tiny-random-bert"

SYNTHETIC_DESCRIPTIONS = {
    "Circulatory system": (
        "heart failure coronary artery disease hypertension angina chest pain"
    ),
    "Respiratory system": (
        "pneumonia asthma dyspnea cough pulmonary infiltrate hypoxia"
    ),
    "Endocrine, nutritional and metabolic": (
        "diabetes mellitus hyperglycemia insulin ketoacidosis obesity"
    ),
}

MIMIC3_DESCRIPTIONS = {
    "Infectious & parasitic": "sepsis bacteremia infection viral fungal",
    "Neoplasms": "cancer carcinoma tumor malignancy lymphoma leukemia",
    "Endocrine, nutritional and metabolic": (
        "diabetes mellitus hyperglycemia hypothyroidism electrolyte"
    ),
    "Blood & blood-forming organs": "anemia thrombocytopenia coagulopathy",
    "Mental disorders": "depression anxiety delirium dementia substance abuse",
    "Nervous system": "stroke seizure encephalopathy neuropathy headache",
    "Sense organs": "cataract glaucoma otitis retinopathy vision",
    "Circulatory system": (
        "heart failure coronary artery disease hypertension atrial fibrillation"
    ),
    "Respiratory system": (
        "pneumonia respiratory failure copd asthma dyspnea pleural effusion"
    ),
    "Digestive system": (
        "gastrointestinal bleed cirrhosis pancreatitis bowel obstruction"
    ),
    "Genitourinary system": (
        "acute kidney injury renal failure urinary tract infection"
    ),
    "Pregnancy & childbirth complications": (
        "pregnancy delivery cesarean preeclampsia obstetric"
    ),
    "Skin & subcutaneous tissue": "cellulitis ulcer abscess dermatitis",
    "Musculoskeletal system & connective tissue": (
        "arthritis fracture osteoporosis back pain gout"
    ),
    "Congenital anomalies": "congenital malformation septal defect anomaly",
    "Perinatal period conditions": "neonatal newborn prematurity jaundice",
    "Injury and poisoning": "trauma fracture laceration overdose poisoning",
    "External causes of injury": "fall motor vehicle accident adverse effect",
    "Supplementary": "follow up screening vaccination history prophylaxis",
}


@dataclass
class AblationConfig:
    """Configuration for a single KeyClass ablation run."""

    name: str
    model_name: str
    use_negation_filter: bool
    aggregation: str


def build_synthetic_dataset(n_per_class: int = 12) -> SampleDataset:
    """Builds a synthetic clinical note dataset with negation cases."""
    templates = [
        (
            "Patient presents with acute chest pain, hypertension, and "
            "coronary artery disease. Denies cough or dyspnea.",
            ["Circulatory system"],
        ),
        (
            "Admitted for shortness of breath, productive cough, and "
            "pulmonary infiltrate consistent with pneumonia. No chest pain.",
            ["Respiratory system"],
        ),
        (
            "Poorly controlled diabetes mellitus with hyperglycemia and "
            "elevated A1C requiring insulin adjustment. Denies chest pain.",
            ["Endocrine, nutritional and metabolic"],
        ),
        (
            "CHF exacerbation with chest pain and concurrent pneumonia with "
            "hypoxia and dyspnea.",
            ["Circulatory system", "Respiratory system"],
        ),
    ]
    samples = []
    idx = 0
    for _ in range(n_per_class):
        for text, cats in templates:
            samples.append(
                {
                    "patient_id": f"p_{idx}",
                    "text": text,
                    "categories": cats,
                }
            )
            idx += 1

    return create_sample_dataset(
        samples=samples,
        input_schema={"text": "text"},
        output_schema={"categories": "multilabel"},
        dataset_name="synthetic_mimic3_notes",
        in_memory=True,
    )


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    """Computes Micro-F1, Macro-F1, Precision, and Recall."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "micro_f1": float(
            f1_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true, y_pred, average="macro", zero_division=0)
        ),
        "precision": float(
            precision_score(y_true, y_pred, average="micro", zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, average="micro", zero_division=0)
        ),
    }


def run_ablation(
    dataset: SampleDataset,
    cfg: AblationConfig,
    class_descriptions: dict[str, str] | None,
    epochs: int,
    batch_size: int,
    lr: float,
    max_samples: int | None = None,
) -> dict[str, float]:
    """Trains KeyClass with weak supervision and evaluates on held-out notes."""
    torch.manual_seed(42)
    n_total = len(dataset)
    if max_samples is not None:
        n_total = min(n_total, max_samples)
    split = int(0.75 * n_total)

    train_texts = [dataset[i]["text"] for i in range(split)]
    test_texts = [dataset[i]["text"] for i in range(split, n_total)]
    y_test = torch.stack(
        [dataset[i]["categories"] for i in range(split, n_total)]
    ).numpy()

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )
    model = KeyClass(
        dataset=dataset,
        model_name=cfg.model_name,
        class_descriptions=class_descriptions,
        top_k_keywords=10,
        min_keyword_freq=2,
        use_negation_filter=cfg.use_negation_filter,
        aggregation=cfg.aggregation,
        max_length=256,
    ).to(device)

    ws_stats = model.fit_weak_supervision(
        texts=train_texts,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
    )

    model.eval()
    with torch.no_grad():
        probs = []
        for start in range(0, len(test_texts), batch_size):
            batch = test_texts[start : start + batch_size]
            probs.append(model(text=batch)["y_prob"].cpu())
        y_prob = torch.cat(probs, dim=0).numpy()

    metrics = evaluate_predictions(y_test, y_prob)
    metrics["lf_coverage"] = ws_stats["lf_coverage"]
    metrics["num_lfs"] = float(ws_stats["num_lfs"])
    return metrics


def build_offline_tiny_bert(save_dir: str) -> str:
    """Creates a tiny local BERT encoder for offline synthetic runs."""
    vocab_tokens = [
        "[PAD]", "[UNK]", "[CLS]", "[SEP]",
        "patient", "presents", "with", "acute", "chest", "pain",
        "hypertension", "coronary", "artery", "disease", "denies",
        "cough", "or", "dyspnea", "admitted", "for", "shortness",
        "of", "breath", "productive", "pulmonary", "infiltrate",
        "consistent", "pneumonia", "no", "poorly", "controlled",
        "diabetes", "mellitus", "hyperglycemia", "elevated", "a1c",
        "requiring", "insulin", "adjustment", "chf", "exacerbation",
        "concurrent", "hypoxia", "heart", "failure", "angina",
        "asthma", "ketoacidosis", "obesity", "and",
    ]
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=128,
    )
    tokenizer.save_pretrained(save_dir)
    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=128,
    )
    BertModel(config).save_pretrained(save_dir)
    return save_dir


def main() -> None:
    """Runs the KeyClass ablation study."""
    parser = argparse.ArgumentParser(
        description="KeyClass Weak Supervision Ablation Study"
    )
    parser.add_argument(
        "--mimic3-root",
        type=str,
        default=None,
        help="Path to MIMIC-III v1.4 directory (uses synthetic if omitted).",
    )
    parser.add_argument(
        "--encoders",
        nargs="+",
        default=[DEFAULT_TINY_ENCODER],
        help="HuggingFace encoder(s) to compare.",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use a local tiny BERT encoder with no network access.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional cap on number of samples for fast runs.",
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-5)
    args = parser.parse_args()

    tmpdir = None
    encoders = args.encoders
    if args.offline:
        tmpdir = tempfile.TemporaryDirectory()
        encoders = [build_offline_tiny_bert(tmpdir.name)]

    if args.mimic3_root:
        base_ds = MIMIC3Dataset(
            root=args.mimic3_root,
            tables=["diagnoses_icd", "noteevents"],
        )
        dataset = base_ds.set_task(
            MIMIC3ICD9CategoryClassification(max_words=512)
        )
        descriptions = MIMIC3_DESCRIPTIONS
    else:
        dataset = build_synthetic_dataset()
        descriptions = SYNTHETIC_DESCRIPTIONS

    configs = []
    for enc in encoders:
        short = "tiny-local-bert" if args.offline else enc.split("/")[-1]
        configs.extend(
            [
                AblationConfig(
                    name=f"{short} | MV + NoNeg",
                    model_name=enc,
                    use_negation_filter=False,
                    aggregation="majority_vote",
                ),
                AblationConfig(
                    name=f"{short} | Gen + NoNeg",
                    model_name=enc,
                    use_negation_filter=False,
                    aggregation="generative",
                ),
                AblationConfig(
                    name=f"{short} | Gen + NegEx",
                    model_name=enc,
                    use_negation_filter=True,
                    aggregation="generative",
                ),
            ]
        )

    print(
        f"{'Configuration':<35} {'Micro-F1':>9} {'Macro-F1':>9} "
        f"{'Prec':>7} {'Rec':>7} {'Cov':>7}"
    )
    print("-" * 78)
    for cfg in configs:
        res = run_ablation(
            dataset=dataset,
            cfg=cfg,
            class_descriptions=descriptions,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            max_samples=args.max_samples,
        )
        print(
            f"{cfg.name:<35} {res['micro_f1']:>9.4f} {res['macro_f1']:>9.4f} "
            f"{res['precision']:>7.4f} {res['recall']:>7.4f} "
            f"{res['lf_coverage']:>7.2f}"
        )

    dataset.close()
    if tmpdir is not None:
        tmpdir.cleanup()


if __name__ == "__main__":
    main()
