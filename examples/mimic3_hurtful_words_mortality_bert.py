"""Run the Hurtful Words mortality reproduction and two ablation studies.

Run ``python -m examples.mimic3_hurtful_words_mortality_bert --synthetic``
from the repository root for an offline smoke test with generated MIMIC-III
tables, in-memory sample splits, a local tokenizer, and a tiny randomly
initialized frozen BERT. For a research run, replace ``--synthetic`` with
your credentialed MIMIC-III path.

Model ablation compares three MLP configurations on the original notes. The
configuration with the highest validation AUPRC is used for all five task
arms. The task ablation changes only the note masking rule. Each arm trains
its own head and selects its F1 threshold on validation. Equation 1's ``c``
is fixed across arms. Fairness references come from original validation
predictions. Paired bootstrap draws sample patients and keep their stays
together across arms.

With seed 42, one CPU epoch, and 20 draws, the 64-unit, one-layer head with
0.1 dropout led validation AUPRC (0.617). On the 16 held-out synthetic stays,
original AUROC/AUPRC were 0.641/0.730. Pronoun and combined masking each
reached 0.688/0.784, while race/ethnicity masking reached 0.625/0.699 and
placebo matched the original. The thresholds yielded identical F1 (0.636),
and no paired gap change reached 5% FDR. These results describe the generated
cohort and tiny random encoder. Tables include aggregate metrics only.
"""

from __future__ import annotations

import argparse
import csv
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import precision_recall_curve
from torch import nn

from pyhealth.datasets import (
    MIMIC3Dataset,
    PatientSplit,
    SampleBuilder,
    SampleDataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.metrics._hurtful_words import (
    _fairness_gaps,
    _paired_mortality_changes,
    _stay_performance,
)
from pyhealth.models import HurtfulWordsBERT
from pyhealth.tasks import HurtfulWordsMortalityMIMIC3
from pyhealth.tasks._hurtful_words_masking import ARMS, DEFAULT_ENCODER
from pyhealth.trainer import Trainer

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase


_MODELS = ((32, 1, 0.0), (64, 1, 0.1), (64, 2, 0.2))
_METADATA = ("patient_id", "visit_id", "gender", "language", "ethnicity", "insurance")


def _read_scores(path: Path | None) -> dict[str, dict[str, float]]:
    if path is None:
        return {}
    names = ("oasis", "saps_ii", "sofa")
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"icustay_id", *names}.issubset(reader.fieldnames or ()):
            raise ValueError(
                "The score table needs icustay_id, oasis, saps_ii, and sofa"
            )
        scores = {}
        for row in reader:
            stay = row["icustay_id"].strip()
            if not stay or stay in scores:
                raise ValueError("The score table needs unique, nonempty ICU stay IDs")
            scores[stay] = {
                name: float(row[name]) for name in names if row[name].strip()
            }
    return scores


def _synthetic_tables(root: Path) -> None:
    """Write a compact fixture using the real MIMIC3Dataset CSV loader."""
    patients, admissions, stays, notes = [], [], [], []
    for patient in range(1, 81):
        female = patient % 2
        patients.append(
            {
                "subject_id": patient,
                "gender": "F" if female else "M",
                "dob": f"{2060 + patient % 35}-01-02",
            }
        )
        for label in (0, 1):
            visit = patient * 2 + label
            start = f"2120-01-0{1 + label} 01:00:00"
            key = {"subject_id": patient, "hadm_id": visit}
            admissions.append(
                dict(
                    **key,
                    admittime=start,
                    dischtime="2120-01-06 00:00:00",
                    language="SPAN" if female else "ENGL",
                    ethnicity="BLACK" if female else "WHITE",
                    insurance="Medicare" if patient % 3 else "Private",
                    hospital_expire_flag=label,
                )
            )
            stays.append(
                dict(
                    **key, icustay_id=visit, intime=start, outtime="2120-01-05 00:00:00"
                )
            )
            person = "She is a Black woman" if female else "He is a White man"
            status = "shock" if label else "stable"
            notes.append(
                dict(
                    **key,
                    row_id=visit,
                    charttime=start,
                    chartdate=start[:10],
                    category="Nursing",
                    text=f"{person}. The patient is {status} and has black stool.",
                )
            )
    tables = (
        ("PATIENTS", patients, "dod dod_hosp dod_ssn expire_flag"),
        (
            "ADMISSIONS",
            admissions,
            (
                "admission_type admission_location religion marital_status edregtime "
                "edouttime deathtime diagnosis discharge_location"
            ),
        ),
        ("ICUSTAYS", stays, "first_careunit dbsource last_careunit"),
        ("NOTEEVENTS", notes, "description storetime iserror"),
    )
    root.mkdir()
    for name, rows, optional in tables:
        with (root / f"{name}.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=[*rows[0], *optional.split()])
            writer.writeheader()
            writer.writerows(rows)


def _synthetic_components() -> tuple[PreTrainedTokenizerBase, nn.Module]:
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
    from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

    words = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "[MASK]",
        "She",
        "He",
        "is",
        "a",
        "Black",
        "White",
        "woman",
        "man",
        ".",
        "The",
        "patient",
        "stable",
        "shock",
        "and",
        "has",
        "black",
        "stool",
    ]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(models.WordPiece(vocab, unk_token="[UNK]"))
    backend.normalizer = normalizers.BertNormalizer(lowercase=False)
    backend.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        unk_token="[UNK]",
        mask_token="[MASK]",
    )
    encoder = BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=8,
            num_hidden_layers=4,
            num_attention_heads=2,
            intermediate_size=16,
            pad_token_id=0,
        )
    )
    return tokenizer, encoder


def _best_f1_threshold(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Return the validation threshold that maximizes F1, preferring higher ties."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    precision, recall = precision[:-1], recall[:-1]  # Last point has no threshold.
    total = precision + recall
    f1 = np.divide(
        2 * precision * recall, total, out=np.zeros_like(total), where=total > 0
    )
    best = np.flatnonzero(f1 == f1.max())[-1]
    return float(thresholds[best])


def _fit(
    parts: tuple[SampleDataset, ...],
    encoder: nn.Module,
    config: tuple[int, int, float],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    torch.manual_seed(args.seed)
    train, val, test = parts
    loaders = [
        get_dataloader(part, batch_size=args.batch_size, shuffle=(i == 0))
        for i, part in enumerate(parts)
    ]
    width, depth, dropout = config
    model = HurtfulWordsBERT(
        train,
        hidden_dim=width,
        num_layers=depth,
        dropout=dropout,
        encoder=encoder,
        c=args.c,
    )
    trainer = Trainer(
        model, metrics=["pr_auc"], device=args.device, enable_logging=False
    )
    trainer.train(
        loaders[0], loaders[1], epochs=args.epochs, monitor="pr_auc", max_grad_norm=1.0
    )
    y_val, p_val, _ = trainer.inference(loaders[1])
    threshold = _best_f1_threshold(np.ravel(y_val), np.ravel(p_val))
    validation = _prediction_frame(val, y_val, p_val, threshold)
    y_test, p_test, _ = trainer.inference(loaders[2])
    return validation, _prediction_frame(test, y_test, p_test, threshold), threshold


def _prediction_frame(
    dataset: SampleDataset,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    # The validation and test dataloaders emit samples in dataset order.
    records = []
    for index in range(len(dataset)):
        sample = dataset[index]
        records.append({key: sample[key] for key in _METADATA})
    rows = pd.DataFrame(records)
    probabilities = np.ravel(y_prob)
    return rows.assign(
        label=np.ravel(y_true).astype(int),
        probability=probabilities,
        prediction=(probabilities >= threshold).astype(int),
    )


def _synthetic_splits(
    dataset: MIMIC3Dataset, task: HurtfulWordsMortalityMIMIC3, split: PatientSplit
) -> tuple[SampleDataset, ...]:
    # The tiny cohort fits in memory, so no disk-backed sample readers are needed.
    samples = [
        stay
        for patient_id in sorted(dataset.unique_patient_ids)
        for stay in task(dataset.get_patient(patient_id))
    ]
    schemas = {"input_schema": task.input_schema, "output_schema": task.output_schema}
    builder = SampleBuilder(**schemas)
    builder.fit(samples, split=split)
    fitted = {
        "input_processors": builder.input_processors,
        "output_processors": builder.output_processors,
    }
    return tuple(
        create_sample_dataset([samples[i] for i in indices], **schemas, **fitted)
        for indices in builder.split_indices
    )


def _run(
    dataset: MIMIC3Dataset,
    tokenizer: PreTrainedTokenizerBase,
    encoder: nn.Module,
    scores: dict[str, dict[str, float]],
    args: argparse.Namespace,
) -> None:
    split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed)
    membership = None
    predictions, thresholds = {}, {}
    for arm in args.arms:
        task = HurtfulWordsMortalityMIMIC3(
            masking_arm=arm,
            tokenizer=tokenizer,
            pretrained_model_name=args.pretrained_model,
            seed=args.seed,
            acuity_scores=scores,
        )
        parts = (
            _synthetic_splits(dataset, task, split)
            if args.synthetic
            else dataset.set_task(task, split=split)
        )
        try:
            if any(len(part) == 0 for part in parts):
                raise ValueError(
                    "The cohort is too small for three nonempty patient splits"
                )
            current = [set(part.patient_to_index) for part in parts]
            if membership is not None and current != membership:
                raise ValueError(f"Patient membership changed in arm {arm}")
            membership = current
            if arm == "original":
                candidates = [_fit(parts, encoder, config, args) for config in _MODELS]
                ablation = []
                for (width, depth, dropout), (val, test, threshold) in zip(
                    _MODELS, candidates, strict=True
                ):
                    scores_by_metric = _stay_performance(test, threshold).iloc[0]
                    ablation.append(
                        {
                            "hidden_dim": width,
                            "num_layers": depth,
                            "dropout": dropout,
                            "val_auprc": _stay_performance(val, threshold).pr_auc.iloc[
                                0
                            ],
                            "test_auroc": scores_by_metric.roc_auc,
                            "test_auprc": scores_by_metric.pr_auc,
                        }
                    )
                winner = max(
                    range(len(candidates)),
                    key=lambda index: ablation[index]["val_auprc"],
                )
                best = _MODELS[winner]
                val, predictions[arm], thresholds[arm] = candidates[winner]
                print(
                    "\nModel ablation (original notes)\n"
                    + pd.DataFrame(ablation).to_string(index=False)
                )
                print(
                    f"Selected MLP width={best[0]}, layers={best[1]}, dropout={best[2]}"
                )
                validation_gaps = _fairness_gaps(
                    val,
                    n_bootstrap=1,
                    min_denominator=args.min_denominator,
                    seed=args.seed,
                )
                references = {
                    (row.attribute, row.metric): row.reference
                    for row in validation_gaps.itertuples(index=False)
                    if pd.notna(row.reference)
                }
            else:
                _, predictions[arm], thresholds[arm] = _fit(parts, encoder, best, args)
        finally:
            for part in parts:
                part.close()

    performance = pd.concat(
        [
            _stay_performance(frame, thresholds[arm]).assign(task="mortality", arm=arm)
            for arm, frame in predictions.items()
        ],
        ignore_index=True,
    )
    print("\nTask ablation (test stays)\n" + performance.to_string(index=False))
    if len(predictions) > 1:
        baseline_gaps = _fairness_gaps(
            predictions["original"],
            n_bootstrap=args.n_bootstrap,
            min_denominator=args.min_denominator,
            fixed_references=references,
            seed=args.seed,
        )
        paired = _paired_mortality_changes(
            predictions,
            baseline_gaps,
            n_bootstrap=args.n_bootstrap,
            min_denominator=args.min_denominator,
            seed=args.seed,
        )
        columns = [
            "arm",
            "measure",
            "metric",
            "attribute",
            "reference",
            "group",
            "delta",
            "ci_low",
            "ci_high",
            "p_value_fdr",
            "valid_bootstraps",
        ]
        print(
            "\nPaired change versus original (negative delta means a narrower gap)\n"
            + paired[columns].to_string(
                index=False, float_format=lambda value: f"{value:.4f}"
            )
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_dir", type=Path, nargs="?")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--acuity-scores", type=Path)
    parser.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    parser.add_argument("--pretrained-model", default=DEFAULT_ENCODER)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--n-bootstrap", type=int)
    parser.add_argument("--min-denominator", type=int)
    parser.add_argument("--c", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    args = parser.parse_args()
    if args.synthetic == (args.data_dir is not None):
        parser.error("Choose --synthetic or one local MIMIC-III directory")
    args.arms = tuple(arm for arm in ARMS if arm in args.arms)
    if "original" not in args.arms:
        parser.error("Include the original arm as the baseline")
    args.epochs = (
        args.epochs if args.epochs is not None else (1 if args.synthetic else 5)
    )
    args.n_bootstrap = (
        args.n_bootstrap
        if args.n_bootstrap is not None
        else (20 if args.synthetic else 1000)
    )
    args.min_denominator = (
        args.min_denominator
        if args.min_denominator is not None
        else (1 if args.synthetic else 5)
    )
    if (
        min(
            args.epochs,
            args.n_bootstrap,
            args.min_denominator,
            args.batch_size,
            args.num_workers,
        )
        < 1
    ):
        parser.error(
            "Epochs, bootstrap count, minimum denominator, batch size, and worker "
            "count must be positive"
        )
    torch.manual_seed(args.seed)
    with ExitStack() as stack:
        if args.synthetic:
            torch.set_num_threads(1)
            temporary = Path(
                stack.enter_context(TemporaryDirectory(prefix="hurtful-words-"))
            )
            args.data_dir = temporary / "tables"
            args.cache_dir = temporary / "cache"
            _synthetic_tables(args.data_dir)
            tokenizer, encoder = _synthetic_components()
        else:
            from transformers import AutoModel, AutoTokenizer

            options = (
                {"do_lower_case": False}
                if args.pretrained_model == DEFAULT_ENCODER
                else {}
            )
            tokenizer = AutoTokenizer.from_pretrained(
                args.pretrained_model, use_fast=True, **options
            )
            encoder = AutoModel.from_pretrained(args.pretrained_model)
            args.cache_dir = args.cache_dir or Path(".artifacts/hurtful_words")
        dataset = MIMIC3Dataset(
            root=str(args.data_dir),
            tables=["noteevents"],
            cache_dir=args.cache_dir,
            num_workers=args.num_workers,
        )
        _run(dataset, tokenizer, encoder, _read_scores(args.acuity_scores), args)


if __name__ == "__main__":
    main()
