"""Compare original, demographic-masked, and placebo notes on one ICU-stay split."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import pandas as pd

from demographic_masking import ARMS, MaskingChunker
from mortality_evaluation import evaluate_stays
from mortality_fairness import fairness_audit, fairness_groups
from mortality_features import CLINICAL_BERT, load_clinical_encoder, prepare_mortality_features
from mortality_model import MLPConfig, fit_cached_mortality_classifier, predict_stays, require_both_labels
from paired_mortality import paired_mortality_changes
from preprocess_mimic_mortality import (
    DEMOGRAPHIC_FIELDS,
    TOKENIZER_NAME,
    build_samples,
    make_pyhealth_datasets,
)


@dataclass
class MaskingExperimentResult:
    performance: pd.DataFrame
    group_rates: pd.DataFrame
    gaps: pd.DataFrame
    paired_changes: pd.DataFrame
    coverage: pd.DataFrame
    mask_terms: pd.DataFrame


def summarize_masks(samples, audits, *, arm, split):
    """Aggregate coverage and rule decisions. No note excerpts or visit IDs are exported."""
    if len(samples) != len(audits):
        raise ValueError(f"Mask audit is not aligned with the {split} stays for {arm}")
    rows, events = [], Counter()
    keys = ["category", "term", "rule", "decision", "unit"]
    for sample, audit in zip(samples, audits):
        demographics = sample.get("demographics", sample)
        masked = audit["masked_pieces"]
        rows.append(dict(patient_id=sample["patient_id"], **{field: demographics[field] for field in DEMOGRAPHIC_FIELDS},
                         stays_masked=int(masked > 0), chunks=audit["chunks"], payload_pieces=audit["payload_pieces"],
                         masked_pieces=masked, target_budget=audit["target_budget"],
                         unmatched_placebo_pieces=audit["target_budget"] - masked))
        for *event, count in audit["events"]:
            events[tuple(event)] += count

    frame = pd.DataFrame(rows)
    detail = [dict(arm=arm, split=split, **dict(zip(keys, event)), count=count) for event, count in sorted(events.items())]
    coverage = []
    for attribute in ("overall", *DEMOGRAPHIC_FIELDS):
        if attribute == "overall":
            groups = [("All stays", frame)]
        else:
            normalized, _ = fairness_groups(frame[attribute], attribute)
            # Include missing and excluded categories in the masking audit, even when fairness omits them.
            raw = frame[attribute].astype("string").str.strip().replace({"": "<MISSING>"}).fillna("<MISSING>")
            groups = frame.groupby(normalized.fillna(raw), sort=True)
        for group, stays in groups:
            counts = stays[["stays_masked", "chunks", "payload_pieces", "masked_pieces", "target_budget",
                            "unmatched_placebo_pieces"]].sum()
            coverage.append(dict(arm=arm, split=split, attribute=attribute, group=group, stays=len(stays),
                                 patients=stays["patient_id"].nunique(), **counts.to_dict(),
                                 stay_coverage=counts.stays_masked / len(stays),
                                 piece_coverage=counts.masked_pieces / counts.payload_pieces))
    return pd.DataFrame(coverage), pd.DataFrame(detail, columns=["arm", "split", *keys, "count"])


def run_masking_experiment(
    train, val, test, *, configs, c_values, cache_dir=None, n_bootstrap=1000, min_denominator=5,
    encoder_batch_size=8, seed=42, device=None, encoder_loader=None, encoder_key=CLINICAL_BERT,
    **training_options,
):
    """Fit each arm separately while sharing patient splits, the encoder, and training settings."""
    if n_bootstrap < 1 or min_denominator < 1:
        raise ValueError("Bootstrap count and minimum denominator must be positive")
    splits = {name: list(samples) for name, samples in (("train", train), ("val", val), ("test", test))}
    train, val, test = splits.values()
    require_both_labels(train, "Training")
    require_both_labels(val, "Validation")
    if not test:
        raise ValueError("No eligible test stays")
    patients = [{sample["patient_id"] for sample in samples} for samples in splits.values()]
    if sum(map(len, patients)) != len(set.union(*patients)):
        raise ValueError("A patient appears in more than one split")
    if encoder_loader is not None and cache_dir is not None and encoder_key == CLINICAL_BERT:
        raise ValueError("A custom encoder needs a distinct cache key")

    configs, c_values = list(configs), list(c_values)
    encoder_loader = encoder_loader or load_clinical_encoder
    loaded_encoder = None

    def shared_encoder(target_device):
        nonlocal loaded_encoder
        if loaded_encoder is None:
            loaded_encoder = encoder_loader(target_device)
        return loaded_encoder

    performance, rates, gaps, coverage, terms = [], [], [], [], []
    predictions = {}
    references = None
    batch_size = training_options.get("batch_size", 128)
    for arm in ARMS:
        audit = {}
        transform, features = prepare_mortality_features(
            train, val, test, cache_dir=Path(cache_dir) / arm if cache_dir is not None else None,
            batch_size=encoder_batch_size, device=device, chunker=MaskingChunker(arm, seed),
            audit_by_split=audit, encoder_loader=shared_encoder, encoder_key=encoder_key,
        )
        fit = fit_cached_mortality_classifier(
            train, features["train"], val, features["val"], transform, configs, c_values,
            seed=seed, device=device, **training_options,
        )
        if arm == "original":
            val_predictions = predict_stays(fit, val, features["val"], batch_size=batch_size)
            _, validation_gaps = fairness_audit(val_predictions, n_bootstrap=1, min_denominator=min_denominator, seed=seed)
            references = validation_gaps.dropna(subset=["reference"]).set_index(["attribute", "metric"])["reference"]
            references = references[~references.index.duplicated()].to_dict()
        predictions[arm] = predict_stays(fit, test, features["test"], batch_size=batch_size)
        result = evaluate_stays(predictions[arm], fit.threshold, n_bootstrap=n_bootstrap, seed=seed,
                                min_denominator=min_denominator, fixed_references=references)
        performance.append(result.performance.assign(arm=arm, c=fit.c, epoch=fit.epoch,
                                                     validation_auprc=fit.validation_auprc))
        rates.append(result.group_rates.assign(arm=arm))
        gaps.append(result.gaps.assign(arm=arm))
        for split, samples in splits.items():
            counts, decisions = summarize_masks(samples, audit[split], arm=arm, split=split)
            coverage.append(counts)
            terms.append(decisions)
        del features, fit

    paired = paired_mortality_changes(predictions, gaps[0], n_bootstrap=n_bootstrap,
                                      min_denominator=min_denominator, seed=seed)
    return MaskingExperimentResult(
        pd.concat(performance, ignore_index=True), pd.concat(rates, ignore_index=True),
        pd.concat(gaps, ignore_index=True), paired, pd.concat(coverage, ignore_index=True),
        pd.concat(terms, ignore_index=True),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path, help="Directory containing the MIMIC-III input CSVs")
    parser.add_argument(
        "--tokenizer", default=TOKENIZER_NAME, help="SciBERT tokenizer name or local directory"
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/demographic_masking"))
    parser.add_argument("--cache-dir", type=Path, help="Optional feature cache, with one subdirectory per arm")
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--width-ratios", type=float, nargs="+", default=[0.25, 0.5])
    parser.add_argument("--dropouts", type=float, nargs="+", default=[0.1, 0.3])
    parser.add_argument("--c-values", type=float, nargs="+", default=[0.5, 1.0, 2.0, 5.0, 10.0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--encoder-batch-size", type=int, default=8)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--min-denominator", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device")
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, use_fast=True)
    samples = build_samples(args.data_dir, tokenizer)
    _, train, val, test = make_pyhealth_datasets(samples, seed=args.seed)
    configs = [MLPConfig(*values) for values in product(args.layers, args.width_ratios, args.dropouts)]
    result = run_masking_experiment(
        train, val, test, configs=configs, c_values=args.c_values, cache_dir=args.cache_dir,
        n_bootstrap=args.n_bootstrap, min_denominator=args.min_denominator, seed=args.seed, device=args.device,
        encoder_batch_size=args.encoder_batch_size, epochs=args.epochs, batch_size=args.batch_size,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, table in vars(result).items():
        table.to_csv(args.output_dir / f"{name}.csv", index=False)
    print(result.performance.to_string(index=False))
    print(f"Aggregate audit tables written to {args.output_dir}")


if __name__ == "__main__":
    main()
