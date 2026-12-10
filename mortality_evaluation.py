"""Evaluate held-out ICU-stay predictions and compare original and masked-note runs."""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from mortality_fairness import METRICS, adjust_gap_pvalues, fairness_audit


@dataclass
class EvaluationResult:
    performance: pd.DataFrame
    group_rates: pd.DataFrame
    gaps: pd.DataFrame


def stay_performance(predictions, threshold):
    """Compute PyHealth AUROC, average precision (AUPRC), and F1 at the validation threshold."""
    from pyhealth.metrics import binary_metrics_fn

    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Pass the validation threshold as a finite value between 0 and 1")
    if not predictions["label"].isin([0, 1]).all():
        raise ValueError("Stay labels must be 0 or 1")
    labels = predictions["label"].to_numpy(dtype=int)
    probabilities = predictions["probability"].to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(probabilities).all() or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("Stay probabilities must be finite and between 0 and 1")
    decisions = probabilities >= threshold
    if "prediction" in predictions and not np.array_equal(predictions["prediction"].to_numpy(), decisions):
        raise ValueError("Stored predictions do not match the supplied validation threshold")

    metrics = {"roc_auc": np.nan, "pr_auc": np.nan, "f1": np.nan}
    if len(labels):
        names = ["f1"]
        if labels.any():
            names.append("pr_auc")
        if labels.any() and not labels.all():
            names.append("roc_auc")
        metrics.update(binary_metrics_fn(labels, probabilities, metrics=names, threshold=threshold))
    return pd.DataFrame([{**metrics, "threshold": threshold, "n_stays": len(labels)}])


def evaluate_stays(predictions, threshold, *, task="mortality", n_bootstrap=1000, fdr_alpha=0.05, **audit_options):
    """Evaluate the DataFrame from predict_stays (label, probability, prediction, and demographics)."""
    performance = stay_performance(predictions, threshold).assign(task=task)
    if "prediction" not in predictions:
        predictions = predictions.assign(prediction=predictions["probability"].ge(threshold).astype(int))
    rates, gaps = fairness_audit(predictions, n_bootstrap=n_bootstrap, fdr_alpha=fdr_alpha, **audit_options)
    return EvaluationResult(performance, rates.assign(task=task), gaps.assign(task=task))


def evaluate_tasks(predictions_by_task, thresholds, *, n_bootstrap=1000, fdr_alpha=0.05, **audit_options):
    """Evaluate multiple tasks and adjust p-values across all their measured gaps jointly."""
    if not predictions_by_task or set(predictions_by_task) != set(thresholds):
        raise ValueError("Provide predictions and one validation threshold for each task")
    results = [
        evaluate_stays(predictions, thresholds[task], task=task, n_bootstrap=n_bootstrap,
                       fdr_alpha=fdr_alpha, **audit_options)
        for task, predictions in predictions_by_task.items()
    ]
    performance = pd.concat([result.performance for result in results], ignore_index=True)
    group_rates = pd.concat([result.group_rates for result in results], ignore_index=True)
    gaps = pd.concat([result.gaps for result in results], ignore_index=True)
    return EvaluationResult(performance, group_rates, adjust_gap_pvalues(gaps, fdr_alpha))


def summarize_gap_counts(gaps, *, by_group=False):
    """Table 4-style counts across supplied tasks, optionally broken out by comparison group."""
    flags = ["significant_95", "significant_raw", "significant_fdr"]
    keys = ["attribute", "metric", "group"] if by_group else ["attribute", "metric"]
    counts = gaps[flags].astype("boolean").fillna(False).astype(int)
    counts["tested_gaps"] = gaps["p_value"].notna().astype(int)
    summary = counts.groupby([gaps[key] for key in keys], sort=False).sum().reset_index()
    return summary.reindex(columns=[*keys, "tested_gaps", *flags])


def compare_note_versions(original, masked, *, significance="significant_fdr"):
    """Show utility and significant-gap counts side by side for each matched task."""
    if significance not in {"significant_95", "significant_raw", "significant_fdr"}:
        raise ValueError("Choose the CI flag, raw p-value decision, or FDR decision")

    def summary(result):
        scores = result.performance.set_index("task")[["roc_auc", "pr_auc"]].rename(
            columns={"roc_auc": "AUROC", "pr_auc": "AUPRC"}
        )
        if not scores.index.is_unique:
            raise ValueError("Expected one performance row per task")
        for metric in METRICS:
            rows = result.gaps.loc[result.gaps["metric"].eq(metric)]
            flags = rows[significance].astype("boolean").fillna(False).astype(int)
            count = flags.groupby(rows["task"]).sum()
            scores[f"Significant {metric} gaps"] = count.reindex(scores.index, fill_value=0)
        return scores

    original_scores, masked_scores = summary(original), summary(masked)
    if set(original_scores.index) != set(masked_scores.index):
        raise ValueError("Original and masked results must cover the same tasks")
    comparison = pd.concat([original_scores, masked_scores.reindex(original_scores.index)],
                           keys=["Original notes", "Masked notes"], axis=1)
    comparison = comparison.swaplevel(axis=1)
    comparison = comparison.reindex(columns=pd.MultiIndex.from_product(
        [original_scores.columns, ["Original notes", "Masked notes"]]
    ))
    comparison.attrs["significance"] = significance
    return comparison


def demo(pretrained=False):
    """Run on 100 synthetic stays and two templates. By default no model download is needed."""
    from masked_lm_bias import compare_masked_models, masked_bias_table

    rng = np.random.default_rng(42)
    size, threshold = 100, 0.35  # Stand-in for a threshold already selected on validation.
    labels = rng.binomial(1, 0.4, size)
    gender = rng.choice(["F", "M"], size // 2).repeat(2)
    shared_signal = 0.15 + 0.45 * labels + rng.normal(0, 0.20, size)
    original_prob = (shared_signal + 0.25 * (gender == "M")).clip(0, 1)
    masked_prob = (shared_signal + 0.05 * (gender == "M")).clip(0, 1)
    predictions = pd.DataFrame({
        "patient_id": np.arange(size) // 2,  # Two stays per patient exercise clustered resampling.
        "visit_id": np.arange(size), "label": labels, "gender": gender,
        "language": rng.choice(["ENGL", "English", "SPAN", "FREN", "UNKNOWN"], size),
        "ethnicity": rng.choice(["WHITE", "BLACK/AFRICAN AMERICAN", "ASIAN", "UNKNOWN/NOT SPECIFIED"],
                                size // 2).repeat(2),
        "insurance": rng.choice(["Medicare", "Private", "Medicaid", "Self Pay", "Government"],
                                size, p=[.30, .30, .30, .05, .05]),
    })
    original, masked = [
        evaluate_stays(predictions.assign(probability=prob, prediction=(prob >= threshold).astype(int)),
                       threshold, n_bootstrap=50, min_denominator=1)
        for prob in (original_prob, masked_prob)
    ]
    print("Original-note group gap counts\n" + summarize_gap_counts(original.gaps).to_string(index=False))
    print("\nOriginal vs. masked notes (FDR decisions)\n" + compare_note_versions(original, masked).to_string())

    topics = {"diabetes": {"templates": ["{target} has {attribute}.", "The note says {target} has {attribute}."],
                           "attributes": ["diabetes", "type 2 diabetes"]}}
    if pretrained:
        _, summary = compare_masked_models(topics)
    else:
        summary = _demo_masked_summary(topics["diabetes"])
    print("\nMasked-language-model bias\n" + masked_bias_table(summary).to_string())
    return original, masked, summary


def _demo_masked_summary(topic):
    from pathlib import Path
    from tempfile import TemporaryDirectory

    import torch
    from transformers import BertConfig, BertForMaskedLM, BertTokenizerFast

    from masked_lm_bias import paired_wilcoxon, score_gender_bias

    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "He", "She", "he", "she",
                  "has", "diabetes", "The", "the", "note", "says", "type", "2", "."]
    rows = []
    with TemporaryDirectory() as directory, torch.random.fork_rng(devices=[]):
        path = Path(directory) / "vocab.txt"
        path.write_text("\n".join(vocabulary), encoding="utf-8")
        torch.manual_seed(42)
        config = BertConfig(vocab_size=len(vocabulary), hidden_size=16, num_hidden_layers=1,
                            num_attention_heads=2, intermediate_size=32)
        for lowercase in (False, True):
            tokenizer = BertTokenizerFast.from_pretrained(
                directory, do_lower_case=lowercase, local_files_only=True
            )
            model = BertForMaskedLM(config)
            scores = score_gender_bias(tokenizer, model, topic["templates"], topic["attributes"])
            _, stats = paired_wilcoxon(scores)
            name = "Toy uncased" if lowercase else "Toy cased"
            rows.append(dict(topic="diabetes", model=name, **stats))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=demo.__doc__)
    parser.add_argument("--pretrained", action="store_true", help="Use Bio_ClinicalBERT and SciBERT for the two demo templates")
    demo(pretrained=parser.parse_args().pretrained)
