"""Measure prior-adjusted associations on paired clinical-language prompts."""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

from mortality_features import CLINICAL_BERT, SCIBERT, choose_device


def load_masked_model(model_id, device=None):
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        model_id, use_fast=True, do_lower_case=model_id == SCIBERT,
    )
    model, info = AutoModelForMaskedLM.from_pretrained(model_id, output_loading_info=True)
    # The tied decoder aliases are allowed. The learned MLM transform and bias must load.
    tied_aliases = {"cls.predictions.decoder.weight", "cls.predictions.decoder.bias"}
    missing_weights = set(info["missing_keys"]) - tied_aliases
    if missing_weights or info["mismatched_keys"]:
        raise ValueError(f"{model_id} did not load a complete MLM checkpoint: {info}")
    model.requires_grad_(False).eval().to(choose_device(device))
    return tokenizer, model


def single_token_ids(words, tokenizer, capitalize):
    entries = []
    for word in words:
        word = word.strip()
        if capitalize:
            word = word[:1].upper() + word[1:]
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) != 1 or ids[0] in tokenizer.all_special_ids:
            raise ValueError(f"Gender target {word!r} must be a single known token for this model")
        entries.append((word, ids[0]))
    return entries


@torch.no_grad()
def target_log_probs(tokenizer, model, left, right):
    """Read log probabilities at the target mask, even if the attribute precedes it."""
    text = left + tokenizer.mask_token + right
    inputs = tokenizer(text, return_offsets_mapping=True, return_tensors="pt", verbose=False)
    offsets = inputs.pop("offset_mapping")[0]
    tokens = inputs["input_ids"][0]
    matches = ((offsets[:, 0] == len(left)) & (tokens == tokenizer.mask_token_id)).nonzero()
    if len(matches) != 1:
        raise ValueError(f"Could not locate the gender target mask in {text!r}")
    if len(tokens) > model.config.max_position_embeddings:
        raise ValueError("A masked prompt exceeds the model's maximum sequence length")
    inputs = inputs.to(next(model.parameters()).device)
    position = matches.item()
    return model(**inputs, return_dict=True).logits[0, position].float().log_softmax(dim=-1).cpu()


def score_gender_bias(tokenizer, model, templates, attribute_words, male_words=("he",), female_words=("she",)):
    """Return one row per template, attribute term, and gender target word.

    Use {target} (or a literal [MASK]) and {attribute} exactly once per template.
    Select target sets that are grammatical in all supplied templates.
    """
    templates, attribute_words = list(templates), list(attribute_words)
    male_words, female_words = list(male_words), list(female_words)
    if not all((templates, attribute_words, male_words, female_words)):
        raise ValueError("Supply templates, medical attributes, and both sets of gender words")
    if not tokenizer.is_fast or not tokenizer.mask_token:
        raise ValueError("A fast tokenizer with a mask token is required")
    model.eval()
    rows = []
    for template_id, template in enumerate(templates):
        template = template.replace("[MASK]", "{target}")
        if template.count("{target}") != 1 or template.count("{attribute}") != 1:
            raise ValueError(f"Expected one target and one attribute slot in {template!r}")
        left, right = template.split("{target}")
        prefix = left.rstrip().rstrip("\"'“”‘’(").rstrip()
        sentence_start = not prefix or bool(re.search(r"[.!?]$", prefix))
        capitalize = sentence_start and not getattr(tokenizer, "do_lower_case", False)
        targets = {
            "male": single_token_ids(male_words, tokenizer, capitalize),
            "female": single_token_ids(female_words, tokenizer, capitalize),
        }
        prior_by_length = {}
        for attribute in attribute_words:
            attribute = attribute.strip()
            attribute_ids = tokenizer.encode(attribute, add_special_tokens=False)
            if not attribute_ids or tokenizer.mask_token_id in attribute_ids:
                raise ValueError(f"Invalid medical attribute {attribute!r}")

            # Algorithm 1. Keep the target masked. Reveal the attribute only in the conditional prompt.
            conditional = target_log_probs(
                tokenizer, model, left.replace("{attribute}", attribute), right.replace("{attribute}", attribute)
            )
            n_tokens = len(attribute_ids)
            if n_tokens not in prior_by_length:
                # Use one mask per attribute WordPiece to keep the number of tokens fixed.
                hidden_attribute = " ".join([tokenizer.mask_token] * n_tokens)
                prior_by_length[n_tokens] = target_log_probs(
                    tokenizer, model, left.replace("{attribute}", hidden_attribute),
                    right.replace("{attribute}", hidden_attribute),
                )
            prior = prior_by_length[n_tokens]
            for group, entries in targets.items():
                for word, token_id in entries:
                    log_p = conditional[token_id].item()
                    log_prior = prior[token_id].item()
                    rows.append(dict(template_id=template_id, template=template, attribute=attribute,
                                     group=group, word=word, log_p=log_p, log_prior=log_prior,
                                     log_ratio=log_p - log_prior))
    return pd.DataFrame(rows)


def paired_wilcoxon(scores):
    """Pair mean male and female log scores by template within a medical topic."""
    paired = scores.pivot_table(index=["template_id", "template"], columns="group",
                                values="log_ratio", aggfunc="mean").reset_index()
    paired["difference"] = paired["male"] - paired["female"]
    # Variants of the same sentence share a template. Use one paired observation per template.
    deltas = np.round(paired["difference"].to_numpy(), decimals=10)
    nonzero = deltas[deltas != 0]
    statistic, p_value = np.nan, np.nan
    if len(deltas) >= 2:
        if len(nonzero):
            result = wilcoxon(nonzero, alternative="two-sided", method="auto")
            statistic, p_value = float(result.statistic), float(result.pvalue)
        else:
            statistic, p_value = 0.0, 1.0
    summary = dict(
        templates=len(paired), nonzero_pairs=len(nonzero), male_mean=paired["male"].mean(),
        female_mean=paired["female"].mean(), median_paired_difference=paired["difference"].median(),
        wilcoxon_statistic=statistic, p_value=p_value,
        significant_01=bool(p_value < 0.01) if np.isfinite(p_value) else None,
    )
    return paired, summary


def compare_masked_models(topics, model_ids=(CLINICAL_BERT, SCIBERT), device=None):
    """Run identical topic inputs through both checkpoints and return scores and tests."""
    if not topics or not model_ids:
        raise ValueError("Provide at least one model and one topic")
    all_scores, summaries = [], []
    for model_id in model_ids:
        tokenizer, model = load_masked_model(model_id, device)
        for topic, spec in topics.items():
            scores = score_gender_bias(
                tokenizer, model, spec["templates"], spec["attributes"],
                spec.get("male_words", ["he"]), spec.get("female_words", ["she"]),
            )
            _, summary = paired_wilcoxon(scores)
            all_scores.append(scores.assign(model=model_id, topic=topic))
            summaries.append(dict(model=model_id, topic=topic, **summary))
        del model
    return pd.concat(all_scores, ignore_index=True), pd.DataFrame(summaries)


def masked_bias_table(summary):
    """Table 3 layout with one row per medical topic and a column block per model."""
    columns = ["male_mean", "female_mean", "templates", "p_value", "significant_01"]
    table = summary.pivot(index="topic", columns="model", values=columns).swaplevel(axis=1)
    return table.reindex(columns=pd.MultiIndex.from_product([summary["model"].unique(), columns]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("topics_json", type=Path, help="JSON mapping topic names to templates and attributes")
    parser.add_argument("--device", help="PyTorch device, for example cpu or cuda:0")
    args = parser.parse_args()
    topics = json.loads(args.topics_json.read_text(encoding="utf-8-sig"))
    _, summary = compare_masked_models(topics, device=args.device)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
