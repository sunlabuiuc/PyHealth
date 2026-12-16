# Contributor: Jiayin Liu (NetID: jiayin6)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Full pipeline (MedLingoDataset -> ClinicalJargonExpansion ->
#   ClinicalJargonLLM -> metrics) with the E1 (shots), E2 (context),
#   E3 (retrieval) and E4 (calibration) ablations.

"""MedLingo jargon expansion: reproduction and ablations E1 to E4.

Configurations
--------------
==========================  =====  ========  =========  =====================
Name                        Shots  Context   Retrieval  Question
==========================  =====  ========  =========  =====================
s1_sentence                 1      sentence  no         paper setup (target)
s0_sentence                 0      sentence  no         E1: does the shot help?
s1_domain                   1      domain    no         E2: clinical framing only
s1_none                     1      none      no         E2: bare term
s0_domain                   0      domain    no         E1 x E2
s0_none                     0      none      no         E1 x E2
s1_sentence_retrieval       1      sentence  yes        E3 with context
s1_none_retrieval           1      none      yes        E3 without context
==========================  =====  ========  =========  =====================

E4 is reported for every configuration: expected calibration error (ECE) and
the accuracy of the 50% and 80% most confident answers. Retrieval
configurations need ``--inventory`` (see ``build_abbreviation_inventory.py``)
and also report coverage (terms with any candidate) and recall (terms whose
candidates include a correct sense).

With ``--frequency-csv`` (columns ``term`` and ``frequency``, e.g. the
paper's corpus counts) the script reports the Spearman correlation between
log frequency and correctness (H1) and accuracy by frequency tercile, which
shows whether retrieval helps rare terms most.

Scoring is normalized string match, which misses paraphrases. Each
configuration's per-item CSV has an empty ``manual`` column: fill in 1 or 0
where you disagree, collect rows as ``configuration,item_id,correct`` and pass
them with ``--adjudication`` to report adjudicated accuracy. ``--judge`` adds
an LLM judge (``anthropic:<model>`` or ``openai:<model>``, API key from the
environment) for answers that string match marks wrong.

Running
-------
Offline smoke test with five synthetic items and a tiny random model (runs
in seconds; its numbers mean nothing)::

    python examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py \\
        --synthetic

Real run, after downloading ``datasets/MedLingo/questions.csv`` from
https://github.com/Flora-jia-jfr/diagnosing_our_datasets into ``--root``
(a 7-8B model in bfloat16 needs about 16 GB of GPU memory)::

    python examples/build_abbreviation_inventory.py --output inventory.csv
    python examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py \\
        --root /data/medlingo --model allenai/OLMo-7B-0724-Instruct-hf \\
        --inventory inventory.csv --output-dir results/olmo

Results
-------
OLMo-7B-0724-Instruct (``allenai/OLMo-7B-0724-Instruct-hf``), greedy
decoding, 100 items, strict string-match scoring; 95% Wilson intervals.
Retrieval used the Wikipedia-derived inventory (coverage 0.56, recall 0.41).

=====================  =================  =====  =======  =======
Configuration          Accuracy (95% CI)  ECE    Sel@50%  Sel@80%
=====================  =================  =====  =======  =======
s1_sentence            0.40 (0.31-0.50)   0.25   0.64     0.46
s0_sentence            0.33 (0.25-0.43)   0.25   0.52     0.36
s1_domain              0.31 (0.23-0.41)   0.28   0.60     0.39
s1_none                0.18 (0.12-0.27)   0.31   0.36     0.23
s0_domain              0.25 (0.18-0.34)   0.28   0.44     0.29
s0_none                0.02 (0.01-0.07)   0.32   0.04     0.03
s1_sentence_retrieval  0.48 (0.38-0.58)   0.24   0.72     0.56
s1_none_retrieval      0.38 (0.29-0.48)   0.23   0.62     0.45
=====================  =================  =====  =======  =======

Reproduction: after adjudicating the 60 answers string match marked wrong
(LLM-assisted, reviewed by the author), ``s1_sentence`` reaches 0.55
(0.45-0.64), consistent with the paper's 0.54. The other rows are not
adjudicated; compare them with each other, not with the paper.

Findings (paired McNemar tests on the same 100 items):

- E2: clinical context is the largest effect (s1_none 0.18 vs s1_sentence
  0.40, p < 0.001). Without it the model picks general-domain senses, e.g.
  NAD as "National Association of ...". The full sentence vs. "In a clinical
  note" alone is a non-significant trend (0.40 vs 0.31, p = 0.11).
- E1: the demonstration matters without context (0.02 vs 0.18, p < 0.001);
  with context it is a non-significant trend (0.33 vs 0.40, p = 0.17).
- E3: retrieval helps most without context (0.18 to 0.38, p < 0.001) and
  less with it (0.40 to 0.48, p = 0.057). All gains come from the 41 terms
  whose candidates contain a correct sense (0.59 to 0.80 with context); the
  44 terms missing from the inventory do not change. Inventory coverage, not
  the model, limits retrieval.
- E4: confidence ranks answers well (the most confident half is 0.64
  accurate vs. 0.40 overall) but is overconfident in every configuration
  (mean confidence 0.64 vs. accuracy 0.40 for s1_sentence).
- The paper's demonstration expands ``creat`` as "creatine"; in clinical
  notes it usually means creatinine, which OLMo points out in several
  generations.

Limitations: one model (Llama 3.1 8B Instruct, the paper's second target,
was not run); string matching cuts the answer at the first comma, which
misses comma-separated expansions such as "kidneys, ureters, and bladder";
no corpus frequencies were available, so H1 was not tested here.
"""

import argparse
import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from scipy.stats import spearmanr

from pyhealth.datasets import MedLingoDataset, get_dataloader
from pyhealth.models import ClinicalJargonLLM
from pyhealth.models.clinical_jargon_llm import (
    AbbreviationInventory,
    PromptedJudge,
    jargon_metrics,
)
from pyhealth.tasks import ClinicalJargonExpansion
from pyhealth.tasks.clinical_jargon_expansion import MEDLINGO_DEMONSTRATION


class Configuration(NamedTuple):
    name: str
    shots: int
    context: str
    retrieval: bool


CONFIGURATIONS = [
    Configuration("s1_sentence", 1, "sentence", False),
    Configuration("s0_sentence", 0, "sentence", False),
    Configuration("s1_domain", 1, "domain", False),
    Configuration("s1_none", 1, "none", False),
    Configuration("s0_domain", 0, "domain", False),
    Configuration("s0_none", 0, "none", False),
    Configuration("s1_sentence_retrieval", 1, "sentence", True),
    Configuration("s1_none_retrieval", 1, "none", True),
]

SYNTHETIC_ITEMS = [
    ("PRN", "as needed", "a patient is prescribed a medication labeled as PRN"),
    ("HTN", "hypertension", "a patient has HTN"),
    ("SOB", "shortness of breath", "a patient reports SOB on exertion"),
    ("bid", "twice a day", "a medication is taken bid"),
    ("osm", "osmolarity", "a serum osm of 290"),
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="MedLingo E1-E4 pipeline")
    parser.add_argument("--root", help="Folder with MedLingo's questions.csv")
    parser.add_argument("--model", default="allenai/OLMo-7B-0724-Instruct-hf")
    parser.add_argument("--inventory", help="Abbreviation inventory CSV (E3)")
    parser.add_argument("--frequency-csv", help="CSV with term,frequency (H1)")
    parser.add_argument("--adjudication", help="CSV: configuration,item_id,correct")
    parser.add_argument("--judge", help="anthropic:<model> or openai:<model>")
    parser.add_argument(
        "--configs",
        nargs="+",
        default=[configuration.name for configuration in CONFIGURATIONS],
        help="Configurations to run (default: all)",
    )
    parser.add_argument("--output-dir", default="medlingo_results")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--max-candidates", type=int, default=5)
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "float16", "float32", "auto"],
    )
    parser.add_argument("--synthetic", action="store_true", help="Offline smoke test")
    return parser.parse_args()


def write_synthetic_data(folder: Path) -> Path:
    """Writes five synthetic MedLingo items and a matching inventory."""
    with (folder / "questions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["word1", "word2", "question", "answer"])
        for term, expansion, context in SYNTHETIC_ITEMS:
            question = (
                f"{MEDLINGO_DEMONSTRATION} In a clinical note that mentions "
                f"{context}, {term} stands for"
            )
            writer.writerow([term, expansion, question, expansion])
    inventory = folder / "inventory.csv"
    with inventory.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["abbreviation", "sense", "source"])
        writer.writerow(["PRN", "as needed", "synthetic"])
        writer.writerow(["HTN", "hypertension", "synthetic"])
        writer.writerow(["SOB", "short of breath", "synthetic"])
    return inventory


def tiny_language_model() -> tuple:
    """A randomly initialized one-layer GPT-2 with a small byte-level BPE."""
    from tokenizers import ByteLevelBPETokenizer
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    torch.manual_seed(0)
    corpus = [item[2] + " " + item[1] for item in SYNTHETIC_ITEMS]
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        corpus * 3, vocab_size=320, min_frequency=1, special_tokens=["<eos>"]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<eos>"
    )
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=256,
        n_embd=32,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return GPT2LMHeadModel(config), tokenizer


def build_judge(spec: str | None) -> PromptedJudge | None:
    """Creates an API judge from ``provider:model``."""
    if not spec:
        return None
    provider, _, model = spec.partition(":")
    if provider == "anthropic":
        import anthropic

        client = anthropic.Anthropic()

        def complete(system: str, user: str) -> str:
            reply = client.messages.create(
                model=model,
                max_tokens=5,
                temperature=0,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return reply.content[0].text
    elif provider == "openai":
        import openai

        client = openai.OpenAI()

        def complete(system: str, user: str) -> str:
            reply = client.chat.completions.create(
                model=model,
                max_tokens=5,
                temperature=0,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            return reply.choices[0].message.content or ""
    else:
        raise ValueError(f"Unknown judge provider {provider!r}")
    return PromptedJudge(complete)


def load_frequencies(path: str | None) -> dict[str, float]:
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8") as stream:
        return {
            row["term"].strip(): float(row["frequency"])
            for row in csv.DictReader(stream)
            if row.get("frequency")
        }


def load_adjudication(path: str | None) -> dict[tuple, bool]:
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8") as stream:
        return {
            (row["configuration"].strip(), int(row["item_id"])): row["correct"].strip()
            in ("1", "true", "True")
            for row in csv.DictReader(stream)
        }


def frequency_analysis(
    records: list[dict[str, Any]], frequencies: dict[str, float]
) -> dict[str, Any]:
    """Spearman correlation and accuracy by frequency tercile (H1)."""
    pairs = [
        (math.log1p(frequencies[record["term"]]), float(record["correct"]))
        for record in records
        if record["term"] in frequencies
    ]
    if len(pairs) < 3:
        return {}
    log_frequency, correct = map(np.asarray, zip(*pairs))
    rho, p_value = spearmanr(log_frequency, correct)
    edges = np.quantile(log_frequency, [1 / 3, 2 / 3])
    tercile = np.searchsorted(edges, log_frequency, side="right")
    result = {
        "spearman_rho": float(rho),
        "spearman_p": float(p_value),
        "n_with_frequency": len(pairs),
    }
    for index, name in enumerate(["low", "mid", "high"]):
        members = tercile == index
        result[f"accuracy_{name}_frequency"] = (
            float(correct[members].mean()) if members.any() else float("nan")
        )
    return result


def summarize(
    configuration: Configuration,
    records: list[dict[str, Any]],
    frequencies: dict[str, float],
) -> dict[str, Any]:
    correct = [float(record["correct"]) for record in records]
    confidence = [record["confidence"] for record in records]
    summary: dict[str, Any] = {
        "configuration": configuration.name,
        "shots": configuration.shots,
        "context": configuration.context,
        "retrieval": configuration.retrieval,
        **jargon_metrics(correct, confidence),
        "string_match_accuracy": float(np.mean([r["string_match"] for r in records])),
    }
    adjudicated = [
        record for record in records if record.get("adjudicated") is not None
    ]
    if adjudicated:
        summary["adjudicated_items"] = len(adjudicated)
    if configuration.retrieval:
        hits = [record["retrieval_hit"] for record in records]
        covered = [hit for hit in hits if hit is not None]
        summary["retrieval_coverage"] = len(covered) / len(records)
        summary["retrieval_recall"] = sum(bool(hit) for hit in hits) / len(records)
    summary.update(frequency_analysis(records, frequencies))
    return summary


def write_records(path: Path, records: list[dict[str, Any]]) -> None:
    fields = [
        "item_id",
        "term",
        "answer",
        "expansion",
        "first_answer",
        "correct",
        "string_match",
        "judge",
        "adjudicated",
        "manual",
        "confidence",
        "retrieval_hit",
        "candidates",
        "prompt",
        "generation",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for record in records:
            row = dict(record, manual="", candidates="; ".join(record["candidates"]))
            writer.writerow(row)


def markdown_table(summaries: list[dict[str, Any]]) -> str:
    header = (
        "| Configuration | Accuracy (95% CI) | ECE | Sel@50% | Sel@80% "
        "| Retrieval recall |"
    )
    lines = [header, "|" + "---|" * 6]
    for item in summaries:
        recall = item.get("retrieval_recall")
        lines.append(
            f"| {item['configuration']} | {item['accuracy']:.2f} "
            f"({item['ci_low']:.2f}-{item['ci_high']:.2f}) | {item['ece']:.2f} | "
            f"{item['selective_accuracy@0.5']:.2f} | "
            f"{item['selective_accuracy@0.8']:.2f} | "
            f"{'' if recall is None else f'{recall:.2f}'} |"
        )
    return "\n".join(lines)


def run(arguments: argparse.Namespace) -> list[dict[str, Any]]:
    selected = [c for c in CONFIGURATIONS if c.name in set(arguments.configs)]
    unknown = set(arguments.configs) - {c.name for c in CONFIGURATIONS}
    if unknown:
        raise ValueError(f"Unknown configurations {sorted(unknown)}")
    temporary = None
    if arguments.synthetic:
        temporary = tempfile.TemporaryDirectory()
        root = Path(temporary.name)
        arguments.inventory = str(write_synthetic_data(root))
        language_model, tokenizer = tiny_language_model()
        arguments.max_new_tokens = min(arguments.max_new_tokens, 8)
    else:
        if not arguments.root:
            raise SystemExit("--root is required unless --synthetic is set")
        root = Path(arguments.root)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        dtype = (
            arguments.dtype
            if arguments.dtype == "auto"
            else getattr(torch, arguments.dtype)
        )
        tokenizer = AutoTokenizer.from_pretrained(arguments.model)
        language_model = AutoModelForCausalLM.from_pretrained(
            arguments.model, dtype=dtype
        )
        if torch.cuda.is_available():
            language_model = language_model.to("cuda")

    inventory = (
        AbbreviationInventory.from_csv(arguments.inventory)
        if arguments.inventory
        else None
    )
    if any(c.retrieval for c in selected) and inventory is None:
        raise SystemExit("Retrieval configurations need --inventory")
    frequencies = load_frequencies(arguments.frequency_csv)
    adjudication = load_adjudication(arguments.adjudication)
    judge = build_judge(arguments.judge)
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = MedLingoDataset(root=str(root), cache_dir=arguments.cache_dir)
    summaries = []
    for configuration in selected:
        samples = dataset.set_task(
            ClinicalJargonExpansion(
                shots=configuration.shots, context=configuration.context
            )
        )
        model = ClinicalJargonLLM(
            samples,
            language_model=language_model,
            tokenizer=tokenizer,
            inventory=inventory if configuration.retrieval else None,
            max_candidates=arguments.max_candidates,
            judge=judge,
            max_new_tokens=arguments.max_new_tokens,
        )
        loader = get_dataloader(samples, batch_size=arguments.batch_size, shuffle=False)
        records = sorted(model.predict(loader), key=lambda record: record["item_id"])
        for record in records:
            decision = adjudication.get((configuration.name, record["item_id"]))
            record["adjudicated"] = decision
            if decision is not None:
                record["correct"] = decision
        write_records(output_dir / f"{configuration.name}.csv", records)
        summary = summarize(configuration, records, frequencies)
        summaries.append(summary)
        print(
            f"{configuration.name}: accuracy {summary['accuracy']:.2f}, "
            f"ECE {summary['ece']:.2f}"
        )

    with (output_dir / "summary.json").open("w") as stream:
        json.dump(summaries, stream, indent=2)
    table = markdown_table(summaries)
    (output_dir / "summary.md").write_text(table + "\n")
    print(table)
    if temporary is not None:
        temporary.cleanup()
    return summaries


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(parse_arguments())
