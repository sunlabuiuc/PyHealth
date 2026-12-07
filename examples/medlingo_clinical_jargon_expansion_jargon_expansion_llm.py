# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Description: Full pipeline (MedLingoDataset -> ClinicalJargonExpansion ->
#   JargonExpansionLLM -> evaluation) with the shots (E1), context (E2) and
#   calibration (E4) ablations.

"""MedLingo clinical jargon expansion: reproduction and ablations.

Pipeline
--------
1. :class:`~pyhealth.datasets.MedLingoDataset` loads ``questions.csv``.
2. :class:`~pyhealth.tasks.ClinicalJargonExpansion` turns each item into a
   cloze prompt ending in ``"<term> stands for"``.
3. :class:`~pyhealth.models.JargonExpansionLLM` completes the prompt with
   greedy decoding and scores the first answer by string match.
4. :func:`~pyhealth.models.jargon_expansion_llm.jargon_expansion_metrics`
   reports accuracy, expected calibration error (ECE) and selective accuracy.

Configurations
--------------
=================  =====  =======  ==========================
Name               Shots  Context  Question it answers
=================  =====  =======  ==========================
shots1_context     1      yes      Paper setup (target)
shots0_context     0      yes      E1: does the example help?
shots1_nocontext   1      no       E2: does context help?
shots0_nocontext   0      no       E1 x E2
=================  =====  =======  ==========================

E4 (calibration) is reported for every configuration: ECE and the accuracy of
the 50% and 80% most confident answers. With ``--frequency-csv`` the script
also reports accuracy by frequency tercile and the Spearman correlation
between term frequency and correctness (H1 of the paper). Per-item results
are written to one CSV per configuration for manual adjudication; each record
carries ``item``, its 1-based row in ``questions.csv``.

Scope: the proposal also planned E3, adding candidate senses retrieved from a
public abbreviation inventory to the prompt. It was dropped because no
reliable inventory was available that covers MedLingo's terms and was built
independently of its labels: the CASI sense inventory, the natural choice,
shares only one of MedLingo's 100 terms (NAD), and a broader inventory could
not be vetted in time. Without one, retrieval results would measure the
inventory's coverage rather than the model.

Running
-------
Offline smoke test with synthetic items and a tiny random model (seconds,
no downloads; the numbers are meaningless and only show the pipeline runs)::

    python examples/medlingo_clinical_jargon_expansion_jargon_expansion_llm.py \\
        --synthetic

Real MedLingo with a Hugging Face model, after downloading
``datasets/MedLingo/questions.csv`` from
https://github.com/Flora-jia-jfr/diagnosing_our_datasets into ``--root``::

    python examples/medlingo_clinical_jargon_expansion_jargon_expansion_llm.py \\
        --root /data/medlingo --model allenai/OLMo-7B-0724-Instruct-hf

Add ``--adjudication examples/medlingo_shots1_context_adjudication.csv`` to
apply the manual decisions below to ``shots1_context`` and report
``adjudicated_accuracy`` in ``summary.json``. ``--model`` must match the
``model`` column of that file.

Setup and findings
------------------
Data: the 100 MedLingo items. Decoding: greedy, raw prompt text without a
chat template (as in the paper), ``--max-new-tokens 32``. Scoring: string
match only (no judge). A match means an accepted expansion appears in the
first answer as a whole phrase, so it can over-count (``not as needed``)
as well as miss synonyms; here it typically underestimates judged accuracy.
With 100 items the 95% interval is about +/-0.1 at accuracy 0.5.

Paper targets (judged accuracy, one-shot with context): OLMo-7B-0724-Instruct
0.54 and Llama-3-8B-Instruct 0.64.

OLMo-7B-0724-Instruct (``allenai/OLMo-7B-0724-Instruct-hf``), fp16 on a
Colab GPU, batch size 8, string-match accuracy:

=================  ===========  =====  ================
Configuration      Accuracy     ECE    Selective @50%
=================  ===========  =====  ================
shots1_context     0.40 +/-.10  0.25   0.62
shots0_context     0.34 +/-.09  0.19   0.50
shots1_nocontext   0.30 +/-.09  0.29   0.58
shots0_nocontext   0.25 +/-.08  0.27   0.44
=================  ===========  =====  ================

Llama-3-8B-Instruct, fp16 on a Colab GPU, batch size 8, string-match
accuracy. The weights came from the ``unsloth/llama-3-8b-Instruct`` mirror
because access to the gated ``meta-llama/Meta-Llama-3-8B-Instruct`` was not
yet granted:

=================  ===========  =====  ================
Configuration      Accuracy     ECE    Selective @50%
=================  ===========  =====  ================
shots1_context     0.48 +/-.10  0.28   0.78
shots0_context     0.38 +/-.10  0.20   0.58
shots1_nocontext   0.34 +/-.09  0.30   0.62
shots0_nocontext   0.30 +/-.09  0.22   0.50
=================  ===========  =====  ================

Reproduction (one-shot with context, adjudicated). String matching misses
valid synonyms, so the ``shots1_context`` answers that did not match were
reviewed by hand, as the paper resolves its judges' disagreements by hand.
An answer counts as correct when its first expansion names the same clinical
concept as the reference in that context: synonyms, Latin forms (*pro re
nata* for PRN, *nil per os* for NPO), word order and singular or plural are
accepted; a generic term (*temperature* for Tc), a dropped qualifier that
changes the finding (*flexion* for full flexion) or another valid sense of
the abbreviation (*dexmedetomidine* for dex) are not. The same answer gets
the same decision for both models.

=====================  ============  ===========  ======  ===============
Model                  String match  Adjudicated  Paper   Within +/-0.1
=====================  ============  ===========  ======  ===============
OLMo-7B-0724-Instruct  0.40          0.51 +/-.10  0.54    yes
Llama-3-8B-Instruct    0.48          0.64 +/-.09  0.64    yes
=====================  ============  ===========  ======  ===============

Adjudication raised 11 OLMo answers and 16 Llama answers to correct. The
matched ``shots1_context`` answers were also read by hand, and none was
wrong, so none was lowered. Both models stay within +/-0.1 of the paper
under a stricter reading of the borderline cases (0.49 and 0.59) and a more
lenient one (0.52 and 0.67), so the conclusion does not depend on those
calls.

The decisions are in ``examples/medlingo_shots1_context_adjudication.csv``:
one row per answer whose score changed (model, 1-based row ``item`` of
``questions.csv``, string-match and adjudicated score, and the reason).
Every other answer keeps its string-match score. The file holds no MedLingo
text, so it can ship without the unlicensed dataset. ``--adjudication``
applies it to a fresh run and warns when that run's string-match scores
differ from the ones the decisions were made on.

SmolLM2-135M (base), CPU, about one minute for all configurations, as a
small-model reference:

=================  ===========  =====  ================
Configuration      Accuracy     ECE    Selective @50%
=================  ===========  =====  ================
shots1_context     0.09 +/-.06  0.27   0.12
shots0_context     0.12 +/-.06  0.18   0.16
shots1_nocontext   0.05 +/-.04  0.27   0.10
shots0_nocontext   0.04 +/-.04  0.19   0.06
=================  ===========  =====  ================

Findings for the two 7-8B models:

- E2: the minimal clinical sentence is the largest effect, adding 10 to 14
  points with one shot (OLMo 0.30 to 0.40, Llama 0.34 to 0.48).
- E1: the one-shot demonstration adds 6 to 10 points with context (OLMo
  0.34 to 0.40, Llama 0.38 to 0.48) and 4 to 5 points without it.
- E4: confidence ranks answers well, since the most confident half is far
  more accurate than the whole set (OLMo 0.62 vs 0.40, Llama 0.78 vs 0.48),
  but ECE of 0.19 to 0.30 shows the probabilities themselves are poorly
  calibrated.
- Scoring: on ``shots1_context`` string matching underestimates accuracy by
  11 to 16 points against manual adjudication, and the other configurations
  were not adjudicated, so their absolute numbers are approximate. They
  remain comparable with each other because every configuration is scored
  the same way.
"""

import argparse
import csv
import json
import tempfile
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from scipy.stats import spearmanr
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from pyhealth.datasets import MedLingoDataset, get_dataloader
from pyhealth.models import JargonExpansionLLM
from pyhealth.models.jargon_expansion_llm import jargon_expansion_metrics
from pyhealth.tasks import ClinicalJargonExpansion
from pyhealth.tasks.clinical_jargon_expansion import DEMONSTRATION_WITH_CONTEXT

DEFAULT_MODEL = "allenai/OLMo-7B-0724-Instruct-hf"
ADJUDICATED_CONFIGURATION = "shots1_context"
TINY_RANDOM_MODEL = "tiny-random"


class AblationConfiguration(NamedTuple):
    name: str
    shots: int
    context: bool


# E1 varies the demonstration and E2 the clinical sentence; E4 (calibration)
# is measured in every configuration. E3 (retrieval) was dropped, see above.
CONFIGURATIONS = [
    AblationConfiguration("shots1_context", shots=1, context=True),
    AblationConfiguration("shots0_context", shots=0, context=True),
    AblationConfiguration("shots1_nocontext", shots=1, context=False),
    AblationConfiguration("shots0_nocontext", shots=0, context=False),
]

# Made-up items for the offline smoke test, in MedLingo's format:
# (term, expansion, clinical sentence, frequency). They are not real data.
SYNTHETIC_ITEMS = [
    ("PRN", "as needed", "a pain pill is given PRN", 900.0),
    ("HTN", "hypertension", "a history of HTN", 800.0),
    ("NPO", "nothing by mouth", "the patient is kept NPO", 300.0),
    ("EOMI", "extraocular movements intact", "the eye exam shows EOMI", 120.0),
    ("WWP", "warm and well perfused", "the extremities are WWP", 40.0),
    ("NGTD", "no growth to date", "the blood culture is NGTD", 10.0),
]
SYNTHETIC_QUESTION = (
    DEMONSTRATION_WITH_CONTEXT
    + " In a clinical note that mentions {sentence}, {term} stands for"
)


def parse_arguments() -> argparse.Namespace:
    """Reads the command line and fills in the default model."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="Folder with MedLingo's questions.csv")
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Use built-in synthetic items and frequencies",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=(
            f"Hugging Face model id, or '{TINY_RANDOM_MODEL}' for an offline "
            f"random model. Defaults to {TINY_RANDOM_MODEL} with --synthetic "
            f"and to {DEFAULT_MODEL} otherwise."
        ),
    )
    parser.add_argument(
        "--frequency-csv", help="CSV with columns term,frequency for H1 analysis"
    )
    parser.add_argument(
        "--adjudication",
        help="CSV of manual decisions (model,item,string_match,adjudicated)",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--output-dir", default="medlingo_results")
    parser.add_argument("--cache-dir", default=None)
    arguments = parser.parse_args()
    if not arguments.synthetic and not arguments.root:
        parser.error("pass --root with MedLingo's folder, or --synthetic")
    if arguments.model is None:
        arguments.model = TINY_RANDOM_MODEL if arguments.synthetic else DEFAULT_MODEL
    return arguments


def write_csv(path: Path, header: list[str], rows: list[list[object]]) -> Path:
    """Writes a small CSV file and returns its path."""
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def write_synthetic_files(folder: Path) -> Path:
    """Writes synthetic questions and frequencies into ``folder``.

    Returns the frequency path; the questions go to
    ``folder / "questions.csv"`` so ``folder`` works as the dataset root.
    """
    write_csv(
        folder / "questions.csv",
        ["word1", "word2", "question", "answer"],
        [
            [
                term,
                expansion,
                SYNTHETIC_QUESTION.format(term=term, sentence=sentence),
                expansion,
            ]
            for term, expansion, sentence, _ in SYNTHETIC_ITEMS
        ],
    )
    return write_csv(
        folder / "frequencies.csv",
        ["term", "frequency"],
        [[term, frequency] for term, _, _, frequency in SYNTHETIC_ITEMS],
    )


def tiny_random_language_model() -> tuple[GPT2LMHeadModel, PreTrainedTokenizerFast]:
    """Builds a one-layer random GPT-2 whose vocabulary covers the synthetic items."""
    splitter = pre_tokenizers.Whitespace()
    synthetic_texts = []
    for term, expansion, sentence, _ in SYNTHETIC_ITEMS:
        synthetic_texts.append(SYNTHETIC_QUESTION.format(term=term, sentence=sentence))
        synthetic_texts.append(expansion)
    vocabulary = {"<pad>": 0, "<eos>": 1, "<unk>": 2}
    for text in synthetic_texts:
        for word, _ in splitter.pre_tokenize_str(text):
            vocabulary.setdefault(word, len(vocabulary))
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = splitter
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(vocabulary),
        n_positions=128,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    return GPT2LMHeadModel(config), tokenizer


def build_model(arguments: argparse.Namespace) -> JargonExpansionLLM:
    """Loads the requested language model, on GPU in fp16 when available."""
    if arguments.model == TINY_RANDOM_MODEL:
        language_model, tokenizer = tiny_random_language_model()
        return JargonExpansionLLM(
            language_model=language_model,
            tokenizer=tokenizer,
            max_new_tokens=arguments.max_new_tokens,
        )
    model_kwargs = {}
    if torch.cuda.is_available():
        model_kwargs = {"torch_dtype": torch.float16, "device_map": "auto"}
    return JargonExpansionLLM(
        model_name=arguments.model,
        max_new_tokens=arguments.max_new_tokens,
        model_kwargs=model_kwargs,
    )


def load_frequencies(path: str | Path | None) -> dict[str, float]:
    """Reads a ``term,frequency`` CSV into an uppercase-term dictionary."""
    if path is None:
        return {}
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return {
            row["term"].strip().upper(): float(row["frequency"])
            for row in csv.DictReader(stream)
            if row.get("term") and row.get("frequency")
        }


def frequency_analysis(
    records: list[dict[str, object]], frequencies: dict[str, float]
) -> dict[str, float]:
    """H1 of the paper: is accuracy higher for more frequent terms?"""
    paired = [
        (frequencies[record["term"].upper()], float(record["correct"]))
        for record in records
        if record["term"].upper() in frequencies
    ]
    if len(paired) < 3:
        return {}
    term_frequencies = np.array([frequency for frequency, _ in paired])
    correctness = np.array([correct for _, correct in paired])
    low_cut, high_cut = np.quantile(term_frequencies, [1 / 3, 2 / 3])
    terciles = {
        "accuracy_low_frequency": term_frequencies <= low_cut,
        "accuracy_mid_frequency": (term_frequencies > low_cut)
        & (term_frequencies <= high_cut),
        "accuracy_high_frequency": term_frequencies > high_cut,
    }
    analysis = {
        name: float(correctness[in_tercile].mean())
        for name, in_tercile in terciles.items()
        if in_tercile.any()
    }
    # Spearman is undefined when every answer is right or every answer is wrong.
    if correctness.min() != correctness.max():
        analysis["spearman_frequency_correct"] = float(
            spearmanr(term_frequencies, correctness).statistic
        )
    analysis["items_with_frequency"] = len(paired)
    return analysis


def run_configuration(
    dataset: MedLingoDataset,
    model: JargonExpansionLLM,
    task: ClinicalJargonExpansion,
    batch_size: int,
) -> list[dict[str, object]]:
    """Runs one configuration and returns one record per MedLingo item."""
    samples = dataset.set_task(task)
    loader = get_dataloader(samples, batch_size=batch_size, shuffle=False)
    records = []
    for batch in loader:
        output = model(**batch)
        for index, term in enumerate(batch["term"]):
            records.append(
                {
                    "item": int(batch["patient_id"][index]) + 1,
                    "term": term,
                    "prompt": output["prompt"][index],
                    "generated": output["generated"][index],
                    "answer": output["answer"][index],
                    "reference": batch["expansion"][index],
                    "accepted_expansions": " | ".join(
                        batch["accepted_expansions"][index]
                    ),
                    "confidence": float(output["y_prob"][index]),
                    "correct": int(output["correct"][index]),
                }
            )
    return records


def load_adjudication(path: str | Path, model_name: str) -> dict[int, tuple[int, int]]:
    """Reads the manual decisions for one model as item -> (string match, adjudicated)."""
    with open(path, newline="", encoding="utf-8") as stream:
        return {
            int(row["item"]): (int(row["string_match"]), int(row["adjudicated"]))
            for row in csv.DictReader(stream)
            if row["model"] == model_name
        }


def adjudicate(
    records: list[dict[str, object]], decisions: dict[int, tuple[int, int]]
) -> dict[str, float]:
    """Applies manual decisions to string-match records and reports the result."""
    if not decisions:
        raise ValueError("the adjudication file has no rows for this model")
    by_item = {record["item"]: record for record in records}
    missing = sorted(set(decisions) - set(by_item))
    if missing:
        raise ValueError(f"adjudicated items {missing} are not in this run")
    changed = [
        item
        for item, (string_match, _) in decisions.items()
        if by_item[item]["correct"] != string_match
    ]
    if changed:
        print(
            f"Warning: items {sorted(changed)} scored differently than in the "
            "adjudicated run; their decisions may not fit these answers"
        )
    scores = [
        decisions[record["item"]][1]
        if record["item"] in decisions
        else record["correct"]
        for record in records
    ]
    return {
        "adjudicated_accuracy": float(np.mean(scores)),
        "adjudicated_items": len(decisions),
        "adjudication_mismatches": len(changed),
    }


def summarize(
    records: list[dict[str, object]], frequencies: dict[str, float]
) -> dict[str, float]:
    """Accuracy with its 95% interval, E4 calibration and H1."""
    summary = jargon_expansion_metrics(
        [record["correct"] for record in records],
        [record["confidence"] for record in records],
    )
    summary["items"] = len(records)
    accuracy = summary["accuracy"]
    half_width = 1.96 * np.sqrt(accuracy * (1 - accuracy) / len(records))
    summary["accuracy_95ci_half_width"] = float(half_width)
    summary.update(frequency_analysis(records, frequencies))
    return summary


def write_records(path: Path, records: list[dict[str, object]]) -> None:
    """Writes the per-item records of one configuration for adjudication."""
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def run_pipeline(
    arguments: argparse.Namespace,
    root: str | Path,
    frequency_path: str | Path | None,
) -> dict[str, dict[str, float]]:
    """Loads data and model, runs every configuration and saves the results."""
    output_dir = Path(arguments.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = MedLingoDataset(root=str(root), cache_dir=arguments.cache_dir)
    model = build_model(arguments)
    frequencies = load_frequencies(frequency_path)
    summaries = {}
    for configuration in CONFIGURATIONS:
        task = ClinicalJargonExpansion(
            shots=configuration.shots, context=configuration.context
        )
        records = run_configuration(dataset, model, task, arguments.batch_size)
        write_records(output_dir / f"{configuration.name}.csv", records)
        summary = summarize(records, frequencies)
        if arguments.adjudication and configuration.name == ADJUDICATED_CONFIGURATION:
            decisions = load_adjudication(arguments.adjudication, arguments.model)
            summary.update(adjudicate(records, decisions))
        summaries[configuration.name] = summary
        print(configuration.name, json.dumps(summary, indent=2))
    with (output_dir / "summary.json").open("w") as stream:
        json.dump({"model": arguments.model, "results": summaries}, stream, indent=2)
    return summaries


def main() -> None:
    """Runs on real MedLingo, or on synthetic files in a temporary folder."""
    arguments = parse_arguments()
    if not arguments.synthetic:
        run_pipeline(arguments, arguments.root, arguments.frequency_csv)
        return
    with tempfile.TemporaryDirectory() as folder:
        synthetic_root = Path(folder)
        frequency_path = write_synthetic_files(synthetic_root)
        if arguments.cache_dir is None:
            arguments.cache_dir = str(synthetic_root / "cache")
        run_pipeline(
            arguments, synthetic_root, arguments.frequency_csv or frequency_path
        )


if __name__ == "__main__":
    main()
