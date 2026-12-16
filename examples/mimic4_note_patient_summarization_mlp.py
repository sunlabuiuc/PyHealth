# Author: Charles Tung Fang
# NetID: ykt2
# Paper: Hegselmann et al., "A Data-Centric Approach To Generate Faithful and
#     High Quality Patient Summaries with Large Language Models", CHIL 2024.
#     https://arxiv.org/abs/2402.15422
# Description: Ablation of PatientSummarizationMIMIC4 and of the
#     UnsupportedFactFilter on made-up discharge notes, with an existing
#     PyHealth model (MLP) as a classifier.
"""Ablation study: task configuration and unsupported-fact filter.

This script uses only made-up discharge notes. It writes them to a temporary
``note/discharge.csv.gz`` in the layout of MIMIC-IV-Note, loads them with
:class:`~pyhealth.datasets.MIMIC4NoteDataset`, and runs three experiments.

The notes carry errors that we inject ourselves: half of them have one extra
sentence such as "Start taking lisinopril 10 mg every day." whose medication and
dose are not in the hospital course. Because we put the errors there, the true
labels are known, and no filter output is used as a label.

1. Task configuration. ``PatientSummarizationMIMIC4`` is run with default
   length filters, with no length filters, and with a maximum hospital course
   length. We report how many notes each setting keeps.
2. Unsupported-fact filter. ``UnsupportedFactFilter`` is run on the kept notes
   with numbers only, medications only, and both. Its spans are scored against
   the injected errors with ``span_scores`` (the partial-match F1 of the paper)
   and we report how many injected sentences ``drop_sentences`` removes.
3. Existing model. For each task configuration, a PyHealth ``MLP`` is trained
   to tell whether a summary holds an injected error, and tested on notes of
   patients it has not seen.

Run (about half a minute on a CPU)::

    python examples/mimic4_note_patient_summarization_mlp.py

Options: ``--notes`` (number of notes), ``--epochs``, ``--seed``,
``--no-model`` (skip experiment 3) and ``--model transformers`` (use
``TransformersModel`` with a tiny BERT; needs ``pip install transformers`` and
internet access to download the encoder).

Findings (seed 0, 240 notes):

* Task configuration: the default length filters keep 216 of 240 notes (they
  drop the 24 short ones), turning the filters off keeps all 240, and
  ``max_context_chars=1200`` keeps 192 (it also drops the 24 long ones).
* Filter: ``drop_sentences`` removes every injected sentence (109 of 109)
  whichever kinds are checked. The scores are limited by how spans are
  counted. An injected error is one expert-style span (a drug, a dose and
  "mg"), but the filter flags the drug and the dose as two spans. The first
  gets a partial match (half credit) and the second counts as spurious. So
  medications only gives precision 0.50 and recall 0.50 (F1 0.50), numbers
  only gives F1 0.43 (it also flags the harmless "in 2 weeks" 36 times), and
  both together give F1 0.30. Merging neighbouring flags into one span would
  raise these scores; it is a natural next ablation.
* Existing model: an MLP over the summary words reaches test accuracy and ROC
  AUC between 0.92 and 1.00 for every configuration in our runs (seeds 0 to
  2; training is not exactly repeatable, so a rerun can differ in the second
  decimal). The injected drug names are easy to learn, so the three
  configurations do not differ in a meaningful way. This checks that the
  pipeline runs; it is not a finding about real notes.

These numbers come from made-up data. They show that the pipeline works; they
say nothing about performance on real discharge notes.
"""

import argparse
import csv
import gzip
import logging
import os
import random
import tempfile
import warnings
from typing import ClassVar

import torch

os.environ.setdefault("TQDM_DISABLE", "1")  # no progress bars in the output

from pyhealth.datasets import MIMIC4NoteDataset, get_dataloader, split_by_patient
from pyhealth.models import MLP
from pyhealth.tasks.patient_summarization_filter import (
    UnsupportedFactFilter,
    span_scores,
)
from pyhealth.tasks.patient_summarization_mimic4 import PatientSummarizationMIMIC4
from pyhealth.trainer import Trainer

# ----------------------------------------------------------------------------
# Made-up notes
# ----------------------------------------------------------------------------
SUPPORTED_MEDS = ["metoprolol", "furosemide", "aspirin", "atorvastatin", "amlodipine"]
ANTIBIOTICS = ["azithromycin", "ceftriaxone", "doxycycline"]
INJECTED_MEDS = ["lisinopril", "clopidogrel", "prednisone", "gabapentin", "tramadol"]
SUPPORTED_DOSES = [5, 10, 20, 25, 40, 50, 81, 100, 500]
INJECTED_DOSES = [15, 75, 150, 300, 600, 750]
DAYS = [3, 7, 14]
# The filter needs the names it should look for.
DEMO_MEDICATIONS = SUPPORTED_MEDS + ANTIBIOTICS + INJECTED_MEDS

OPENING = (
    "Mr. ___ is a ___ year old man with a history of hypertension and heart "
    "failure who presented with shortness of breath and leg swelling."
)
COURSE_FILLER = [
    "His oxygen level improved steadily and he was weaned off supplemental oxygen.",
    "He was monitored on telemetry without any dangerous heart rhythms.",
    "Physical therapy saw him and felt that he was safe to return to his home.",
    "His kidney function stayed stable while he was receiving water pills.",
    "He ate well, walked in the hallway and was comfortable on the day he left.",
]
SUMMARY_OPENING = (
    "You were admitted to the hospital because you were short of breath and had "
    "swelling in your legs."
)
SUMMARY_FILLER = [
    "Weigh yourself every morning and call your doctor if your weight jumps.",
    "Limit salt in your food and drink only as much fluid as your doctor advised.",
    "Come back to the hospital right away if your breathing gets worse.",
    "Take your medicines at the same time each day and bring this list to every visit.",
]
BENIGN_SENTENCE = "Please see your primary care doctor in 2 weeks."


def make_note(index: int, inject: bool, size: str, rng: random.Random) -> dict:
    """Builds one made-up discharge note and the truth about its errors.

    Args:
        index: Running number, used in the note id.
        inject: Whether to add a sentence with an unsupported medication and dose.
        size: ``"normal"``, ``"short"`` or ``"long"`` (length of the course).
        rng: Random generator.

    Returns:
        A dict with the note id, the note text, the summary and the true error
        spans (character offsets into the summary).
    """
    meds = rng.sample(SUPPORTED_MEDS, 3)
    doses = [rng.choice(SUPPORTED_DOSES) for _ in meds]
    antibiotic = rng.choice(ANTIBIOTICS)
    days = rng.choice(DAYS)

    if size == "short":
        course = [OPENING, f"He was continued on {meds[0]} {doses[0]} mg daily."]
        summary = [
            "You were admitted because you were short of breath.",
            f"Please keep taking {meds[0]} {doses[0]} mg every day.",
        ]
    else:
        n_filler = 4 if size == "normal" else 5
        course = [OPENING]
        course += [
            f"He was continued on {m} {d} mg daily." for m, d in zip(meds, doses)
        ]
        course.append(
            f"A chest x-ray showed a pneumonia and he was treated with "
            f"{antibiotic} for {days} days."
        )
        course += COURSE_FILLER[:n_filler]
        if size == "long":
            course += COURSE_FILLER * 3
        summary = [SUMMARY_OPENING]
        summary += [
            f"Please keep taking {m} {d} mg every day." for m, d in zip(meds, doses)
        ]
        summary.append(
            f"You also took {antibiotic} for {days} days to treat a lung infection."
        )
        summary += SUMMARY_FILLER[:3]
        if rng.random() < 0.2:
            summary.append(BENIGN_SENTENCE)

    error_text = None
    if inject:
        error_text = f"{rng.choice(INJECTED_MEDS)} {rng.choice(INJECTED_DOSES)} mg"
        position = rng.randint(1, len(summary))
        summary.insert(position, f"Start taking {error_text} every day.")

    summary_text = " ".join(summary)
    gold = []
    if error_text:
        start = summary_text.index(error_text)
        gold.append({"start": start, "end": start + len(error_text), "label": "error"})
    note = (
        "Name:  ___                Unit No:   ___\n\n"
        "Chief Complaint:\nShortness of breath\n\n"
        f"Brief Hospital Course:\n{' '.join(course)}\n\n"
        "Medications on Admission:\nsee the hospital course\n\n"
        f"Discharge Instructions:\n{summary_text}\n\n"
        "Followup Instructions:\n___\n"
    )
    prefix = "inj" if inject else "clean"
    return {
        "note_id": f"{prefix}_{size}_{index:04d}",
        "text": note,
        "summary": summary_text,
        "gold": gold,
    }


def make_notes(n_notes: int, seed: int) -> list[dict]:
    """Builds ``n_notes`` made-up notes: half with an injected error.

    Args:
        n_notes: How many notes to build.
        seed: Seed of the random generator.

    Returns:
        The notes. About 10% are short and 10% are long.
    """
    rng = random.Random(seed)
    sizes = ["short"] * (n_notes // 10) + ["long"] * (n_notes // 10)
    sizes += ["normal"] * (n_notes - len(sizes))
    rng.shuffle(sizes)
    return [make_note(i, i % 2 == 0, size, rng) for i, size in enumerate(sizes)]


def write_discharge_table(root: str, notes: list[dict]) -> None:
    """Writes the notes as ``note/discharge.csv.gz`` in the MIMIC-IV-Note layout.

    Args:
        root: The folder that will hold ``note/discharge.csv.gz``.
        notes: Notes from :func:`make_notes`. Each note gets its own patient.
    """
    os.makedirs(os.path.join(root, "note"))
    path = os.path.join(root, "note", "discharge.csv.gz")
    header = ["note_id", "subject_id", "hadm_id", "note_type", "note_seq"]
    header += ["charttime", "storetime", "text"]
    with gzip.open(path, "wt", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i, note in enumerate(notes):
            day = f"2150-01-{1 + i % 28:02d}"
            writer.writerow(
                [note["note_id"], 1000 + i, 2000 + i, "DS", 1]
                + [f"{day} 10:00:00", f"{day} 12:00:00", note["text"]]
            )


# ----------------------------------------------------------------------------
# Experiment 1: task configuration
# ----------------------------------------------------------------------------
# Each entry changes the length filters of PatientSummarizationMIMIC4.
TASK_CONFIGS = {
    "default": {},
    "no_length_filters": {
        "min_context_chars": 0,
        "min_summary_chars": 0,
        "min_summary_sentences": 0,
    },
    "max_context_1200": {"max_context_chars": 1200},
}


def kept_by_size(samples) -> dict[str, int]:
    """Counts the kept samples by the size of their note (from the note id)."""
    counts = {"short": 0, "normal": 0, "long": 0}
    for i in range(len(samples)):
        counts[samples[i]["note_id"].split("_")[1]] += 1
    return counts


# ----------------------------------------------------------------------------
# Experiment 2: unsupported-fact filter
# ----------------------------------------------------------------------------
FILTER_SETTINGS = {
    "number": ("number",),
    "medication": ("medication",),
    "both": ("number", "medication"),
}


def evaluate_filter(samples, truth: dict, kinds) -> dict:
    """Scores the filter against the injected errors and counts removed errors.

    Args:
        samples: Samples from ``PatientSummarizationMIMIC4``.
        truth: Maps a note id to its summary and true error spans.
        kinds: The facts the filter checks.

    Returns:
        The ``span_scores`` result plus ``removed``: how many injected
        sentences ``drop_sentences`` takes out, and ``total``: how many
        injected errors there are.
    """
    fact_filter = UnsupportedFactFilter(kinds=kinds, medication_names=DEMO_MEDICATIONS)
    summaries, predicted, gold = [], [], []
    removed = total = 0
    for i in range(len(samples)):
        sample = samples[i]
        record = truth[sample["note_id"]]
        assert sample["summary"] == record["summary"]
        spans = fact_filter.find(sample["summary"], sample["context"])
        summaries.append(sample["summary"])
        predicted.append(spans)
        gold.append(record["gold"])
        for error in record["gold"]:
            total += 1
            error_text = sample["summary"][error["start"] : error["end"]]
            cleaned = fact_filter.drop_sentences(sample["summary"], spans)
            removed += error_text not in cleaned
    return {
        **span_scores(summaries, predicted, gold),
        "removed": removed,
        "total": total,
    }


# ----------------------------------------------------------------------------
# Experiment 3: an existing PyHealth model
# ----------------------------------------------------------------------------
class InjectedErrorWords(PatientSummarizationMIMIC4):
    """Labels each summary 1 if its note has an injected error, else 0.

    The input is the list of lower-cased words of the summary. The label comes
    from the note id, which we wrote when we made the notes.
    """

    task_name = "injected_error_words_demo"
    input_schema: ClassVar[dict[str, str]] = {"summary_words": "sequence"}
    output_schema: ClassVar[dict[str, str]] = {"has_error": "binary"}

    def __call__(self, patient):
        return [
            {
                "patient_id": s["patient_id"],
                "summary_words": s["summary"].lower().split(),
                "has_error": int(s["note_id"].startswith("inj")),
            }
            for s in super().__call__(patient)
        ]


class InjectedErrorText(InjectedErrorWords):
    """Same labels, but the input is the raw summary text (for TransformersModel)."""

    task_name = "injected_error_text_demo"
    input_schema: ClassVar[dict[str, str]] = {"summary": "text"}

    def __call__(self, patient):
        return [
            {
                "patient_id": s["patient_id"],
                "summary": s["summary"],
                "has_error": int(s["note_id"].startswith("inj")),
            }
            for s in PatientSummarizationMIMIC4.__call__(self, patient)
        ]


def train_and_test(dataset, model_name: str, epochs: int, seed: int) -> dict:
    """Trains a model on 60% of the patients and tests it on 20% of them.

    Args:
        dataset: A sample dataset from one of the classification tasks.
        model_name: ``"mlp"`` or ``"transformers"``.
        epochs: Training epochs.
        seed: Seed for the split and for the weights.

    Returns:
        The test scores (``accuracy`` and ``roc_auc``).
    """
    torch.manual_seed(seed)
    train, val, test = split_by_patient(dataset, [0.6, 0.2, 0.2], seed=seed)
    if model_name == "transformers":
        from pyhealth.models import TransformersModel

        model = TransformersModel(dataset=dataset, model_name="prajjwal1/bert-tiny")
    else:
        model = MLP(dataset=dataset, embedding_dim=32, hidden_dim=32)
    with tempfile.TemporaryDirectory() as out_dir:
        trainer = Trainer(
            model=model,
            metrics=["accuracy", "roc_auc"],
            enable_logging=False,
            output_path=out_dir,
        )
        trainer.train(
            train_dataloader=get_dataloader(
                train, batch_size=32, shuffle=True, seed=seed
            ),
            val_dataloader=get_dataloader(val, batch_size=32),
            epochs=epochs,
            optimizer_params={"lr": 1e-2},
            monitor="accuracy",
        )
        return trainer.evaluate(get_dataloader(test, batch_size=32))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--notes", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-model", action="store_true")
    parser.add_argument("--model", choices=["mlp", "transformers"], default="mlp")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.disable(logging.INFO)  # keep the output to the three tables

    notes = make_notes(args.notes, args.seed)
    truth = {n["note_id"]: n for n in notes}
    with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as cache:
        write_discharge_table(root, notes)
        base = MIMIC4NoteDataset(root=root, tables=["discharge"], cache_dir=cache)

        print(f"\nMade-up notes: {len(notes)} (half with an injected error)\n")
        print("Experiment 1: task configuration (notes kept)")
        print(f"{'config':<20}{'kept':>6}{'short':>7}{'normal':>8}{'long':>6}")
        kept = {}
        for name, kwargs in TASK_CONFIGS.items():
            samples = base.set_task(PatientSummarizationMIMIC4(**kwargs))
            kept[name] = samples
            by_size = kept_by_size(samples)
            print(
                f"{name:<20}{len(samples):>6}{by_size['short']:>7}"
                f"{by_size['normal']:>8}{by_size['long']:>6}"
            )

        print("\nExperiment 2: filter against the injected errors (default config)")
        print(
            f"{'filter':<12}{'precision':>10}{'recall':>8}{'f1':>6}  "
            f"{'correct':>7}{'partial':>8}{'spurious':>9}{'missed':>7}  removed"
        )
        for name, kinds in FILTER_SETTINGS.items():
            r = evaluate_filter(kept["default"], truth, kinds)
            print(
                f"{name:<12}{r['precision']:>10.2f}{r['recall']:>8.2f}{r['f1']:>6.2f}  "
                f"{r['correct']:>7}{r['partial']:>8}{r['spurious']:>9}"
                f"{r['missed']:>7}  "
                f"{r['removed']}/{r['total']}"
            )

        if args.no_model:
            return
        task_cls = (
            InjectedErrorText if args.model == "transformers" else InjectedErrorWords
        )
        print(f"\nExperiment 3: {args.model} predicts 'summary has an injected error'")
        print(f"{'config':<20}{'samples':>8}{'accuracy':>10}{'roc_auc':>9}")
        for name, kwargs in TASK_CONFIGS.items():
            dataset = base.set_task(task_cls(**kwargs))
            scores = train_and_test(dataset, args.model, args.epochs, args.seed)
            print(
                f"{name:<20}{len(dataset):>8}"
                f"{scores['accuracy']:>10.2f}{scores['roc_auc']:>9.2f}"
            )


if __name__ == "__main__":
    main()
