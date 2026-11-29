"""Train a pretrained SleepQA reader and shorten the passage.

The paper's best reader, given the correct passage, reached 0.61 exact
match and 0.73 token-level F1 (BioBERT-BioASQ). This script starts from
DistilBERT already trained for answer spans, trains it on SleepQA, then
scores the full passage and windows of 64, 96, and 128 words. A window
is used only when the answer is still inside it.

The paper scores are written to examples/sleepqa_extractiveqa_results.md.
With no arguments, the script builds a few fake rows and a small reader
so a reviewer can run it without the SleepQA files. That run writes
examples/sleepqa_extractiveqa_synthetic.md and does not replace the
paper scores.

Examples:
    python examples/sleepqa_extractiveqa_sleepqareader.py

    python examples/sleepqa_extractiveqa_sleepqareader.py \
        --oracle-dir /path/to/SleepQA/data/training/oracle
"""

import argparse
import json
import tempfile
from pathlib import Path

import torch

from pyhealth.datasets import (
    SleepQADataset,
    create_sample_dataset,
    get_dataloader,
    write_sleepqa_csv,
)
from pyhealth.models import SleepQAReader
from pyhealth.tasks.sleepqa import answer_word_span, shorten_passage

PAPER_EM = 0.61
PAPER_F1 = 0.73
WINDOWS = [("full", None), ("64", 64), ("96", 96), ("128", 128)]


def em_and_f1(pred: str, gold: str) -> tuple[int, float]:
    """Exact match and token F1, both on lowercased words."""
    pred_words = pred.lower().split()
    gold_words = gold.lower().split()
    exact = int(pred_words == gold_words)
    if not pred_words or not gold_words:
        return exact, 0.0
    left = {}
    for word in gold_words:
        left[word] = left.get(word, 0) + 1
    overlap = 0
    for word in pred_words:
        if left.get(word, 0) > 0:
            overlap += 1
            left[word] -= 1
    if overlap == 0:
        return exact, 0.0
    precision = overlap / len(pred_words)
    recall = overlap / len(gold_words)
    f1 = 2 * precision * recall / (precision + recall)
    return exact, f1


def apply_window(samples: list[dict], max_words: int | None) -> tuple[list[dict], int]:
    """Shorten each passage. Count how often a prefix would drop the answer."""
    if max_words is None:
        return [dict(sample) for sample in samples], 0
    kept = []
    cut = 0
    for sample in samples:
        text, prefix_cut = shorten_passage(
            sample["passage"], sample["answer"], max_words
        )
        if prefix_cut:
            cut += 1
        if text is None:
            continue
        span = answer_word_span(text, sample["answer"])
        if span is None:
            continue
        row = dict(sample)
        row["passage"] = text
        row["start"] = span[0]
        row["end"] = span[1]
        kept.append(row)
    return kept, cut


def write_fake_oracle(oracle_dir: str) -> None:
    """Write a few made-up oracle files. No SleepQA download."""
    filler = " ".join(f"word{i}" for i in range(100))
    early = {
        "question": "what helps sleep?",
        "answers": ["warm milk"],
        "ctxs": [{"text": "warm milk helps sleep at night"}],
    }
    late = {
        "question": "what helps sleep later?",
        "answers": ["warm milk"],
        "ctxs": [{"text": f"{filler} warm milk helps sleep"}],
    }
    root = Path(oracle_dir)
    root.mkdir(parents=True, exist_ok=True)
    files = {
        "sleep-train.json": [early, late, early, late],
        "sleep-dev.json": [early],
        "sleep-test.json": [early, late],
    }
    for name, rows in files.items():
        (root / name).write_text(json.dumps(rows))


def train_reader(
    samples: list[dict],
    epochs: int,
    batch_size: int,
    lr: float,
    model_name: str,
    tiny: bool = False,
):
    """Load the reader and train it on these samples."""
    torch.manual_seed(0)
    data = create_sample_dataset(
        samples,
        {"question": "text", "passage": "text"},
        {"answer": "text"},
        dataset_name="sleepqa",
    )
    model = SleepQAReader(data, model_name=model_name, tiny=tiny)
    if torch.backends.mps.is_available():
        model.to("mps")
    model.train()
    if epochs == 0:
        return model
    loader = get_dataloader(data, batch_size=batch_size, shuffle=True, seed=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for _ in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            optimizer.step()
    return model


def score_reader(model: SleepQAReader, samples: list[dict]) -> tuple[float, float]:
    """Mean exact match and token F1."""
    model.eval()
    exact_scores = []
    f1_scores = []
    batch_size = 8
    with torch.no_grad():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            predicted = model.predict(
                [row["question"] for row in chunk],
                [row["passage"] for row in chunk],
            )
            for pred, row in zip(predicted, chunk):
                exact, f1 = em_and_f1(pred, row["answer"])
                exact_scores.append(exact)
                f1_scores.append(f1)
    return (
        sum(exact_scores) / len(exact_scores),
        sum(f1_scores) / len(f1_scores),
    )


def write_report(
    path: Path,
    rows: list[dict],
    train_size: int,
    test_size: int,
    epochs: int,
    synthetic: bool = False,
) -> None:
    """Save the table and a short note about the paper's score."""
    if synthetic:
        setup = [
            "Setup: made-up rows and a small random reader.",
            "This file only checks that the script runs with no SleepQA files.",
            "The paper comparison is in sleepqa_extractiveqa_results.md.",
        ]
    else:
        setup = [
            "Setup: DistilBERT trained for answer spans, then trained on SleepQA.",
            "This run uses DistilBERT, already trained on answer spans,",
            "then trained one more time on a slice of SleepQA.",
        ]
    lines = [
        "# SleepQA shortening experiment",
        "",
        *setup,
        f"Train rows: {train_size}. Test rows: {test_size}. Epochs: {epochs}.",
        "One model is trained on the full passages, then scored on each window.",
        "Each window keeps the answer in the passage.",
        "`prefix cut` is how many test passages would lose the answer",
        "if we kept only the first words and did not slide the window.",
        "",
        "The paper's BioBERT-BioASQ reader, given the correct passage,",
        f"reached {PAPER_EM:.2f} exact match and {PAPER_F1:.2f} token-level F1.",
        "",
        "| window | test rows | prefix cut | exact match | token F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {row['n']} | {row['cut']} | "
            f"{row['em']:.3f} | {row['f1']:.3f} |"
        )
    lines.extend(
        [
            "",
            "Passages are about 100 to 150 words. A 128-word prefix usually",
            "still holds the answer. A 64-word prefix often cuts it off.",
            "That is why the script slides the window instead of always",
            "keeping the first words.",
            "",
            "Compare these scores with the paper's 0.61 exact match and",
            "0.73 token-level F1. The paper trained BioBERT-BioASQ",
            "on all 4,000 SleepQA training rows.",
            "",
        ]
    )
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--oracle-dir",
        default=None,
        help="Public SleepQA oracle folder. Omit this to use fake rows.",
    )
    parser.add_argument("--train-size", type=int, default=200)
    parser.add_argument("--test-size", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased-distilled-squad",
    )
    args = parser.parse_args()
    synthetic = args.oracle_dir is None
    torch.manual_seed(0)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        oracle_dir = args.oracle_dir
        if synthetic:
            oracle_dir = str(root / "oracle")
            write_fake_oracle(oracle_dir)
        write_sleepqa_csv(
            oracle_dir,
            str(root / "sleepqa.csv"),
            train_limit=args.train_size,
            dev_limit=20,
            test_limit=args.test_size,
        )
        dataset = SleepQADataset(str(root), cache_dir=root / "cache")
        samples = list(dataset.set_task())
    train = [row for row in samples if row["split"] == "train"]
    test = [row for row in samples if row["split"] == "test"]
    if not train or not test:
        raise ValueError("Need both train and test rows")

    model = train_reader(
        train,
        args.epochs,
        args.batch_size,
        args.lr,
        args.model_name,
        tiny=synthetic,
    )
    results = []
    for name, max_words in WINDOWS:
        test_rows, cut = apply_window(test, max_words)
        exact, f1 = score_reader(model, test_rows)
        results.append(
            {
                "name": name,
                "n": len(test_rows),
                "cut": cut,
                "em": exact,
                "f1": f1,
            }
        )
        print(
            f"window {name}: n={len(test_rows)} prefix_cut={cut} "
            f"em={exact:.3f} f1={f1:.3f}"
        )

    report_name = (
        "sleepqa_extractiveqa_synthetic.md"
        if synthetic
        else "sleepqa_extractiveqa_results.md"
    )
    report = Path(__file__).resolve().parent / report_name
    write_report(
        report, results, len(train), len(test), args.epochs, synthetic
    )
    print(f"wrote {report}")


if __name__ == "__main__":
    main()
