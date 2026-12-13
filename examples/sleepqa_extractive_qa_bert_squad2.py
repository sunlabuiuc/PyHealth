"""SleepQA extractive QA with a context-window ablation (BERT SQuAD2 baseline).

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)

Paper: Bojic et al., "SleepQA: A Health Coaching Dataset on Sleep for
Extractive Question Answering", ML4H 2022 Workshop.
Code/data: https://github.com/IvaBojic/SleepQA

What this script does
---------------------
1. Loads SleepQA with :class:`pyhealth.datasets.SleepQADataset`.
2. Builds :class:`pyhealth.tasks.SleepQAExtractiveQA` samples with the correct
   ("oracle") passage, as in the paper's reader evaluation.
3. Runs a reader on every sample and scores it with the SQuAD-style metrics and
   with the original authors' bag-of-words macro-F1 protocol.
4. Ablation that is NOT in the paper: shorten the passage to N words, either by
   keeping the first N words (the answer may be cut off; we report how often)
   or by keeping an N-word window that always contains the answer.

The default reader is ``deepset/bert-base-uncased-squad2`` (the paper's "BERT
SQuAD2" baseline, whose reported oracle result is EM 0.50 / F1 0.64). The
``sentence_overlap`` reader needs no model download and is a lexical baseline.

Usage:
    python examples/sleepqa_extractive_qa_bert_squad2.py \\
        --root /path/to/SleepQA/data --split test --windows 32 64 96 128
"""

import argparse
import json
import re
import time
import tempfile
from pathlib import Path
from collections.abc import Sequence

from pyhealth.datasets import SleepQADataset
from pyhealth.tasks import SleepQAExtractiveQA, evaluate_extractive_qa

# Oracle-passage reader results reported in the paper (500 test labels).
PAPER_REPORTED = {
    "BERT SQuAD2": {"em": 0.50, "f1": 0.64},
    "Fine-tuned BioBERT BioASQ (best reader)": {"em": 0.61, "f1": 0.73},
}


class SentenceOverlapReader:
    """Lexical baseline: answer with the passage sentence that best matches the
    question (no model needed)."""

    def __call__(self, questions: Sequence[str], passages: Sequence[str]) -> list[str]:
        answers = []
        for question, passage in zip(questions, passages):
            q_words = set(re.findall(r"\w+", question.lower()))
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
            best = max(
                sentences or [passage],
                key=lambda s: len(q_words & set(re.findall(r"\w+", s.lower()))),
            )
            answers.append(best)
        return answers


class HFSpanReader:
    """Extractive QA reader on top of ``AutoModelForQuestionAnswering``.

    ``transformers`` 5.x no longer ships the ``question-answering`` pipeline
    that the paper's code used, so the span extraction is done here directly.
    It follows that pipeline's defaults: the highest-scoring span of at most
    ``max_answer_len`` tokens (15) inside the passage, no "no answer" option.
    """

    def __init__(
        self,
        model_name: str,
        device: str = "cpu",
        batch_size: int = 16,
        max_answer_len: int = 15,
        max_seq_len: int = 384,
        doc_stride: int = 128,
    ) -> None:
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        self.device = device
        self.batch_size = batch_size
        self.max_answer_len = max_answer_len
        self.max_seq_len = max_seq_len
        self.doc_stride = doc_stride
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = (
            AutoModelForQuestionAnswering.from_pretrained(model_name).to(device).eval()
        )

    def __call__(self, questions: Sequence[str], passages: Sequence[str]) -> list[str]:
        import torch

        answers: list[str] = []
        for i in range(0, len(questions), self.batch_size):
            qs = list(questions[i : i + self.batch_size])
            ps = list(passages[i : i + self.batch_size])
            enc = self.tokenizer(
                qs,
                ps,
                truncation="only_second",
                max_length=self.max_seq_len,
                stride=self.doc_stride,
                return_overflowing_tokens=True,
                return_offsets_mapping=True,
                padding=True,
                return_tensors="pt",
            )
            owner = enc["overflow_to_sample_mapping"].tolist()
            offsets = enc["offset_mapping"]
            model_inputs = {
                k: v.to(self.device)
                for k, v in enc.items()
                if k not in ("overflow_to_sample_mapping", "offset_mapping")
            }
            with torch.no_grad():
                out = self.model(**model_inputs)
            start_logits = out.start_logits.float().cpu()
            end_logits = out.end_logits.float().cpu()

            best = [(float("-inf"), "")] * len(qs)
            for f, q_idx in enumerate(owner):
                in_ctx = torch.tensor(
                    [sid == 1 for sid in enc.sequence_ids(f)], dtype=torch.bool
                )
                scores = start_logits[f][:, None] + end_logits[f][None, :]
                span_ok = torch.triu(torch.ones_like(scores, dtype=torch.bool))
                span_ok &= ~torch.triu(
                    torch.ones_like(scores, dtype=torch.bool),
                    diagonal=self.max_answer_len,
                )
                span_ok &= in_ctx[:, None] & in_ctx[None, :]
                if not span_ok.any():
                    continue
                scores = scores.masked_fill(~span_ok, float("-inf"))
                flat = int(scores.argmax())
                s_tok, e_tok = divmod(flat, scores.shape[1])
                score = float(scores[s_tok, e_tok])
                if score > best[q_idx][0]:
                    start_char = int(offsets[f][s_tok][0])
                    end_char = int(offsets[f][e_tok][1])
                    best[q_idx] = (score, ps[q_idx][start_char:end_char])
            answers.extend(text for _, text in best)
        return answers


def run_config(dataset, reader, task: SleepQAExtractiveQA) -> dict[str, float]:
    """Runs the reader on the task's samples and scores the predictions."""
    samples = dataset.set_task(task, num_workers=1)
    items = [samples[i] for i in range(len(samples))]
    questions = [it["question"] for it in items]
    passages = [it["passage"] for it in items]
    references = [list(it["answers"]) for it in items]
    kept = [int(it["answer_start"]) >= 0 for it in items]  # answer still visible

    predictions = reader(questions, passages)
    scores = evaluate_extractive_qa(predictions, references)
    scores["answer_cut_rate"] = 1.0 - sum(kept) / len(kept)
    if any(kept) and not all(kept):
        sub = evaluate_extractive_qa(
            [p for p, k in zip(predictions, kept) if k],
            [r for r, k in zip(references, kept) if k],
        )
        scores["squad_em_when_answer_kept"] = sub["squad_em"]
        scores["squad_f1_when_answer_kept"] = sub["squad_f1"]
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(__doc__ or "SleepQA extractive QA experiment").split("\n")[0]
    )
    parser.add_argument("--root", required=True, help="SleepQA 'data' folder")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument(
        "--model",
        default="deepset/bert-base-uncased-squad2",
        help="HF model id, or 'sentence_overlap' (no download)",
    )
    parser.add_argument(
        "--windows",
        type=int,
        nargs="*",
        default=[32, 64, 96, 128],
        help="context windows in words for the ablation",
    )
    parser.add_argument(
        "--all_refs",
        action="store_true",
        help="also use 5-way annotations (only exist in train/dev)",
    )
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0 or mps")
    parser.add_argument(
        "--max_answer_len",
        type=int,
        default=15,
        help="max answer tokens (15 = HF pipeline default)",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument(
        "--output",
        default=str(Path(tempfile.gettempdir()) / "sleepqa_ablation_results.json"),
        help="path for experiment results (default: system temporary directory)",
    )
    args = parser.parse_args()

    dataset = SleepQADataset(root=args.root, cache_dir=args.cache_dir)
    dataset.stats()
    reader = (
        SentenceOverlapReader()
        if args.model == "sentence_overlap"
        else HFSpanReader(args.model, args.device, args.batch_size, args.max_answer_len)
    )

    def make_task(window=None, mode="head") -> SleepQAExtractiveQA:
        return SleepQAExtractiveQA(
            splits=(args.split,),
            context_window=window,
            window_mode=mode,
            use_all_references=args.all_refs,
        )

    configs = [("full passage", make_task())]
    for mode in ("head", "answer"):
        for window in args.windows:
            configs.append((f"{mode} window {window}w", make_task(window, mode)))

    results: dict[str, dict[str, float]] = {}
    for name, task in configs:
        start = time.time()
        results[name] = run_config(dataset, reader, task)
        print(f"[{time.time() - start:6.1f}s] {name}: {results[name]}")

    print(
        f"\nReader: {args.model} | split: {args.split} | n = {results['full passage']['n']}"
    )
    print(
        f"{'config':<20}{'squad EM':>10}{'squad F1':>10}{'paper EM':>10}{'paper F1':>10}{'cut %':>8}"
    )
    for name, r in results.items():
        print(
            f"{name:<20}{r['squad_em']:>10.3f}{r['squad_f1']:>10.3f}"
            f"{r['paper_em']:>10.3f}{r['paper_f1']:>10.3f}{100 * r['answer_cut_rate']:>8.1f}"
        )
    print("\nPaper (oracle passage, test split):", json.dumps(PAPER_REPORTED))
    with open(args.output, "w") as fout:
        json.dump(
            {"model": args.model, "split": args.split, "results": results},
            fout,
            indent=2,
        )


if __name__ == "__main__":
    main()
