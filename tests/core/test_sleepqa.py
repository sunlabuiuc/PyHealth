"""Small synthetic tests for the SleepQA dataset, task, and reader."""

import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import (
    SleepQADataset,
    create_sample_dataset,
    write_sleepqa_csv,
)
from pyhealth.models import SleepQAReader
from pyhealth.tasks.sleepqa import (
    SleepQAExtractiveQA,
    answer_word_span,
    shorten_passage,
)


def fake_patient(question, passage, answer, split="train"):
    """One made-up SleepQA row."""
    return Patient(
        "row-1",
        pl.DataFrame(
            [
                {
                    "timestamp": datetime(2020, 1, 1),
                    "event_type": "sleepqa",
                    "sleepqa/question": question,
                    "sleepqa/passage": passage,
                    "sleepqa/answer": answer,
                    "sleepqa/split": split,
                }
            ]
        ),
    )


class TestSleepQA(unittest.TestCase):
    def test_task_finds_the_answer_words(self) -> None:
        task = SleepQAExtractiveQA()
        sample = task(
            fake_patient(
                "what helps sleep?",
                "warm milk helps sleep at night",
                "warm milk",
            )
        )[0]
        self.assertEqual(sample["start"], 0)
        self.assertEqual(sample["end"], 1)
        self.assertEqual(sample["split"], "train")
        self.assertEqual(answer_word_span(sample["passage"], sample["answer"]), (0, 1))

    def test_task_skips_a_missing_answer(self) -> None:
        task = SleepQAExtractiveQA()
        self.assertEqual(
            task(fake_patient("what helps?", "warm milk helps", "cold tea")),
            [],
        )
        self.assertEqual(task(fake_patient("", "warm milk", "warm")), [])

    def test_shorter_window_keeps_the_answer(self) -> None:
        passage = "one two three four five"
        text, cut = shorten_passage(passage, "four five", 2)
        self.assertEqual(text, "four five")
        self.assertTrue(cut)
        same, not_cut = shorten_passage(passage, "one two", 2)
        self.assertEqual(same, "one two")
        self.assertFalse(not_cut)
        missing, _ = shorten_passage(passage, "four five six seven", 2)
        self.assertIsNone(missing)

    def test_csv_loading(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            oracle = root / "oracle"
            oracle.mkdir()
            example = {
                "question": "what helps sleep?",
                "answers": ["warm milk"],
                "ctxs": [{"text": "warm milk helps sleep at night"}],
            }
            for name in ("sleep-train.json", "sleep-dev.json", "sleep-test.json"):
                (oracle / name).write_text(json.dumps([example]))
            count = write_sleepqa_csv(
                str(oracle),
                str(root / "sleepqa.csv"),
                train_limit=1,
                dev_limit=1,
                test_limit=1,
            )
            self.assertEqual(count, 3)
            dataset = SleepQADataset(str(root), cache_dir=root / "cache")
            frame = dataset.load_table("sleepqa").compute(scheduler="synchronous")
            self.assertEqual(len(frame), 3)
            self.assertEqual(
                sorted(frame["patient_id"].tolist()),
                ["dev-0", "test-0", "train-0"],
            )

    def test_reader_forward_and_gradient(self) -> None:
        samples = [
            {
                "patient_id": "p1",
                "question": "what helps sleep?",
                "passage": "warm milk helps sleep at night",
                "answer": "warm milk",
                "start": 0,
                "end": 1,
            },
            {
                "patient_id": "p2",
                "question": "when is rest useful?",
                "passage": "a dark room makes rest easier",
                "answer": "a dark room",
                "start": 0,
                "end": 2,
            },
        ]
        data = create_sample_dataset(
            samples,
            {"question": "text", "passage": "text"},
            {"answer": "text"},
        )
        model = SleepQAReader(data, tiny=True)
        output = model(
            question=[row["question"] for row in samples],
            passage=[row["passage"] for row in samples],
            answer=[row["answer"] for row in samples],
        )
        self.assertEqual(output["logit"].shape[0], 2)
        self.assertEqual(output["y_prob"].shape[0], 2)
        output["loss"].backward()
        has_grad = any(param.grad is not None for param in model.parameters())
        self.assertTrue(has_grad)
        self.assertTrue(torch.isfinite(output["loss"]).item())
        predicted = model.predict(
            [samples[0]["question"]],
            [samples[0]["passage"]],
        )
        self.assertEqual(len(predicted), 1)
