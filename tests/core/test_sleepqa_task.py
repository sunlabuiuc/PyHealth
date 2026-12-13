"""Tests for the SleepQA extractive QA task and its metrics (synthetic data).

Contributors: Julio Reyes, Vikas Sharma (Georgia Tech, CSE6250 project)
Paper: Bojic et al., "SleepQA: A Health Coaching Dataset on Sleep for
Extractive Question Answering", ML4H 2022 Workshop.
"""

import shutil
import tempfile
import unittest
from pathlib import Path

from pyhealth.datasets import SleepQADataset
from pyhealth.tasks import SleepQAExtractiveQA, evaluate_extractive_qa
from pyhealth.tasks.sleepqa_extractive_qa import (
    apply_context_window,
    exact_match,
    normalize_answer,
    paper_f1,
    token_f1,
)
from tests.core.sleepqa_test_utils import LABELS, PASSAGES, make_sleepqa_root


class TestContextWindow(unittest.TestCase):
    PASSAGE = "a b c d e f"  # answer "d" spans characters 6..7

    def test_no_window_or_large_window_keeps_passage(self):
        self.assertEqual(
            apply_context_window(self.PASSAGE, 6, 7, None), (self.PASSAGE, 6, True)
        )
        self.assertEqual(
            apply_context_window(self.PASSAGE, 6, 7, 10), (self.PASSAGE, 6, True)
        )

    def test_head_window_can_cut_the_answer(self):
        self.assertEqual(
            apply_context_window(self.PASSAGE, 6, 7, 3, "head"), ("a b c", -1, False)
        )
        self.assertEqual(
            apply_context_window(self.PASSAGE, 2, 3, 3, "head"), ("a b c", 2, True)
        )

    def test_answer_window_is_centered(self):
        self.assertEqual(
            apply_context_window(self.PASSAGE, 6, 7, 3, "answer"), ("c d e", 2, True)
        )

    def test_answer_window_clips_at_passage_edges(self):
        self.assertEqual(
            apply_context_window(self.PASSAGE, 0, 1, 3, "answer"), ("a b c", 0, True)
        )
        self.assertEqual(
            apply_context_window(self.PASSAGE, 10, 11, 3, "answer"), ("d e f", 4, True)
        )

    def test_answer_window_grows_for_long_answers(self):
        context, start, ok = apply_context_window(self.PASSAGE, 2, 9, 2, "answer")
        self.assertTrue(ok)
        self.assertEqual(context[start : start + 7], "b c d e")

    def test_offsets_always_point_to_the_answer(self):
        for _, pid, _, answer in LABELS:
            passage = PASSAGES[pid]["text"]
            start = passage.find(answer)
            for window in range(1, 30):
                for mode in ("head", "answer"):
                    ctx, new_start, ok = apply_context_window(
                        passage, start, start + len(answer), window, mode
                    )
                    if mode == "answer":
                        self.assertTrue(ok)
                    if ok:
                        self.assertEqual(
                            ctx[new_start : new_start + len(answer)], answer
                        )
                    else:
                        self.assertEqual(new_start, -1)
                        self.assertNotIn(answer, ctx)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            apply_context_window(self.PASSAGE, 0, 1, 3, "middle")
        with self.assertRaises(ValueError):
            apply_context_window(self.PASSAGE, 0, 1, 0, "head")


class TestMetrics(unittest.TestCase):
    def test_normalize_answer(self):
        self.assertEqual(normalize_answer("The  Deep-Sleep stage!"), "deepsleep stage")
        self.assertEqual(normalize_answer("It\u2019s"), normalize_answer("it's"))

    def test_exact_match_uses_best_reference(self):
        self.assertEqual(exact_match("The 7 hours", ["7 hours"]), 1.0)
        self.assertEqual(exact_match("8 hours", ["7 hours", "eight hours"]), 0.0)
        self.assertEqual(exact_match("eight hours", ["7 hours", "Eight hours"]), 1.0)

    def test_token_f1(self):
        self.assertAlmostEqual(token_f1("about 7 hours", ["7 hours"]), 0.8)
        self.assertEqual(token_f1("nothing", ["7 hours"]), 0.0)
        self.assertEqual(token_f1("", [""]), 1.0)

    def test_paper_f1_matches_original_bag_of_words_macro_f1(self):
        self.assertEqual(paper_f1("a b", ["a b"]), 1.0)
        # hand-computed with the authors' count-vector macro-F1: (0.5 + 0) / 2
        self.assertAlmostEqual(paper_f1("a c", ["a b"]), 0.25)
        self.assertEqual(paper_f1("zzz", ["a b"]), 0.0)

    def test_evaluate_extractive_qa(self):
        result = evaluate_extractive_qa(
            ["7 hours", "wrong"], [["7 hours"], ["8 hours"]]
        )
        self.assertEqual(result["n"], 2)
        self.assertEqual(result["squad_em"], 0.5)
        self.assertEqual(result["paper_em"], 0.5)
        self.assertAlmostEqual(result["squad_f1"], 0.5)

    def test_evaluate_validates_inputs(self):
        with self.assertRaises(ValueError):
            evaluate_extractive_qa(["a"], [["a"], ["b"]])
        with self.assertRaises(ValueError):
            evaluate_extractive_qa([], [])


class TestSleepQAExtractiveQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        root = make_sleepqa_root(cls.tmp)
        cls.dataset = SleepQADataset(root=str(root), cache_dir=cls.tmp / "cache")
        _ = cls.dataset.unique_patient_ids  # build the event cache once, up front

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _samples(self, task):
        out = []
        for pid in self.dataset.unique_patient_ids:
            out.extend(task(self.dataset.get_patient(pid)))
        return out

    def test_schema(self):
        task = SleepQAExtractiveQA()
        self.assertEqual(task.task_name, "SleepQAExtractiveQA")
        self.assertEqual(task.input_schema, {"question": "text", "passage": "text"})
        self.assertEqual(task.output_schema, {"answers": "raw", "answer_start": "raw"})

    def test_invalid_configuration(self):
        with self.assertRaises(ValueError):
            SleepQAExtractiveQA(splits=("validation",))
        with self.assertRaises(ValueError):
            SleepQAExtractiveQA(window_mode="middle")
        with self.assertRaises(ValueError):
            SleepQAExtractiveQA(context_window=0)

    def test_full_passage_samples(self):
        samples = self._samples(SleepQAExtractiveQA())
        self.assertEqual(len(samples), len(LABELS))
        for sample in samples:
            answer = sample["answers"][0]
            start = sample["answer_start"]
            self.assertEqual(sample["passage"][start : start + len(answer)], answer)
            self.assertTrue(sample["answer_in_context"])

    def test_split_filter(self):
        samples = self._samples(SleepQAExtractiveQA(splits=("test",)))
        self.assertEqual({s["split"] for s in samples}, {"test"})
        self.assertEqual(len(samples), 2)

    def test_single_vs_five_way_references(self):
        single = {s["patient_id"]: s for s in self._samples(SleepQAExtractiveQA())}
        multi = {
            s["patient_id"]: s
            for s in self._samples(SleepQAExtractiveQA(use_all_references=True))
        }
        self.assertEqual(len(single["1"]["answers"]), 1)
        self.assertGreater(len(multi["1"]["answers"]), 1)
        self.assertEqual(multi["1"]["answers"][0], single["1"]["answers"][0])
        self.assertEqual(len(multi["0"]["answers"]), 1)  # no 5-way labels

    def test_head_window_flags_cut_answers(self):
        samples = self._samples(
            SleepQAExtractiveQA(context_window=8, window_mode="head")
        )
        flags = {s["patient_id"]: s["answer_in_context"] for s in samples}
        self.assertFalse(flags["2"])  # answer is late in the passage
        for s in samples:
            self.assertLessEqual(len(s["passage"].split()), 8)
            if not s["answer_in_context"]:
                self.assertEqual(s["answer_start"], -1)

    def test_answer_window_always_keeps_answer(self):
        samples = self._samples(
            SleepQAExtractiveQA(context_window=8, window_mode="answer")
        )
        for s in samples:
            answer = s["answers"][0]
            self.assertTrue(s["answer_in_context"])
            self.assertEqual(
                s["passage"][s["answer_start"] : s["answer_start"] + len(answer)],
                answer,
            )

    def test_set_task_end_to_end(self):
        task = SleepQAExtractiveQA(
            splits=("test",), context_window=12, window_mode="answer"
        )
        sample_dataset = self.dataset.set_task(task, num_workers=1)
        self.assertEqual(len(sample_dataset), 2)
        item = sample_dataset[0]
        for key in ("question", "passage", "answers", "answer_start"):
            self.assertIn(key, item)
        self.assertIsInstance(item["answers"], list)


if __name__ == "__main__":
    unittest.main()
