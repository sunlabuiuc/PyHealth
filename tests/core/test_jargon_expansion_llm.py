# Contributor: Angel Martinez Romero (angel12@illinois.edu)
# Paper: Diagnosing our datasets: How does my language model learn clinical
#   information? (Jia, Sontag and Agrawal, CHIL 2025)
# Paper link: https://arxiv.org/abs/2505.15024
# Tests: Answer extraction, scoring, judge, confidence and metrics of
#   JargonExpansionLLM with a tiny randomly initialized offline model, and the
#   full MedLingoDataset -> set_task -> dataloader -> model pipeline.

"""Fast offline tests for JargonExpansionLLM."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from pyhealth.datasets import MedLingoDataset, get_dataloader
from pyhealth.models import JargonExpansionLLM
from pyhealth.models.jargon_expansion_llm import (
    expansion_matches,
    first_mention,
    jargon_expansion_metrics,
    normalize_expansion,
)
from pyhealth.tasks import ClinicalJargonExpansion
from tests.core.test_medlingo import synthetic_rows, write_questions_csv

SPECIAL_TOKENS = ["<pad>", "<eos>", "<unk>"]
TEXTS_IN_TESTS = [
    "in a clinical note , prn stands for as needed",
    "htn stands for hypertension",
    "as needed . per rectum ; :",
]
VOCABULARY = SPECIAL_TOKENS + sorted(
    {word for text in TEXTS_IN_TESTS for word in text.split()}
)


def tiny_tokenizer() -> PreTrainedTokenizerFast:
    word_level = models.WordLevel(
        {word: index for index, word in enumerate(VOCABULARY)}, unk_token="<unk>"
    )
    backend = Tokenizer(word_level)
    backend.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Punctuation()]
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="<pad>",
        eos_token="<eos>",
        unk_token="<unk>",
    )


def tiny_language_model() -> GPT2LMHeadModel:
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=len(VOCABULARY),
        n_positions=64,
        n_embd=8,
        n_layer=1,
        n_head=2,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )
    return GPT2LMHeadModel(config)


def tiny_jargon_model(**options: Any) -> JargonExpansionLLM:
    options.setdefault("max_new_tokens", 4)
    return JargonExpansionLLM(
        language_model=tiny_language_model(), tokenizer=tiny_tokenizer(), **options
    )


class TestAnswerScoring(unittest.TestCase):
    def test_normalize_expansion(self):
        self.assertEqual(
            normalize_expansion("The Extra-ocular Movements, intact."),
            "extra ocular movements intact",
        )
        self.assertEqual(normalize_expansion("Café “as needed”"), "cafe as needed")
        self.assertEqual(normalize_expansion("β-agonist"), "β agonist")
        self.assertFalse(expansion_matches("an agonist", ["β-agonist"]))

    def test_first_mention(self):
        self.assertEqual(first_mention(' "as needed". Next sentence'), "as needed")
        self.assertEqual(first_mention(" means hypertension (HTN)"), "hypertension")
        self.assertEqual(first_mention("\n\nas needed\nmore text"), "as needed")
        self.assertEqual(first_mention("twice a day, or bid"), "twice a day")
        self.assertEqual(first_mention(""), "")

    def test_first_mention_quotes_list_markers_and_final_punctuation(self):
        self.assertEqual(
            first_mention(' "no food or drink."\nmore'), "no food or drink"
        )
        self.assertEqual(
            first_mention(' "principled" or "principledness."'), "principled"
        )
        self.assertEqual(
            first_mention(":\n\na) High blood pressure\nb) High cholesterol"),
            "High blood pressure",
        )
        self.assertEqual(first_mention(" “eye movement” is common"), "eye movement")
        self.assertEqual(first_mention(' "unclosed quote'), "unclosed quote")

    def test_expansion_matches_whole_words(self):
        self.assertTrue(expansion_matches("As-needed", ["as needed"]))
        self.assertTrue(
            expansion_matches(
                "extraocular movements intact",
                ["extraocular movements", "extraocular movements intact"],
            )
        )
        self.assertFalse(expansion_matches("hypertensions", ["hypertension"]))
        self.assertFalse(expansion_matches("twice a day", ["as needed"]))
        self.assertFalse(expansion_matches("as needed", [""]))


class TestJargonExpansionMetrics(unittest.TestCase):
    def test_accuracy_and_selective_accuracy(self):
        metrics = jargon_expansion_metrics(
            [1, 1, 0, 0], [0.9, 0.8, 0.3, 0.6], bins=2, coverages=(0.5, 1.0)
        )
        self.assertAlmostEqual(metrics["accuracy"], 0.5)
        self.assertAlmostEqual(metrics["selective_accuracy@0.5"], 1.0)
        self.assertAlmostEqual(metrics["selective_accuracy@1.0"], 0.5)
        self.assertGreaterEqual(metrics["ece"], 0.0)
        self.assertLessEqual(metrics["ece"], 1.0)

    def test_perfectly_calibrated_has_zero_ece(self):
        metrics = jargon_expansion_metrics([1, 1, 0, 0], [1.0, 1.0, 0.0, 0.0])
        self.assertAlmostEqual(metrics["ece"], 0.0)

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            jargon_expansion_metrics([], [])
        with self.assertRaises(ValueError):
            jargon_expansion_metrics([1, 0], [0.5])


class TestJargonExpansionLLM(unittest.TestCase):
    def test_constructor_validation(self):
        with self.assertRaises(ValueError):
            JargonExpansionLLM(language_model=tiny_language_model())
        with self.assertRaises(ValueError):
            tiny_jargon_model(max_new_tokens=0)

    def test_tokenizer_is_prepared_for_batched_generation(self):
        model = tiny_jargon_model()
        self.assertEqual(model.tokenizer.padding_side, "left")
        self.assertIsNotNone(model.tokenizer.pad_token)

    def test_generate_returns_one_completion_and_confidence_per_prompt(self):
        model = tiny_jargon_model()
        completions, confidence = model.generate(
            ["in a clinical note , prn stands for", "htn stands for"]
        )
        self.assertEqual(len(completions), 2)
        self.assertTrue(all(isinstance(text, str) for text in completions))
        self.assertEqual(confidence.shape, (2,))
        self.assertTrue(torch.all((confidence > 0) & (confidence <= 1)))

    def test_generation_is_deterministic(self):
        model = tiny_jargon_model()
        first_run = model.generate(["prn stands for"])
        second_run = model.generate(["prn stands for"])
        self.assertEqual(first_run[0], second_run[0])
        self.assertTrue(torch.equal(first_run[1], second_run[1]))

    def test_forward_without_labels(self):
        model = tiny_jargon_model()
        output = model(term=["PRN"], prompt=["prn stands for"])
        self.assertEqual(set(output), {"prompt", "generated", "answer", "y_prob"})
        self.assertEqual(output["prompt"], ["prn stands for"])

    def test_forward_scores_with_string_match_then_judge(self):
        judge_calls = []

        def judge(term, prompt, answer, reference):
            judge_calls.append((term, answer, reference))
            return answer == "high blood pressure"

        model = tiny_jargon_model(judge=judge)
        canned_generation = (
            [" as needed. more", " high blood pressure", " per rectum"],
            torch.tensor([0.9, 0.4, 0.2]),
        )
        with mock.patch.object(model, "generate", return_value=canned_generation):
            output = model(
                term=["PRN", "HTN", "PRN"],
                prompt=["prn stands for", "htn stands for", "prn stands for"],
                accepted_expansions=[["as needed"], ["hypertension"], ["as needed"]],
            )
        self.assertEqual(
            output["answer"], ["as needed", "high blood pressure", "per rectum"]
        )
        self.assertEqual(output["correct"].tolist(), [1.0, 1.0, 0.0])
        self.assertTrue(torch.equal(output["y_true"], output["correct"]))
        self.assertEqual(output["judged"], [False, True, True])
        self.assertEqual(output["prompt"][1], "htn stands for")
        self.assertEqual(
            judge_calls,
            [
                ("HTN", "high blood pressure", "hypertension"),
                ("PRN", "per rectum", "as needed"),
            ],
        )

    def test_count_answer_tokens_covers_first_mention(self):
        model = tiny_jargon_model()
        tokens = torch.tensor(model.tokenizer(" as needed . per rectum")["input_ids"])
        completion = model.tokenizer.decode(tokens)
        self.assertEqual(model.count_answer_tokens(tokens, completion), 2)
        self.assertEqual(model.count_answer_tokens(tokens, ""), 1)

    def test_inference_builds_no_graph_and_language_model_stays_trainable(self):
        model = tiny_jargon_model()
        output = model(
            term=["PRN"], prompt=["prn stands for"], accepted_expansions=[["as needed"]]
        )
        self.assertFalse(output["y_prob"].requires_grad)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))

        inputs = model.tokenizer(["prn stands for as needed"], return_tensors="pt")
        loss = model.language_model(**inputs, labels=inputs["input_ids"]).loss
        self.assertTrue(loss.requires_grad)
        loss.backward()
        gradient_norms = [
            parameter.grad.abs().sum().item()
            for parameter in model.language_model.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(gradient_norms)
        self.assertGreater(sum(gradient_norms), 0.0)

    def test_state_dict_round_trip_reproduces_generation(self):
        model = tiny_jargon_model()
        restored = JargonExpansionLLM(
            language_model=GPT2LMHeadModel(model.language_model.config),
            tokenizer=tiny_tokenizer(),
            max_new_tokens=4,
        )
        restored.load_state_dict(model.state_dict())
        original_texts, original_confidence = model.generate(["htn stands for"])
        restored_texts, restored_confidence = restored.generate(["htn stands for"])
        self.assertEqual(original_texts, restored_texts)
        self.assertTrue(torch.allclose(original_confidence, restored_confidence))


class TestMedLingoPipeline(unittest.TestCase):
    """Runs the path a user takes, on three synthetic items, loaded once."""

    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        root = Path(cls.folder.name)
        write_questions_csv(root, synthetic_rows())
        cls.dataset = MedLingoDataset(root=str(root), cache_dir=root / "cache")
        cls.default_samples = cls.dataset.set_task()
        cls.term_only_samples = cls.dataset.set_task(
            ClinicalJargonExpansion(shots=0, context=False)
        )

    @classmethod
    def tearDownClass(cls):
        cls.default_samples.close()
        cls.term_only_samples.close()
        cls.folder.cleanup()

    def test_stats_reports_one_patient_and_event_per_item(self):
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed):
            self.dataset.stats()
        self.assertIn("Number of patients: 3", printed.getvalue())
        self.assertIn("Number of events: 3", printed.getvalue())

    def test_set_task_keeps_strings_and_accepted_expansion_lists(self):
        self.assertEqual(len(self.default_samples), 3)
        samples = {sample["term"]: sample for sample in self.default_samples}
        self.assertEqual(set(samples), {"PRN", "HTN", "EOMI"})
        self.assertTrue(samples["HTN"]["prompt"].startswith("In a clinical note"))
        self.assertEqual(samples["HTN"]["expansion"], "hypertension")
        self.assertEqual(
            samples["EOMI"]["accepted_expansions"],
            ["extraocular movements", "extraocular movements intact"],
        )

    def test_task_configuration_changes_only_the_prompt(self):
        samples = {sample["term"]: sample for sample in self.term_only_samples}
        self.assertEqual(samples["HTN"]["prompt"], "In a clinical note, HTN stands for")
        self.assertEqual(samples["HTN"]["accepted_expansions"], ["hypertension"])

    def test_dataloader_batches_feed_the_model(self):
        loader = get_dataloader(self.default_samples, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        self.assertEqual(len(batch["term"]), 2)
        self.assertIsInstance(batch["accepted_expansions"][0], list)
        output = tiny_jargon_model()(**batch)
        self.assertEqual(len(output["answer"]), 2)
        self.assertEqual(output["correct"].shape, (2,))
        self.assertEqual(output["y_prob"].shape, (2,))
        self.assertEqual(output["judged"], [False, False])


if __name__ == "__main__":
    unittest.main()
