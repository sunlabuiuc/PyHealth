"""Tests for ClinicalJargonLLM, its scoring, retrieval and metrics."""

import csv
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from tokenizers import ByteLevelBPETokenizer
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ClinicalJargonLLM
from pyhealth.models.clinical_jargon_llm import (
    AbbreviationInventory,
    PromptedJudge,
    accepted_answers,
    add_candidates,
    expected_calibration_error,
    first_answer,
    is_correct,
    jargon_metrics,
    normalize_text,
    selective_accuracy,
    wilson_interval,
)

SAMPLES = [
    {
        "patient_id": "0",
        "item_id": 1,
        "term": "PRN",
        "question": "q",
        "prompt": "PRN stands for",
        "answer": "as needed",
        "expansion": "as needed",
    },
    {
        "patient_id": "1",
        "item_id": 2,
        "term": "osm",
        "question": "q",
        "prompt": "osm stands for",
        "answer": "osmolarity or osmolality",
        "expansion": "osmolarity",
    },
    {
        "patient_id": "2",
        "item_id": 3,
        "term": "HTN",
        "question": "q",
        "prompt": "HTN stands for",
        "answer": "hypertension",
        "expansion": "hypertension",
    },
]


def tiny_model():
    torch.manual_seed(0)
    bpe = ByteLevelBPETokenizer()
    bpe.train_from_iterator(
        ["PRN stands for as needed. osm hypertension"] * 3,
        vocab_size=300,
        min_frequency=1,
        special_tokens=["<eos>"],
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=bpe._tokenizer, eos_token="<eos>"
    )
    config = GPT2Config(
        vocab_size=len(tokenizer),
        n_positions=128,
        n_embd=16,
        n_layer=1,
        n_head=2,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return GPT2LMHeadModel(config), tokenizer


def sample_dataset():
    return create_sample_dataset(
        samples=SAMPLES,
        input_schema={
            "item_id": "raw",
            "term": "raw",
            "prompt": "raw",
            "question": "raw",
        },
        output_schema={"answer": "raw", "expansion": "raw"},
        dataset_name="medlingo_test",
    )


class TestScoring(unittest.TestCase):
    def test_normalize(self):
        self.assertEqual(
            normalize_text("Width-Standard  Deviation."), "width standard deviation"
        )
        self.assertEqual(normalize_text("Ödem"), "ödem")

    def test_first_answer(self):
        self.assertEqual(first_answer(" as needed. In a note"), "as needed")
        self.assertEqual(first_answer(": the hypertension, which"), "hypertension")
        self.assertEqual(first_answer(" q.d. dosing\nnext"), "q.d. dosing")
        self.assertEqual(first_answer(""), "")

    def test_accepted_answers_split_or(self):
        accepted = accepted_answers("osmolarity or osmolality", "osmolarity")
        self.assertEqual(
            set(accepted), {"osmolarity or osmolality", "osmolarity", "osmolality"}
        )

    def test_is_correct_whole_words(self):
        self.assertTrue(is_correct("Osmolality (serum)", ["osmolality"]))
        self.assertFalse(is_correct("hypertensions", ["hypertension"]))
        self.assertFalse(is_correct("", ["hypertension"]))


class TestInventory(unittest.TestCase):
    def test_lookup_exact_then_case_folded(self):
        inventory = AbbreviationInventory(
            {"PT": ["physical therapy"], "pt": ["patient"]}
        )
        self.assertEqual(inventory.lookup("pt"), ["patient"])
        self.assertEqual(inventory.lookup("Pt"), ["physical therapy", "patient"])
        self.assertEqual(inventory.lookup("PT", limit=1), ["physical therapy"])
        self.assertEqual(inventory.lookup("xyz"), [])

    def test_from_csv(self):
        folder = Path(tempfile.mkdtemp())
        try:
            path = folder / "inventory.csv"
            with path.open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["abbreviation", "sense", "source"])
                writer.writerow(["PRN", "as needed", "test"])
                writer.writerow(["PRN", "as needed", "test"])
                writer.writerow(["PRN", "pro re nata", "test"])
            inventory = AbbreviationInventory.from_csv(path)
            self.assertEqual(inventory.lookup("PRN"), ["as needed", "pro re nata"])
            self.assertEqual(len(inventory), 1)
            path.write_text("term,meaning\nPRN,as needed\n")
            with self.assertRaises(ValueError):
                AbbreviationInventory.from_csv(path)
        finally:
            shutil.rmtree(folder)

    def test_add_candidates(self):
        self.assertEqual(add_candidates("X stands for", "X", []), "X stands for")
        self.assertTrue(
            add_candidates("X stands for", "X", ["a", "b"]).startswith(
                "Possible meanings of X: a; b.\n"
            )
        )


class TestMetrics(unittest.TestCase):
    def test_wilson(self):
        low, high = wilson_interval(0, 5)
        self.assertEqual(low, 0.0)
        self.assertLess(high, 0.5)

    def test_ece_perfect_and_overconfident(self):
        self.assertAlmostEqual(expected_calibration_error([1, 0], [1.0, 0.0]), 0.0)
        self.assertAlmostEqual(expected_calibration_error([0, 0], [0.9, 0.9]), 0.9)

    def test_selective_accuracy(self):
        self.assertEqual(selective_accuracy([0, 1, 1], [0.1, 0.9, 0.8], 0.6), 1.0)

    def test_jargon_metrics_validation(self):
        with self.assertRaises(ValueError):
            jargon_metrics([], [])
        with self.assertRaises(ValueError):
            jargon_metrics([1], [0.5, 0.5])


class TestClinicalJargonLLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = sample_dataset()
        cls.language_model, cls.tokenizer = tiny_model()

    def build(self, **kwargs):
        return ClinicalJargonLLM(
            self.dataset,
            language_model=self.language_model,
            tokenizer=self.tokenizer,
            max_new_tokens=4,
            **kwargs,
        )

    def test_requires_model(self):
        with self.assertRaises(ValueError):
            ClinicalJargonLLM(self.dataset)
        with self.assertRaises(ValueError):
            ClinicalJargonLLM(self.dataset, language_model=self.language_model)

    def test_forward_outputs(self):
        model = self.build()
        batch = next(iter(get_dataloader(self.dataset, batch_size=3, shuffle=False)))
        output = model(**batch)
        self.assertEqual(output["y_prob"].shape, (3,))
        self.assertEqual(output["y_true"].shape, (3,))
        self.assertTrue(torch.all((output["y_prob"] >= 0) & (output["y_prob"] <= 1)))
        self.assertEqual(len(output["generations"]), 3)
        self.assertEqual(output["candidates"], [[], [], []])
        self.assertEqual(float(output["loss"]), 0.0)

    def test_forward_without_answers(self):
        model = self.build()
        output = model(prompt=["PRN stands for"], term=["PRN"])
        self.assertNotIn("y_true", output)

    def test_frozen_weights(self):
        model = self.build()
        self.assertFalse(any(p.requires_grad for p in model.parameters() if p.numel()))

    def test_retrieval_changes_prompt(self):
        inventory = AbbreviationInventory({"PRN": ["as needed", "pro re nata"]})
        model = self.build(inventory=inventory, max_candidates=1)
        records = model.predict(
            get_dataloader(self.dataset, batch_size=2, shuffle=False)
        )
        by_term = {record["term"]: record for record in records}
        self.assertEqual(by_term["PRN"]["candidates"], ["as needed"])
        self.assertTrue(by_term["PRN"]["retrieval_hit"])
        self.assertTrue(by_term["PRN"]["prompt"].startswith("Possible meanings of PRN"))
        self.assertIsNone(by_term["HTN"]["retrieval_hit"])
        self.assertEqual(by_term["HTN"]["prompt"], "HTN stands for")

    def test_score_with_judge(self):
        calls = []

        def complete(system, user):
            calls.append(user)
            return "Correct"

        model = self.build(judge=PromptedJudge(complete))
        results = model.score(
            ["PRN", "HTN"],
            ["PRN stands for", "HTN stands for"],
            [" as needed.", " high blood pressure."],
            ["as needed", "hypertension"],
        )
        self.assertTrue(results[0]["string_match"])
        self.assertIsNone(results[0]["judge"])
        self.assertFalse(results[1]["string_match"])
        self.assertTrue(results[1]["judge"])
        self.assertTrue(results[1]["correct"])
        self.assertEqual(len(calls), 1)

    def test_judge_failure_is_no_decision(self):
        def complete(system, user):
            raise RuntimeError("API down")

        judge = PromptedJudge(complete)
        self.assertIsNone(judge("HTN", "p", "g", ["hypertension"]))
        self.assertFalse(PromptedJudge(lambda s, u: "Incorrect")("a", "b", "c", ["d"]))


class TestInventoryBuilder(unittest.TestCase):
    def test_parse_wikitable(self):
        path = (
            Path(__file__).parents[2] / "examples" / "build_abbreviation_inventory.py"
        )
        spec = importlib.util.spec_from_file_location("build_inventory", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        html = (
            '<table class="wikitable"><tr><th>Abbreviation</th><th>Meaning</th></tr>'
            "<tr><td>prn PRN</td><td>as necessary (from Latin pro re nata)"
            "<sup>[1]</sup><br>as needed</td></tr>"
            "<tr><td>w/o</td><td><ul><li>without</li></ul></td></tr></table>"
            '<table class="other"><tr><td>HTN</td><td>x</td></tr></table>'
        )
        rows = module.inventory_rows(html, "test")
        self.assertEqual(
            rows,
            [
                ("prn", "as necessary", "test"),
                ("prn", "as needed", "test"),
                ("PRN", "as necessary", "test"),
                ("PRN", "as needed", "test"),
                ("w/o", "without", "test"),
            ],
        )


if __name__ == "__main__":
    unittest.main()
