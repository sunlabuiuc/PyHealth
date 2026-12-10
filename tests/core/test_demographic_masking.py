"""Synthetic tests for masking, caching, training, and paired evaluation."""

import csv
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from transformers import BertTokenizerFast

from demographic_masking import ARMS, MaskingChunker
from demographic_masking_experiment import run_masking_experiment
from mortality_fairness import fairness_audit
from mortality_model import MLPConfig
from paired_mortality import paired_mortality_changes
from preprocess_mimic_mortality import build_samples, make_pyhealth_datasets


class FixtureEncoder(torch.nn.Module):
    """Deterministic, inexpensive stand-in for the frozen encoder interface."""

    config = SimpleNamespace(hidden_size=768, num_hidden_layers=4, max_position_embeddings=512)

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(0.01))

    def forward(self, input_ids, attention_mask, **kwargs):
        summary = (input_ids * attention_mask).sum(dim=1, keepdim=True).float() * self.scale
        values = torch.sin(summary + torch.arange(768, device=input_ids.device)).unsqueeze(1)
        return SimpleNamespace(hidden_states=tuple(values + layer / 10 for layer in range(5)))


def fixture_tokenizer(directory):
    vocab = ("[PAD] [UNK] [CLS] [SEP] [MASK] She He Her she he his her The the patient pt was is a and "
             "Black black stool white blood cell counts Race Ethnicity : - / African American Latina "
             "woman mother said reports clinical shock stable coughs pneumonia . ,").split()
    path = Path(directory) / "vocab.txt"
    path.write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizerFast.from_pretrained(
        directory, do_lower_case=False, model_max_length=512, local_files_only=True
    )


def write_synthetic_tables(directory):
    patients, admissions, stays, notes = [], [], [], []
    for patient in range(1, 41):
        group = patient % 2
        patients.append((patient, "F" if group else "M", "2070-01-01"))
        for label in (0, 1):
            visit = 2 * patient + label
            time = f"2120-01-0{1 + label} 00:00:00"
            admissions.append((patient, visit, time, "SPAN" if group else "ENGL",
                               "BLACK/AFRICAN AMERICAN" if group else "WHITE", "Private", label))
            stays.append((patient, visit, visit, time))
            cue = "She is a Black woman" if group else "He is a White man"
            status = "shock" if label else "stable"
            text = f"{cue}. The patient reports black stool and {status}. Her mother said she has pneumonia."
            notes.append((visit, patient, visit, time, "Nursing", "", text))

    for name, header, rows in [
        ("PATIENTS.csv", "subject_id gender dob", patients),
        ("ADMISSIONS.csv", "subject_id hadm_id admittime language ethnicity insurance hospital_expire_flag", admissions),
        ("ICUSTAYS.csv", "subject_id hadm_id icustay_id intime", stays),
        ("NOTEEVENTS.csv", "row_id subject_id hadm_id charttime category iserror text", notes),
    ]:
        with (directory / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header.split())
            writer.writerows(rows)


class MaskingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_context_boundaries_and_placebo(self):
        with tempfile.TemporaryDirectory() as directory:
            tokenizer = fixture_tokenizer(directory)
            note = "She is a Black woman. The patient reports black stool. Her mother said she has pneumonia."
            boundary = "Race: African American " + "the " * 509
            sample = dict(patient_id="one", visit_id="one", notes=[note, boundary] + ["He is stable."] * 32)
            runs = {arm: MaskingChunker(arm, 7)(sample, tokenizer) for arm in ARMS}
            original, combined = runs["original"][0], runs["combined"][0]
            placebo, audit = runs["placebo"]
            self.assertEqual(len(original), 30)
            self.assertEqual(len(original[1]), 512)
            for chunks, _ in runs.values():
                self.assertEqual(list(map(len, chunks)), list(map(len, original)))
                for before, after in zip(original, chunks):
                    self.assertEqual((before[0], before[-1]), (after[0], after[-1]))
                    self.assertTrue(all(a == b or b == tokenizer.mask_token_id for a, b in zip(before, after)))
            first = tokenizer.convert_ids_to_tokens(combined[0])
            index = first.index("stool")
            self.assertEqual(first[index - 1], "black")
            self.assertIn("she", first)  # Pronoun in the mother's speech.
            self.assertIn("Her", first)  # Conservative rule leaves the family construction intact.
            self.assertEqual(first[1:6], ["[MASK]", "is", "a", "[MASK]", "woman"])
            self.assertEqual(combined[1][1], tokenizer.mask_token_id)
            self.assertEqual(combined[2][-2], tokenizer.mask_token_id)
            self.assertEqual(audit["masked_pieces"], runs["combined"][1]["masked_pieces"])
            self.assertEqual((placebo, audit), MaskingChunker("placebo", 7)(sample, tokenizer))
            self.assertIn("black", tokenizer.convert_ids_to_tokens(placebo[0]))
            self.assertEqual(runs["pronoun"][0][0][4], original[0][4])
            self.assertEqual(runs["race_ethnicity"][0][0][1], original[0][1])
            _, shortage = MaskingChunker("placebo")({**sample, "notes": ["She coughs."]}, tokenizer)
            self.assertEqual((shortage["target_budget"], shortage["masked_pieces"]), (1, 0))
            field, _ = MaskingChunker("race_ethnicity")({**sample, "notes": ["Race: Black/African American"]}, tokenizer)
            self.assertEqual(tokenizer.convert_ids_to_tokens(field[0])[3:-1], ["[MASK]"] * 4)
            _, unrelated = MaskingChunker("combined")({**sample, "notes": ["The team contacted a Black woman."]}, tokenizer)
            self.assertEqual(unrelated["masked_pieces"], 0)

    def test_synthetic_pipeline_and_cache(self):
        # A separate, disposable directory keeps the project's real input files untouched.
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            write_synthetic_tables(directory)
            tokenizer, encoder = fixture_tokenizer(directory), FixtureEncoder()
            samples = build_samples(directory, tokenizer)
            _, train, val, test = make_pyhealth_datasets(samples, seed=42)
            calls = []

            def load(device):
                calls.append(device)
                return tokenizer, encoder

            options = dict(configs=[MLPConfig(1, .005, 0)], c_values=[1.0], epochs=1, batch_size=8,
                           n_bootstrap=20, min_denominator=1, cache_dir=directory / "cache",
                           encoder_key="synthetic-fixture-v1", device="cpu")
            result = run_masking_experiment(train, val, test, encoder_loader=load, **options)
            self.assertEqual(calls, ["cpu"])
            self.assertEqual(tuple(result.performance.arm), ARMS)
            self.assertTrue(result.performance.n_stays.eq(len(test)).all())
            self.assertEqual(len(list((directory / "cache").glob("*/*.pt"))), 15)
            self.assertTrue(result.paired_changes.query("measure == 'performance'").delta.notna().all())
            self.assertEqual(result.paired_changes.query("measure == 'performance'").shape[0], 8)
            protected = result.mask_terms.query("term == 'black' and rule == 'clinical_context'")
            self.assertFalse(protected.empty)
            self.assertTrue(protected.decision.eq("kept_context").all())
            total = result.coverage.query("attribute == 'overall' and split == 'test'").set_index("arm")
            self.assertEqual(total.loc["placebo", "masked_pieces"], total.loc["combined", "masked_pieces"])
            self.assertGreater(total.loc["combined", "stay_coverage"], 0)

            def do_not_load(device):
                self.fail("Warm feature cache attempted to reload the encoder")

            warm = run_masking_experiment(train, val, test, encoder_loader=do_not_load, **options)
            pd.testing.assert_frame_equal(warm.coverage, result.coverage)
            pd.testing.assert_frame_equal(warm.mask_terms, result.mask_terms)
            pd.testing.assert_frame_equal(warm.paired_changes, result.paired_changes)

    def test_identical_predictions_have_zero_paired_change(self):
        predictions = pd.DataFrame([
            dict(patient_id=str(i), visit_id=f"{i}-{y}", label=y, probability=.2 + y * .6, prediction=y,
                 gender="F" if i % 2 else "M", ethnicity="WHITE", insurance="Private", language="ENGL")
            for i in range(12) for y in (0, 1)
        ])
        _, gaps = fairness_audit(predictions, n_bootstrap=10, min_denominator=1)
        result = paired_mortality_changes({"original": predictions, "same": predictions.iloc[::-1]}, gaps,
                                          n_bootstrap=10, min_denominator=1)
        np.testing.assert_allclose(result.delta, 0)
        np.testing.assert_allclose(result.ci_low, 0)
        np.testing.assert_allclose(result.ci_high, 0)
        np.testing.assert_allclose(result.p_value, 1)


if __name__ == "__main__":
    unittest.main()
