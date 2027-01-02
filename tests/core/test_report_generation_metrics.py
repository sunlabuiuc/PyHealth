"""BLEU, CIDEr-D, the keyword CheXpert labeler and clinical efficacy."""

import math
import unittest

import numpy as np

from pyhealth.metrics import (
    CHEXPERT_LABELS,
    CheXpertKeywordLabeler,
    bleu_scores,
    cider_d,
    clinical_efficacy,
)
from pyhealth.metrics.report_generation import binarize_labels

COL = CHEXPERT_LABELS.index


class TestBleu(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import nltk.translate.bleu_score  # noqa: F401  (slow first import)
        except ImportError:
            raise unittest.SkipTest("nltk is not installed (pip install pyhealth[nlp])")

    def test_identical_reports_score_one(self):
        scores = bleu_scores(["the heart is normal ."], ["the heart is normal ."])
        for n in range(1, 5):
            self.assertAlmostEqual(scores[f"bleu_{n}"], 1.0)

    def test_scores_fall_with_n(self):
        refs = ["the heart size is normal .", "no pleural effusion is seen ."]
        hyps = ["the heart is normal .", "no effusion is seen ."]
        scores = bleu_scores(refs, hyps)
        self.assertGreater(scores["bleu_1"], scores["bleu_2"])
        self.assertGreater(scores["bleu_2"], scores["bleu_4"])

    def test_token_lists_equal_strings(self):
        self.assertEqual(
            bleu_scores([["no", "effusion", "."]], [["no", "effusion"]]),
            bleu_scores(["no effusion ."], ["no effusion"]),
        )

    def test_mismatched_inputs_raise(self):
        with self.assertRaises(ValueError):
            bleu_scores(["a"], ["a", "b"])


class TestCiderD(unittest.TestCase):
    REFS = ("no pleural effusion .", "large left effusion .", "the heart is enlarged .")

    def test_matching_reports_beat_shuffled_ones(self):
        self.assertGreater(
            cider_d(self.REFS, self.REFS), cider_d(self.REFS, self.REFS[::-1])
        )

    def test_unrelated_text_scores_zero(self):
        self.assertEqual(cider_d(self.REFS, ["x y z"] * 3), 0.0)

    def test_length_penalty(self):
        longer = [r + " extra words here and there" for r in self.REFS]
        self.assertLess(cider_d(self.REFS, longer), cider_d(self.REFS, self.REFS))

    def test_matches_hand_computed_value(self):
        # Two references, the first hypothesis equal to its reference: its
        # n-grams that are unique to it get idf log(2) and cosine 1, and
        # n-grams shared by both references get idf 0.
        refs, hyps = ["a b", "a c"], ["a b", "d"]
        self.assertAlmostEqual(cider_d(refs, hyps), (10 * 2 / 4 + 0) / 2)

    def test_mismatched_inputs_raise(self):
        with self.assertRaises(ValueError):
            cider_d([], [])


class TestCheXpertKeywordLabeler(unittest.TestCase):
    def setUp(self):
        self.labeler = CheXpertKeywordLabeler()

    def label(self, text: str) -> np.ndarray:
        return self.labeler([text])[0]

    def test_positive_negative_and_blank(self):
        row = self.label("Small right pleural effusion. No pneumothorax.")
        self.assertEqual(row[COL("Pleural Effusion")], 1.0)
        self.assertEqual(row[COL("Pneumothorax")], 0.0)
        self.assertTrue(math.isnan(row[COL("Fracture")]))
        self.assertTrue(math.isnan(row[COL("No Finding")]))

    def test_negation_covers_a_list(self):
        row = self.label("No focal consolidation, pleural effusion or pneumothorax.")
        for name in ("Consolidation", "Pleural Effusion", "Pneumothorax"):
            self.assertEqual(row[COL(name)], 0.0, name)

    def test_negation_stops_at_but(self):
        row = self.label("No pneumothorax but there is mild pulmonary edema.")
        self.assertEqual(row[COL("Pneumothorax")], 0.0)
        self.assertEqual(row[COL("Edema")], 1.0)

    def test_negation_after_the_mention(self):
        row = self.label("The pneumothorax has resolved.")
        self.assertEqual(row[COL("Pneumothorax")], 0.0)

    def test_alternatives_are_uncertain(self):
        row = self.label("Atelectasis or pneumonia at the left base.")
        self.assertEqual(row[COL("Pneumonia")], -1.0)

    def test_uncertainty(self):
        row = self.label("Atelectasis versus pneumonia. Effusion cannot be excluded.")
        self.assertEqual(row[COL("Pneumonia")], -1.0)
        self.assertEqual(row[COL("Pleural Effusion")], -1.0)

    def test_no_change_is_not_a_negation(self):
        row = self.label("No change in the moderate left pleural effusion.")
        self.assertEqual(row[COL("Pleural Effusion")], 1.0)

    def test_pericardial_effusion_is_not_pleural(self):
        row = self.label("Small pericardial effusion.")
        self.assertTrue(math.isnan(row[COL("Pleural Effusion")]))

    def test_positive_beats_negative_mentions(self):
        row = self.label("No effusion on the right. Small left effusion.")
        self.assertEqual(row[COL("Pleural Effusion")], 1.0)

    def test_no_finding_ignores_support_devices(self):
        row = self.label("Endotracheal tube in place. Lungs are clear. No effusion.")
        self.assertEqual(row[COL("Support Devices")], 1.0)
        self.assertEqual(row[COL("No Finding")], 1.0)

    def test_cardiomegaly_phrasings(self):
        for text in ("Mild cardiomegaly.", "The heart is mildly enlarged."):
            self.assertEqual(self.label(text)[COL("Cardiomegaly")], 1.0, text)

    def test_accepts_token_lists(self):
        tokens = ["small", "left", "effusion", "."]
        np.testing.assert_array_equal(
            self.labeler([tokens]), self.labeler(["small left effusion ."])
        )


class TestClinicalEfficacy(unittest.TestCase):
    def test_binarize(self):
        labels = np.array([[1.0, 0.0, -1.0, np.nan]])
        self.assertEqual(binarize_labels(labels).tolist(), [[1, 0, 0, 0]])
        self.assertEqual(
            binarize_labels(labels, uncertain_positive=True).tolist(), [[1, 0, 1, 0]]
        )

    def test_perfect_agreement(self):
        labels = CheXpertKeywordLabeler()(["Small effusion.", "Cardiomegaly."])
        scores = clinical_efficacy(labels, labels)
        self.assertEqual(scores["accuracy"], 1.0)
        self.assertEqual(scores["f1/Pleural Effusion"], 1.0)

    def test_macro_average_over_fourteen_observations(self):
        truth = np.full((2, 14), np.nan)
        truth[:, COL("Edema")] = 1.0
        pred = np.full((2, 14), np.nan)
        scores = clinical_efficacy(truth, pred)
        self.assertAlmostEqual(scores["accuracy"], 13 / 14)
        self.assertEqual(scores["f1"], 0.0)
        self.assertEqual(len([k for k in scores if k.startswith("f1/")]), 14)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            clinical_efficacy(np.zeros((2, 14)), np.zeros((3, 14)))


if __name__ == "__main__":
    unittest.main()
