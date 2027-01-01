"""Hand-scored synthetic checks for the BiteNet reproduction example."""

import unittest

import numpy as np
from sklearn.metrics import average_precision_score

from examples.bitenet_mimic3 import diagnosis_precision_at_k, readmission_pr_auc


class TestBiteNetMetrics(unittest.TestCase):
    def test_pr_auc(self):
        labels = np.array([1, 0, 1, 0])
        scores = np.array([0.9, 0.8, 0.7, 0.1])
        # Recall increases twice by 1/2. The second trapezoid runs from
        # precision 1/2 to 2/3, while average precision uses only 2/3.
        self.assertAlmostEqual(readmission_pr_auc(labels, scores), 19 / 24)
        self.assertAlmostEqual(readmission_pr_auc(labels[:, None], scores[:, None]), 19 / 24)
        self.assertAlmostEqual(average_precision_score(labels, scores), 5 / 6)

    def test_patient_denominators_and_ties(self):
        labels = np.zeros((2, 30))
        labels[0, [0, 5]] = 1
        labels[1, [0, 1, 2, 3, 5, 6]] = 1
        scores = np.tile(np.arange(30, 0, -1), (2, 1))
        scores[0, 5] = scores[0, 4]  # Lower column index wins the fifth place.
        result = diagnosis_precision_at_k(labels, scores)
        # 1/2 and 4/5 receive equal patient weight.
        self.assertAlmostEqual(result["precision@5"], 0.65)
        self.assertAlmostEqual(result["precision@5_std"], 0.15)
        for k in (10, 15, 20, 25, 30):
            self.assertEqual(result[f"precision@{k}"], 1)
            self.assertEqual(result[f"precision@{k}_std"], 0)

    def test_filtered_vocabulary(self):
        # Two of three true categories rank in the top five of six columns.
        labels = np.array([[1, 1, 0, 0, 0, 1]], dtype=np.float32)
        scores = np.array([[0.9, 0.8, 0.7, 0.6, 0.5, 0.4]], dtype=np.float32)
        result = diagnosis_precision_at_k(labels, scores)
        self.assertEqual(result["precision@5"], 2 / 3)
        for k in (10, 15, 20, 25, 30):
            self.assertEqual(result[f"precision@{k}"], 1)
            self.assertEqual(result[f"precision@{k}_std"], 0)

    def test_undefined_scores(self):
        with self.assertRaisesRegex(ValueError, "true category"):
            diagnosis_precision_at_k([[0, 0]], [[0.9, 0.1]])
        with self.assertRaisesRegex(ValueError, "both classes"):
            readmission_pr_auc([1, 1], [0.1, 0.2])
        with self.assertRaisesRegex(ValueError, "matching"):
            readmission_pr_auc([1, 0], [0.3])
        with self.assertRaisesRegex(ValueError, "finite"):
            diagnosis_precision_at_k([[1]], [[np.nan]])
