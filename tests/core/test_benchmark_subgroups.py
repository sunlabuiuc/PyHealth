"""Synthetic repeated visits, missing attributes and fixed-threshold checks."""

import json
import unittest

from pyhealth.benchmarks.subgroups import subgroup_scores


def fixture():
    samples, predictions = [], []
    for i, (person, group, label, prob) in enumerate(
        [
            (1, "A", 1, 0.90),
            (1, "A", 1, 0.80),
            (2, "A", 0, 0.85),
            (3, "A", 0, 0.10),
            (4, "B", 1, 0.45),
            (5, "B", 0, 0.20),
            (6, None, 1, 0.30),
            (7, None, 0, 0.40),
            (8, "C", 1, 0.70),
        ]
    ):
        key = {
            "patient_id": f"person-{person}",
            "stay_id": f"visit-{i}",
            "as_of": "hour-6",
        }
        samples.append(dict(key, race=group, label=label))
        predictions.append(dict(key, prob=prob))
    return samples, predictions


class TestSubgroups(unittest.TestCase):
    def test_repeated_visits(self):
        samples, preds = fixture()
        with self.assertWarnsRegex(UserWarning, "single class"):
            report = subgroup_scores(samples, reversed(preds), threshold=0.5)
        self.assertEqual(report["threshold"], 0.5)
        self.assertNotIn("person-", json.dumps(report, allow_nan=False))
        race = report["groups"]["race"]
        self.assertEqual(race["counts"], {"A": 4, "B": 2, "C": 1, "unknown": 2})
        self.assertIsNone(report["groups"]["age_group"]["scores"])
        scores = race["scores"]
        self.assertEqual(
            scores["A"], {"auc": 0.75, "acc": 0.75, "fpr": 0.5, "fnr": 0.0}
        )
        self.assertEqual(scores["B"], {"auc": 1.0, "acc": 0.5, "fpr": 0.0, "fnr": 1.0})
        self.assertEqual(scores["unknown"]["auc"], 0.0)
        self.assertIsNone(scores["C"]["auc"])
        self.assertIsNone(scores["C"]["fpr"])

    def test_hourly_predictions_and_boundary(self):
        s, p = fixture()
        rows = [dict(s[0], race="gap"), dict(s[0], race="gap", as_of="hour-7", label=0)]
        preds = [dict(p[0], prob=0.5), dict(p[0], as_of="hour-7", prob=0.2)]
        got = subgroup_scores(rows, preds, threshold=0.5)
        self.assertEqual(got["groups"]["race"]["scores"]["gap"]["acc"], 1.0)

    def test_alignment_errors(self):
        s, p = fixture()
        for a, b in [
            ([], []),
            (s + s, p),
            (s, p + p),
            (s, p[:-1]),
            (s[:-1], p),
            (s, [dict(p[0], as_of="other"), *p[1:]]),
            (s, [dict(p[0], patient_id=""), *p[1:]]),
            ([dict(s[0], label=4), *s[1:]], p),
            ([dict(s[0], age_group=42), *s[1:]], p),
        ]:
            with self.assertRaises(ValueError):
                subgroup_scores(a, b, threshold=0.5)

    def test_inputs(self):
        s, p = fixture()
        for bad in (None, True, -0.1, 1.1, float("nan"), float("inf"), "0.3"):
            with self.assertRaises(ValueError):
                subgroup_scores(s, p, threshold=bad)
            with self.assertRaises(ValueError):
                subgroup_scores(s, [dict(p[0], prob=bad), *p[1:]], threshold=0.5)
