"""Synthetic independent cutoff tests for BTY-118. Zhaojie Chai (@ZhaojieC)."""

import unittest
from fractions import Fraction

from pyhealth.benchmarks.dka_screening import DKAWindowScores, evaluate_dka_screening


def rows(patient, triples):
    return [
        DKAWindowScores(patient, "visit", i, 3, *triple)
        for i, triple in enumerate(triples)
    ]


VAL = rows("v", [(1, 0.9, 0.9), (1, 0.8, 0.8), (1, 0.1, 0.95), (0, 0.9, 0.85)])
HELD = rows("h", [(1, 0.1, 0.9), (0, 0.9, 0.8), (1, 0.2, 0.7)])
GOALS = {"min_screen_sensitivity": 0.6, "min_staged_recall": 0.6}


def exhaustive(pool, positives, floor):
    candidates = []
    for t in {w.confirm for w in pool}:
        selected = [w.label for w in pool if w.confirm >= t]
        recall = Fraction(sum(selected), positives)
        if recall >= floor:
            candidates.append((Fraction(sum(selected), len(selected)), recall, t))
    return max(candidates)[2]


class TestIndependentConfirm(unittest.TestCase):
    def test_divergence_and_default(self):
        base = evaluate_dka_screening(VAL, HELD, **GOALS)
        extra = evaluate_dka_screening(VAL, HELD, **GOALS, independent_confirm=True)
        self.assertEqual(extra.pop("confirm_only_calls"), 3)
        self.assertEqual(extra.pop("independent_confirm_cutoff"), 0.9)
        self.assertEqual(
            extra.pop("independent_confirm_only"),
            {"tp": 1, "fp": 0, "tn": 1, "fn": 1, "precision": 1.0, "recall": 0.5},
        )
        self.assertEqual(extra, base)
        self.assertEqual(base["confirm_cutoff"], 0.8)
        self.assertEqual(base["confirm_only"]["fp"], 1)
        self.assertEqual(base["test_referrals"], 1)

    def test_frozen_before_scoring(self):
        flipped = [w._replace(label=1 - w.label) for w in HELD]
        a, b = [
            evaluate_dka_screening(VAL, part, **GOALS, independent_confirm=True)
            for part in (HELD, flipped)
        ]
        for key in ("screen_cutoff", "confirm_cutoff", "independent_confirm_cutoff"):
            self.assertEqual(a[key], b[key])
        self.assertNotEqual(
            a["independent_confirm_only"], b["independent_confirm_only"]
        )

    def test_tied_blocks_and_equal_precision(self):
        tied = rows("t", [(1, 0.7, 0.9), (0, 0.7, 0.9), (1, 0.7, 0.6), (0, 0.7, 0.6)])
        for val, floor, expected in [(tied, 0.5, 0.6), (VAL, 0.6, 0.9)]:
            for seq in (val, val[::-1]):
                out = evaluate_dka_screening(
                    seq,
                    HELD,
                    min_screen_sensitivity=floor,
                    min_staged_recall=floor,
                    independent_confirm=True,
                )
                routed = [w for w in val if w.screen >= out["screen_cutoff"]]
                self.assertEqual(out["independent_confirm_cutoff"], expected)
                for pool, key in [
                    (val, "independent_confirm_cutoff"),
                    (routed, "confirm_cutoff"),
                ]:
                    self.assertEqual(
                        out[key],
                        exhaustive(
                            pool, sum(w.label for w in val), Fraction(str(floor))
                        ),
                    )

    def test_no_cascade_fallback(self):
        with self.assertRaisesRegex(ValueError, "Screen misses"):
            evaluate_dka_screening(
                VAL,
                HELD,
                min_screen_sensitivity=0.6,
                min_staged_recall=1.0,
                independent_confirm=True,
            )
        with self.assertRaises(TypeError):
            evaluate_dka_screening(VAL, HELD, **GOALS, independent_confirm="false")
