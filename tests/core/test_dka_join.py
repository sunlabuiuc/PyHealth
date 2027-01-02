"""Synthetic score join tests for BTY-118. Zhaojie Chai (@ZhaojieC)."""

import unittest

from pyhealth.benchmarks.dka_screening import (
    DKAWindowScores,
    evaluate_dka_screening,
    join_dka_scores,
)

A = ("one", "first", 1, 6)
B = ("one", "second", 1, 6)
C = ("one", "second", 3, 6)
D = ("two", "first", 1, 6)
E = ("three", "last", 8, 6)
LABELS = [(C, 1), (E, 0), (B, 0), (D, 1), (A, 1)]
SCREEN = [(B, 0.1), (E, 0.0), (A, 0.9), (C, 0.8), (D, 0.7)]
CONFIRM = [(D, 0.6), (B, 0.5), (C, 0.7), (A, 0.8), (E, 0.2)]


def batches(rows, size):
    for i in range(0, len(rows), size):
        yield iter(rows[i : i + size])


class TestJoin(unittest.TestCase):
    def test_permutations(self):
        rows = join_dka_scores(LABELS, batches(SCREEN, 2), batches(CONFIRM, 3))
        expected = [
            DKAWindowScores(*A, 1, 0.9, 0.8),
            DKAWindowScores(*B, 0, 0.1, 0.5),
            DKAWindowScores(*C, 1, 0.8, 0.7),
            DKAWindowScores(*D, 1, 0.7, 0.6),
            DKAWindowScores(*E, 0, 0.0, 0.2),
        ]
        self.assertEqual(rows, sorted(expected))
        other = join_dka_scores(
            reversed(LABELS), batches(SCREEN[::-1], 4), batches(CONFIRM[::-1], 2)
        )
        self.assertEqual(rows, other)
        val = [DKAWindowScores("other", "visit", 5, 6, 1, 0.7, 0.6)]

        def score(test):
            return evaluate_dka_screening(
                val, test, min_screen_sensitivity=0.9, min_staged_recall=0.8
            )

        self.assertEqual(score(rows), score(other))
        self.assertEqual(score(rows)["staged"]["tp"], 3)

    def test_rejections(self):
        for reason, labels, screen, confirm in [
            ("common omission", LABELS, SCREEN[1:], CONFIRM[:1] + CONFIRM[2:]),
            ("duplicate label", LABELS + [LABELS[0]], SCREEN, CONFIRM),
            ("overwrite", LABELS, SCREEN + [(A, 0.4)], CONFIRM),
            ("repeat", LABELS, SCREEN, CONFIRM + [CONFIRM[0]]),
            ("lost tail", LABELS, SCREEN[:-1], CONFIRM),
            ("lost confirm tail", LABELS, SCREEN, CONFIRM[:3]),
            ("extra", LABELS, SCREEN, CONFIRM + [(("new", "v", 1, 6), 0.3)]),
            ("no probability", LABELS, SCREEN[:-1] + [(D, None)], CONFIRM),
        ]:
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                join_dka_scores(labels, batches(screen, 2), batches(confirm, 3))

    def test_wrong_identity_at_equal_count(self):
        for bad in [
            A,  # another admission of the same patient, already present
            ("one", "third", 1, 6),
            ("one", "second", 2, 6),
            ("one", "second", 1, 7),
            ("one", "second", True, 6),
            ("one", "second", 1.0, 6),
        ]:
            changed = [(bad, 0.1), *SCREEN[1:]]
            with self.subTest(key=bad), self.assertRaises(ValueError):
                join_dka_scores(LABELS, [changed], [CONFIRM])

    def test_missing_view_and_payload_boundary(self):
        # E has no note. Both models still emitted valid scores, including zero.
        absent_notes = {E}
        rows = join_dka_scores(LABELS, [SCREEN], [CONFIRM])
        self.assertEqual([r.screen for r in rows if r[:4] in absent_notes], [0.0])
        with self.assertRaises(ValueError):
            join_dka_scores(LABELS, [SCREEN], [CONFIRM[:-1]])
        # Keys remain valid when two probabilities are attached incorrectly.
        swapped = [(D, 0.5), (B, 0.6), *CONFIRM[2:]]
        self.assertNotEqual(rows, join_dka_scores(LABELS, [SCREEN], [swapped]))
