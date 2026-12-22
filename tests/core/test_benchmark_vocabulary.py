"""Synthetic structured vocabulary tests. No model weights are required."""

import json
import unittest

from pyhealth.benchmarks.vocabulary import vocabulary_coverage


class TinyTokenizer:
    def __len__(self):
        return 3

    def event_to_id(self, code, value=None):
        if code == "lab/1":
            return 1 if 0 <= value < 2 else None
        return {"dx/1": 0, "reserved": 2}.get(code)


class TestCoverage(unittest.TestCase):
    def test_unique_and_event_denominators(self):
        events = [("dx/1", None)] * 3 + [("lab/1", 1), ("lab/1", 2), ("other/1", None)]
        result = vocabulary_coverage(iter(events), TinyTokenizer())
        self.assertEqual(
            result,
            {
                "distinct_codes": 3,
                "mapped_distinct_codes": 2,
                "partially_mapped_codes": 1,
                "distinct_coverage": 2 / 3,
                "events": 6,
                "mapped_events": 4,
                "event_coverage": 4 / 6,
            },
        )
        self.assertNotIn("dx/1", json.dumps(result, allow_nan=False))

    def test_zero_is_valid_and_special_ids_are_excluded(self):
        result = vocabulary_coverage(
            [("dx/1", None)] * 3 + [("reserved", None)],
            TinyTokenizer(),
            special_ids=[2],
        )
        self.assertEqual(result["distinct_coverage"], 0.5)
        self.assertEqual(result["event_coverage"], 0.75)
        self.assertEqual(result["partially_mapped_codes"], 0)

    def test_unknown_and_empty(self):
        r = vocabulary_coverage([("absent", None)], TinyTokenizer())
        self.assertEqual(r["distinct_coverage"], 0.0)
        self.assertEqual(r["event_coverage"], 0.0)
        empty = vocabulary_coverage([], TinyTokenizer())
        self.assertIsNone(empty["distinct_coverage"])
        self.assertIsNone(empty["event_coverage"])

    def test_reject_invalid_ids(self):
        for bad in (True, -1, 3, "id", 1.5):
            with self.assertRaises(ValueError):
                vocabulary_coverage([], TinyTokenizer(), special_ids=[bad])
            tokenizer = TinyTokenizer()
            tokenizer.event_to_id = lambda code, value, idx=bad: idx
            with self.assertRaises(ValueError):
                vocabulary_coverage([("dx/1", None)], tokenizer)

    def test_reject_malformed_codes_and_unaligned_text(self):
        with self.assertRaises(TypeError):
            vocabulary_coverage([], object())
        for bad in ("", None, " dx/1", 1):
            with self.assertRaises(ValueError):
                vocabulary_coverage([(bad, None)], TinyTokenizer())
