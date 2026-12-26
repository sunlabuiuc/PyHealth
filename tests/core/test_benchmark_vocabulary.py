# Zhaojie Chai (ZhaojieC)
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


class TestTaskCoverage(unittest.TestCase):
    def test_clmbr_view(self):
        from datetime import datetime

        from pyhealth.benchmarks.vocabulary import task_vocabulary_coverage
        from pyhealth.models.clmbr import CLMBRTokenizer

        tok = CLMBRTokenizer(
            {
                "vocab": [
                    {"type": "code", "code_string": "dx/1"},
                    {
                        "type": "numeric",
                        "code_string": "lab/1",
                        "val_start": 0,
                        "val_end": 2,
                    },
                ]
            }
        )
        t = datetime(2020, 1, 1)
        rows = [
            {
                "cutoff": t,
                "events": [
                    (t, "dx/1", None, None),
                    (t, "dx/1", None, None),
                    (t, "lab/1", "1", "u"),
                    (t, "lab/1", "2", "u"),
                ],
            }
        ]
        r = task_vocabulary_coverage(
            iter(rows), tok, cutoff_key="cutoff", special_ids=()
        )
        self.assertEqual((r["events"], r["mapped_events"]), (4, 3))
        self.assertEqual(r["partially_mapped_codes"], 1)
        self.assertEqual(len(tok.encode(rows[0]["events"])[0]), 2)
        rows[0]["cutoff"] = datetime(2019, 12, 31)
        with self.assertRaises(ValueError):
            task_vocabulary_coverage(rows, tok, cutoff_key="cutoff", special_ids=())

    def test_hf_view(self):
        from datetime import datetime

        from pyhealth.benchmarks.vocabulary import task_vocabulary_coverage
        from pyhealth.models.ehr_fm import HF_EHR_SPECIAL_TOKENS, HFEHRTokenizer

        tok = HFEHRTokenizer(
            [
                {
                    "type": "numerical_range",
                    "code": "lab/1",
                    "tokenization": {"unit": "u", "range_start": 0, "range_end": 2},
                }
            ]
        )
        reserved = [i for i, s in enumerate(tok.vocab) if s in HF_EHR_SPECIAL_TOKENS]
        t = datetime(2020, 1, 1)
        rows = [
            {"cutoff": t, "events": [(t, "lab/1", "2", "u"), (t, "dx/1", None, None)]}
        ]
        r = task_vocabulary_coverage(
            rows, tok, cutoff_key="cutoff", special_ids=reserved
        )
        self.assertEqual((r["mapped_events"], r["distinct_codes"]), (1, 2))
