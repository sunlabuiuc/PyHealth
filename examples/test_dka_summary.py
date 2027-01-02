"""Small invented trace, no training or saved predictions required.

Zhaojie Chai (@ZhaojieC).
"""

import json
import unittest

from examples.dka_summary import decode, metrics


def fixture():
    ids = [f"p{i:02}" for i in range(20)]
    trace = []
    for i in range(8):
        sent = i < 2
        trace.append(
            {
                "key": [ids[i // 2], "a", 1 + i % 2, 1],
                "label": int(i < 7),
                "screen": (9 - i) / 10,
                "full_score": 0.5,
                "conditional_score": 0.5 if sent else None,
                "sent": sent,
                "positive": sent,
            }
        )
    counts = {"tp": 2, "fp": 0, "tn": 1, "fn": 5}
    return {
        "seed": 1337,
        "status": "ok",
        "patients": [ids[8:], ids[4:8], ids[:4]],
        "trace": trace,
        "referred_keys": [r["key"] for r in trace if r["sent"]],
        "calls": {"referred": 2, "full_reference": 8, "screen": 8},
        "metrics": {
            "screen_cutoff": 0.8,
            "confirm_cutoff": 0.5,
            "test_referrals": 2,
            "staged": counts,
            "screen_only": counts,
        },
    }


class SummaryTest(unittest.TestCase):
    def test_frozen_gate(self):
        record = fixture()
        record["trace"].reverse()
        (result,) = decode(json.dumps([record]))
        self.assertEqual(result["point"]["screen"]["auroc"], 1)
        self.assertEqual(result["point"]["screen"]["ap"], 1)
        self.assertEqual(result["screen_gate"]["recall"], 2 / 7)
        self.assertEqual(result["cascade"]["recall"], 2 / 7)
        self.assertEqual(
            result["point"]["full_score"], {"auroc": 0.5, "ap": 7 / 8, "brier": 0.25}
        )
        self.assertEqual(result["missing"]["no_negative"], 81)
        self.assertIsNone(metrics([(0, 0.1)])["ap"])

    def test_invalid(self):
        record = fixture()
        for data in ([], record, [record, record], [dict(record, status="failed")]):
            with self.assertRaises(ValueError):
                decode(json.dumps(data))
        record["trace"][-1]["conditional_score"] = 0
        with self.assertRaises(ValueError):
            decode(json.dumps([record]))
