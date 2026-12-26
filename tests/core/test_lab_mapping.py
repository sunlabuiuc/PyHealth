# Zhaojie Chai (ZhaojieC)
"""Adversarial offline tests. All artifacts and observations are artificial."""

import hashlib
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from unittest.mock import patch

from examples import demo_lab_coverage as impl
from examples import validate_lab_mapping as guard

try:
    import msgpack as codec
except ImportError:
    import ormsgpack as codec


def artifact(kind, code="concept", unit="unit", lo=0, hi=2):
    if kind == "CLMBR":
        return {
            "vocab": [
                {
                    "type": "numeric",
                    "code_string": code,
                    "val_start": lo,
                    "val_end": hi,
                    "unit": unit,
                }
            ]
        }
    return {
        "tokens": [
            {
                "type": "numerical_range",
                "code": code,
                "tokenization": {"unit": unit, "range_start": lo, "range_end": hi},
            }
        ]
    }


def files(root, kind, doc, code="concept", duplicate=False, alias=False):
    vocab = Path(root) / "vocabulary"
    contract = Path(root) / "contract"
    raw = codec.packb(doc) if kind == "CLMBR" else json.dumps(doc).encode()
    vocab.write_bytes(raw)
    pair = {"unit": "unit", "code": code}
    spec = {
        "kind": kind,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "items": {"lab/mock": pair},
    }
    if alias:
        spec["items"]["lab/alias"] = pair
    text = json.dumps(spec)
    if duplicate:
        text = text.replace(
            '"lab/mock":', '"lab/mock":{"unit":"other","code":"concept"},"lab/mock":'
        )
    contract.write_text(text)
    return kind, vocab, contract


def batch():
    return [{"pid": "artificial", "end": 0, "events": [(0, "lab/mock", "1", "unit")]}]


def scenarios():
    hf = artifact("HFEHR")
    token = guard.HFEHRTokenizer._token_string(hf["tokens"][0])
    hf["tokens"].append({"type": "code", "code": token})
    cl = artifact("CLMBR")
    cl["vocab"].append(dict(cl["vocab"][0], val_start=0.5))
    return [
        ("duplicate_contract", "HFEHR", artifact("HFEHR"), {"duplicate": True}),
        ("aliased_numeric_token", "HFEHR", hf, {}),
        ("overlapping_bins", "CLMBR", cl, {}),
        ("reserved_target", "CLMBR", artifact("CLMBR", "[UNK]"), {"code": "[UNK]"}),
        ("declared_pad", "CLMBR", dict(artifact("CLMBR"), pad_token_id=0), {}),
    ]


class TestMapping(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def load(self, kind, doc, **kw):
        return impl.local(*files(self.tmp.name, kind, doc, **kw))

    def test_unsafe(self):
        for _, kind, doc, kw in scenarios():
            self.assertIsNone(self.load(kind, doc, **kw)[1])

    def test_incomplete(self):
        for kind in ("CLMBR", "HFEHR"):
            for doc in (
                artifact(kind, unit="other"),
                artifact(kind, lo=3),
                artifact(kind, code="unmapped"),
            ):
                self.assertIsNone(self.load(kind, doc)[1])
            self.assertIsNone(self.load(kind, artifact(kind), alias=True)[1])
            self.assertIsNone(
                self.load(kind, dict(artifact(kind), unk_token_id=True))[1]
            )
            self.assertIsNone(self.load(kind, artifact(kind, "[PAD]"), code="[PAD]")[1])
        self.assertIsNone(
            self.load("CLMBR", dict(artifact("CLMBR"), is_hierarchical=True))[1]
        )
        self.assertIsNone(self.load("CLMBR", {"vocab": [{"type": "unused"}]})[1])

    def test_units_and_gaps(self):
        for kind in ("CLMBR", "HFEHR"):
            doc = artifact(kind)
            key = "tokens" if kind == "HFEHR" else "vocab"
            doc[key].extend(artifact(kind, unit="other", lo=3, hi=4)[key])
            self.assertIsNone(self.load(kind, doc)[1])
            _, tok, special = self.load(kind, artifact(kind))
            rows = batch()
            for val, unit in [
                ("1", "OTHER"),
                ("1", None),
                ("1", ""),
                (None, "unit"),
                ("NaN", "unit"),
                ("4", "unit"),
            ]:
                rows[0]["events"].append((0, "lab/mock", val, unit))
            rows[0]["events"].append((0, "lab/absent", "1", "unit"))
            pair = impl.score(rows, tok, special)
            self.assertEqual(pair.tolist(), [[1, 8], [1, 2], [1, 1]])

    def test_boundaries(self):
        for kind in ("CLMBR", "HFEHR"):
            key = "tokens" if kind == "HFEHR" else "vocab"
            doc = artifact(kind)
            doc[key].extend(artifact(kind, lo=2, hi=4)[key])
            _, tok, _ = self.load(kind, doc)
            self.assertEqual(
                tok.event_to_id("lab/mock", ("2", "unit")) is None, kind == "HFEHR"
            )
            self.assertIsNotNone(tok.event_to_id("lab/mock", ("3", "unit")))

    def test_in_range_wrong_bin(self):
        for kind in ("CLMBR", "HFEHR"):
            key = "tokens" if kind == "HFEHR" else "vocab"
            doc = artifact(kind)
            doc[key].extend(artifact(kind, lo=3, hi=4)[key])
            _, tok, special = self.load(kind, doc)
            with (
                patch.object(tok.model, "event_to_id", return_value=len(tok) - 1),
                self.assertRaises(ValueError),
            ):
                impl.score(batch(), tok, special)

    def test_cli(self):
        for kind in ("CLMBR", "HFEHR"):
            _, v, c = files(self.tmp.name, kind, artifact(kind))
            args = ["validate", kind, "--file", str(v), "--contract", str(c)]
            for state in ("valid", "corrupt", "missing"):
                if state == "corrupt":
                    v.write_bytes(b"")
                out = io.StringIO()
                with (
                    patch.object(sys, "argv", args[:2] if state == "missing" else args),
                    redirect_stdout(out),
                ):
                    if state == "valid":
                        guard.main()
                    else:
                        with self.assertRaises(SystemExit) as error:
                            guard.main()
                        self.assertEqual(error.exception.code, 2)
                result = json.loads(out.getvalue())
                self.assertEqual(set(result), {"kind", "status", "coverage"})
                self.assertIsNone(result["coverage"])
                self.assertEqual(
                    result["status"] == "local_file_user_attested", state == "valid"
                )

    def test_unique_one_shot_pairs(self):
        """Accept unsized decoder pairs once and reject a repeated key."""
        pairs = (("lower", 0), ("upper", 2))
        with self.subTest(case="valid"):
            result = guard.unique(pair for pair in pairs)
            self.assertEqual(result, {"lower": 0, "upper": 2})
        with self.subTest(case="duplicate"):
            error = "^Invalid lab mapping or observation window$"
            with self.assertRaisesRegex(ValueError, error):
                guard.unique(pair for pair in (*pairs, ("lower", 1)))

    def test_duplicate_serialization(self):
        for kind in ("CLMBR", "HFEHR"):
            _, v, c = files(self.tmp.name, kind, artifact(kind))
            if kind == "HFEHR":
                data = b'{"tokens":[],' + v.read_bytes()[1:]
            else:
                data = b"\x82" + v.read_bytes()[1:] * 2
            v.write_bytes(data)
            spec = json.loads(c.read_text())
            spec["sha256"] = hashlib.sha256(data).hexdigest()
            c.write_text(json.dumps(spec))
            self.assertIsNone(impl.local(kind, v, c)[1])

    def test_late_store(self):
        start = datetime.min + timedelta(days=5)
        adm = ("mock", start, None)
        end = start + impl.SPAN
        for shift, expected in [(0, True), (1, False)]:
            row = (
                "mock",
                end,
                (end + timedelta(seconds=shift)).isoformat(sep=" "),
                "mock",
                None,
                None,
            )
            self.assertEqual(bool(impl.eligible([row], adm, True)), expected)

    def test_wrong_id(self):
        for kind in ("CLMBR", "HFEHR"):
            _, tok, special = self.load(kind, artifact(kind))
            for value in (False, True, -1, len(tok), 1.0):
                with (
                    patch.object(tok.model, "event_to_id", return_value=value),
                    self.assertRaises(ValueError),
                ):
                    impl.score(batch(), tok, special)
            with patch.object(tok.model, "event_to_id", return_value=None):
                self.assertFalse(impl.score(batch(), tok, special)[:, 0].any())
            if kind == "HFEHR":
                for index in special:
                    with (
                        patch.object(tok.model, "event_to_id", return_value=index),
                        self.assertRaises(ValueError),
                    ):
                        impl.score(batch(), tok, special)

    def test_time(self):
        end = datetime.min + timedelta(days=5)
        for delta in (1, -49):
            rows = batch()
            rows[0]["end"] = end
            rows[0]["events"] = [
                (end, "lab/mock", "1", "unit"),
                (end + timedelta(hours=delta), "lab/mock", "1", "unit"),
            ]
            _, tok, special = self.load("HFEHR", artifact("HFEHR"))
            with (
                patch.object(
                    tok, "event_to_id", side_effect=AssertionError("early lookup")
                ),
                self.assertRaises(ValueError),
            ):
                impl.score(rows, tok, special)

    def test_missing_and_hash(self):
        for kind in ("CLMBR", "HFEHR"):
            self.assertIsNone(impl.local(kind, None, None)[1])
            k, v, c = files(self.tmp.name, kind, artifact(kind))
            self.assertIsNone(impl.local(k, v, None)[1])
            v.write_bytes(b"")
            self.assertIsNone(impl.local(k, v, c)[1])
