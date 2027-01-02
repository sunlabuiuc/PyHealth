# Author: Zhaojie Chai
# Description: Check the local constrained interpreter without model downloads.

"""Test token constraints, aggregation and blinded inputs with no remote calls."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from examples.interpretability import planted_neurons as bench
from examples.interpretability import qwen_planted as qwen
from examples.interpretability import run_neuron_benchmark as harness


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        self.messages = messages
        return "ctx"

    def encode(self, text, **kwargs):
        if text in ("single", "both"):
            return [128 if text == "single" else 129]
        return list(text.encode("ascii"))

    def decode(self, ids, **kwargs):
        return "".join({128: "single", 129: "both"}.get(i, chr(i)) for i in ids)


class FakeModel:
    def __init__(self, kind):
        self.kind = kind
        self.n = 0

    def __call__(self, input_ids, past_key_values, **kwargs):
        if past_key_values != (self.n or None):
            raise AssertionError("Stale cache")
        self.n += 1
        logits = torch.zeros(1, 1, 130)
        logits[0, 0, 128 if self.kind == "single" else 129] = 2
        logits[0, 0, ord("3")] = 1
        return SimpleNamespace(logits=logits, past_key_values=self.n)


class InterpreterTest(unittest.TestCase):
    def test_no_tools_and_distinct_indices(self):
        for kind in ("single", "both"):
            tok = Tokenizer()
            model = FakeModel(kind)
            item = qwen.predict(model, tok, "schema", "anonymous")
            self.assertEqual(
                [m["content"] for m in tok.messages], ["schema", "anonymous"]
            )
            self.assertEqual(item["scored_choices"], model.n)
            self.assertEqual(item["prompt_tokens"], 3)
            reply = bench._freeze(item["reply"])
            self.assertEqual(len(reply.features), 1 if kind == "single" else 2)
            self.assertIn(33, reply.features)
            self.assertEqual(reply.units, ((33, 3.3, 3.3),) * 8)

    def test_writes_only_aggregates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            summary = {"single": {"model": {}, "methods": {"external": {}}}}
            report = {"summary": summary, "runs": ["private"]}
            batch = {
                "model": qwen.MODEL,
                "revision": qwen.REVISION,
                "torch": "test",
                "transformers": "test",
                "responses": {"secret": "private"},
            }
            harness.save_results(report, batch, root, "abc")
            (path,) = root.rglob("result.json")
            data = json.loads(path.read_text())
            self.assertEqual(data["git_commit"], "abc")
            self.assertNotIn("private", path.read_text())
            self.assertNotIn("secret", path.read_text())
            with self.assertRaises(ValueError):
                harness.save_results(
                    report, {**batch, "revision": "other"}, root, "abc"
                )
