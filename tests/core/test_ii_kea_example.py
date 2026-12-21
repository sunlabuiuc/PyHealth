"""Tests for the helpers of examples/diagnosis_prediction/ii_kea_mimic3.py.

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)

They cover the data-use guard (credentialed MIMIC records may only go to an
LLM on this machine), the fake LLM and the bundled demo roots. Nothing is
loaded or sent anywhere.
"""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from pyhealth.models.ii_kea import SEP_TOKEN, decision_prompt, parse_decision

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "diagnosis_prediction"
    / "ii_kea_mimic3.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("ii_kea_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


example = _load_example()


def make_args(**overrides):
    args = {
        "fake_llm": False,
        "llm": "Qwen/Qwen3-8B",
        "base_url": None,
        "allow_remote_llm": False,
        "max_new_tokens": 64,
    }
    args.update(overrides)
    return SimpleNamespace(**args)


class TestIsLocal(unittest.TestCase):
    def test_local_hosts(self):
        for url in (
            "http://localhost:8000/v1",
            "http://127.0.0.1:8000/v1",
            "http://[::1]:8000/v1",
            "http://0.0.0.0:8000",
        ):
            self.assertTrue(example.is_local(url), url)

    def test_remote_or_missing_hosts(self):
        for url in (
            None,
            "",
            "https://api.openai.com/v1",
            "http://localhost.example.com/v1",
            "http://10.0.0.5:8000/v1",
        ):
            self.assertFalse(example.is_local(url), url)


class TestMakeLLM(unittest.TestCase):
    def test_refuses_remote_llm_for_credentialed_data(self):
        with patch("pyhealth.autoimprove.OpenAILLM") as openai_llm:
            for url in (None, "https://api.openai.com/v1"):
                with self.assertRaises(SystemExit):
                    example.make_llm(make_args(base_url=url), root_is_demo=False)
        openai_llm.assert_not_called()

    def test_allows_local_demo_or_explicit_remote(self):
        cases = [
            (make_args(base_url="http://localhost:8000/v1"), False),
            (make_args(base_url="https://api.openai.com/v1"), True),
            (
                make_args(base_url="https://api.openai.com/v1", allow_remote_llm=True),
                False,
            ),
        ]
        with patch("pyhealth.autoimprove.OpenAILLM") as openai_llm:
            for args, root_is_demo in cases:
                example.make_llm(args, root_is_demo=root_is_demo)
        self.assertEqual(openai_llm.call_count, len(cases))

    def test_fake_or_no_llm(self):
        with patch("pyhealth.autoimprove.OpenAILLM") as openai_llm:
            fake = example.make_llm(make_args(fake_llm=True), root_is_demo=False)
            none = example.make_llm(make_args(llm=None), root_is_demo=False)
        self.assertIsInstance(fake, example.FakeLLM)
        self.assertIsNone(none)
        openai_llm.assert_not_called()


class TestExampleHelpers(unittest.TestCase):
    def test_demo_roots_exist(self):
        for name, root in example.DEMO_ROOTS.items():
            self.assertTrue(root.is_dir(), f"{name}: {root}")

    def test_fake_llm_decision_parses(self):
        prompt = decision_prompt(["4019"], ["4280", "5853"], {}, [], {}, None)
        reply = example.FakeLLM()("system", prompt)
        self.assertIn(SEP_TOKEN, reply)
        predicted, _ = parse_decision(reply, ["4019", "4280", "5853"])
        self.assertEqual(predicted, ["4019", "4280", "5853"])


if __name__ == "__main__":
    unittest.main()
