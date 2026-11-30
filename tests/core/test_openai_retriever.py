"""Unit tests for lazy API key lookup, timeout, and status checks in openai_retriever."""

import importlib.util
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import requests

_MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "pyhealth"
    / "medcode"
    / "pretrained_embeddings"
    / "lm_emb"
    / "openai_retriever.py"
)


def _load_openai_retriever():
    spec = importlib.util.spec_from_file_location("openai_retriever", _MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestOpenAIRetriever(unittest.TestCase):
    def test_import_succeeds_without_openai_api_key(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENAI_API_KEY"}
        subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import importlib.util; "
                    f"spec = importlib.util.spec_from_file_location('openai_retriever', {str(_MODULE_PATH)!r}); "
                    "mod = importlib.util.module_from_spec(spec); "
                    "spec.loader.exec_module(mod)"
                ),
            ],
            env=env,
            check=True,
            capture_output=True,
            text=True,
        )

    def test_missing_api_key_raises_runtime_error(self):
        mod = _load_openai_retriever()
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "OPENAI_API_KEY"):
                mod.embedding_retrieve("diabetes")

    def test_passes_timeout_checks_status_and_returns_embedding(self):
        mod = _load_openai_retriever()
        captured = {}
        fake_response = MagicMock()
        fake_response.json.return_value = {"data": [{"embedding": [0.1, 0.2, 0.3]}]}

        def fake_post(url, *, headers, data, timeout):
            captured["url"] = url
            captured["headers"] = headers
            captured["timeout"] = timeout
            return fake_response

        with (
            patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test"}, clear=False),
            patch.object(mod.requests, "post", side_effect=fake_post),
        ):
            emb = mod.embedding_retrieve("hypertension", timeout=15.0)

        self.assertEqual(emb, [0.1, 0.2, 0.3])
        self.assertEqual(captured["timeout"], 15.0)
        self.assertEqual(captured["headers"]["Authorization"], "Bearer sk-test")
        fake_response.raise_for_status.assert_called_once_with()

    def test_http_error_propagates_from_raise_for_status(self):
        mod = _load_openai_retriever()
        fake_response = MagicMock()
        fake_response.raise_for_status.side_effect = requests.HTTPError(
            "401 Unauthorized"
        )

        with patch.object(mod.requests, "post", return_value=fake_response):
            with self.assertRaises(requests.HTTPError):
                mod.embedding_retrieve("hypertension", api_key="sk-bad")


if __name__ == "__main__":
    unittest.main()
