"""Unit tests ensuring Scorer._get_missing_modules() never runs pip at runtime."""

import logging
import unittest
from unittest.mock import patch

from pyhealth.nlp.metrics import ScoreMethod, Scorer


class _FakeMissingMethod(ScoreMethod):
    def missing_modules(self):
        return ("nonexistent_pkg_for_test",)

    def _score(self, meth, context):
        yield from ()


class TestScorerMissingModules(unittest.TestCase):
    def test_missing_modules_warns_without_runtime_pip_install(self):
        scorer = Scorer(methods={"fake": _FakeMissingMethod()})
        with (
            patch("os.system") as mock_system,
            patch("subprocess.run") as mock_run,
            patch("subprocess.Popen") as mock_popen,
            self.assertLogs("pyhealth.nlp.metrics", level=logging.WARNING) as logs,
        ):
            missing = scorer._get_missing_modules()

        mock_system.assert_not_called()
        mock_run.assert_not_called()
        mock_popen.assert_not_called()
        self.assertEqual(missing, ("nonexistent_pkg_for_test",))
        self.assertNotIn("fake", scorer.methods)
        self.assertTrue(any("pyhealth[nlp]" in msg for msg in logs.output))
        self.assertFalse(hasattr(scorer, "_install"))
        self.assertFalse(hasattr(scorer, "_install_all"))


if __name__ == "__main__":
    unittest.main()
