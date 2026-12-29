"""Runs examples/diagnosis_prediction/chet_mimic3.py on the bundled demo.

Contributor: Derek Jiu (GitHub: DerekJiu)
Paper: "Context-aware Health Event Prediction via Transition Functions on
    Dynamic Disease Graphs" (CHET; Lu, Han and Ning, AAAI 2022),
    https://arxiv.org/abs/2112.05195
"""

import contextlib
import importlib.util
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

EXAMPLE = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "diagnosis_prediction"
    / "chet_mimic3.py"
)


def _load_example():
    spec = importlib.util.spec_from_file_location("chet_mimic3_example", EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_example(*arguments: str) -> str:
    """Runs the example like the command line does and returns what it prints."""
    output = io.StringIO()
    with (
        patch("sys.argv", [str(EXAMPLE), *arguments]),
        contextlib.redirect_stdout(output),
    ):
        _load_example().main()
    return output.getvalue()


class TestCHETMIMIC3Example(unittest.TestCase):
    def test_runs_to_the_end_when_a_part_has_one_label(self):
        undefined = "All test patients have the same label: AUROC is undefined (nan)."
        with tempfile.TemporaryDirectory() as cache_dir:
            # Seed 0: neither validation patient has heart failure, two of the
            # three test patients do. Seed 1: no test patient has it.
            for seed, positives in [("0", 2), ("1", 0)]:
                with self.subTest(seed=seed):
                    printed = _run_example(
                        "--epochs", "1", "--seed", seed, "--cache-dir", cache_dir
                    )
                    self.assertIn("validation 2, test 3", printed)
                    self.assertIn(f"With heart failure: {positives}\n", printed)
                    self.assertEqual("AUROC nan" in printed, positives == 0)
                    self.assertEqual(undefined in printed, positives == 0)


if __name__ == "__main__":
    unittest.main()
