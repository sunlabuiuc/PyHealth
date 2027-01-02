"""Synthetic validation export through the example, without training.

Zhaojie Chai (@ZhaojieC). Check capture isolation and CLI import provenance.
"""

import io
import json
import runpy
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from examples import dka_cascade as cascade


class FixedScore(torch.nn.Module):
    def forward(self, x):
        return {"y_prob": torch.tensor(x)}


class TestValidationCapture(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "validation.json"
        _, self.val, self.test = cascade._split(1337)
        self.validation = {tuple(x) for _, x, _ in self.val}

    def execute(self, **options):
        def fit(train, width, cls):
            score = 0.75 if width == 1 else 0.5
            return (
                FixedScore(),
                lambda x: score if tuple(x) in self.validation else 0.25,
            )

        out = io.StringIO()
        with (
            patch.object(cascade, "_fit", side_effect=fit),
            patch.object(torch, "manual_seed"),
            redirect_stdout(out),
        ):
            cascade._execute((1337,), **options)
        return out.getvalue()

    def test_default_and_validation_only(self):
        with patch.object(cascade, "_validation_record") as record:
            default = self.execute()
            record.assert_not_called()
        self.assertFalse(self.path.exists())
        self.assertEqual(default, self.execute(output=self.path))
        (report,) = json.loads(default)
        self.assertEqual(len(report["trace"]), len(self.test))
        self.assertNotIn("validation", report)
        (saved,) = json.loads(self.path.read_text())
        self.assertEqual(saved["partition"], "validation")
        self.assertEqual(
            set(saved),
            {"schema", "seed", "partition", "patients", "policy", "cutoffs", "windows"},
        )
        self.assertEqual(saved["patients"], sorted({k[0] for k, _, _ in self.val}))
        self.assertEqual(
            [
                (tuple(w["key"]), w["label"], w["screen"], w["full_reference"])
                for w in saved["windows"]
            ],
            sorted((k, y, 0.75, 0.5) for k, _, y in self.val),
        )
        with patch.object(cascade, "_run", side_effect=AssertionError):
            self.execute(verify=self.path)

    def test_no_overwrite(self):
        self.path.write_bytes(b"keep")
        with patch.object(cascade, "_run") as run, self.assertRaises(FileExistsError):
            self.execute(output=self.path)
        run.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"keep")

    def test_reject_test_key_and_wrong_partition(self):
        self.execute(output=self.path)
        original = self.path.read_bytes()
        for change in ("key", "partition"):
            with self.subTest(change=change):
                records = json.loads(original)
                if change == "key":
                    records[0]["windows"][0]["key"] = list(self.test[0][0])
                else:
                    records[0]["partition"] = "test"
                self.path.write_text(json.dumps(records))
                with self.assertRaises(ValueError):
                    self.execute(verify=self.path)

    def test_verify_checks_import_root_before_read(self):
        source = Path(cascade.__file__).resolve()
        foreign = self.path.parent / "examples" / source.name
        foreign.parent.mkdir()
        foreign.write_bytes(source.read_bytes())
        self.execute(output=self.path)

        def verify(script):
            argv = [str(script), "--smoke", "--verify-validation", str(self.path)]
            with patch.object(sys, "argv", argv):
                runpy.run_path(str(script), run_name="__main__")

        with patch.object(torch, "set_num_threads", side_effect=AssertionError):
            with (
                redirect_stdout(io.StringIO()) as out,
                self.assertRaises(SystemExit) as ok,
            ):
                verify(source)
            self.assertEqual(ok.exception.code, 0)
            self.assertEqual(out.getvalue(), "Synthetic validation capture verified\n")
            self.path.unlink()
            with self.assertRaises(FileNotFoundError):
                verify(source)
            with self.assertRaisesRegex(SystemExit, "^Unexpected PyHealth import "):
                verify(foreign)
