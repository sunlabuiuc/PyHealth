"""The empirical compatibility matrix: canary suite, table, and the compat command."""

import contextlib
import dataclasses
import io
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from pyhealth.benchmarks import Result
from pyhealth.benchmarks.cpbench.cli import main
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.compat import (
    canary_suite,
    format_matrix,
    matrix_rows,
    run_compat,
)
from pyhealth.benchmarks.cpbench.protocol.runner import load_records, run_suite

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core"
RUNNER = "pyhealth.benchmarks.cpbench.protocol.runner.default_evaluate"
SECRET = "patient 112233 admitted 2151-02-02"
from pyhealth.benchmarks.cpbench.protocol import load_suite


def document(**overrides):
    base = {
        "name": "matrix",
        "seeds": [42, 43, 44],
        "alphas": [0.05, 0.1, 0.2],
        "metrics": ["accuracy"],
        "methods": [
            {"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"},
            {"name": "label", "class": "pyhealth.calib.predictionset.LABEL"},
        ],
        "datasets": [
            {
                "name": "mimic3",
                "profile": "full",
                "task": {"class": "pyhealth.tasks.MortalityPredictionMIMIC3"},
                "models": [
                    {"name": "rnn", "class": "pyhealth.models.RNN"},
                    {"name": "mlp", "class": "pyhealth.models.MLP"},
                ],
            },
            {
                "name": "mimic4",
                "profile": "full",
                "task": {"class": "pyhealth.tasks.MortalityPredictionMIMIC4"},
                "models": [{"name": "rnn", "class": "pyhealth.models.RNN"}],
            },
        ],
    }
    base.update(overrides)
    return base


ROOTS = {"mimic3": DEMO / "mimic3demo", "mimic4": DEMO / "mimic4demo"}


class Fake:
    """Succeeds, except for the listed (method class name, model class name) pairs."""

    def __init__(self, fail=()):
        self.fail = set(fail)
        self.calls = 0

    def __call__(self, evaluation, cache_dir):
        self.calls += 1
        method = evaluation.params["method"]["class"].__name__
        model = evaluation.params["model"]["class"].__name__
        if (method, model) in self.fail:
            return Result("failed", {}, {"error_type": "NotImplementedError", "error": SECRET})
        return Result("success", {"accuracy": 0.9}, {})


class TestCanarySuite(unittest.TestCase):
    def test_it_is_one_seed_one_alpha_on_the_dev_profile(self):
        suite = canary_suite(parse_suite(document()))
        self.assertEqual(suite.seeds, (42,))
        self.assertEqual(suite.alphas, (0.1,))
        self.assertEqual({entry.profile for entry in suite.datasets}, {"smoke"})
        self.assertTrue(suite.name.endswith("-canary"))

    def test_the_alpha_falls_back_to_the_first_when_0_1_is_absent(self):
        suite = canary_suite(parse_suite(document(alphas=[0.05, 0.2])))
        self.assertEqual(suite.alphas, (0.05,))

    def test_the_same_setup_under_two_profiles_runs_once(self):
        doc = document()
        both = dict(doc["datasets"][1], profile="smoke")
        doc["datasets"] = [doc["datasets"][1], both]
        suite = canary_suite(parse_suite(doc))
        self.assertEqual(len(suite.datasets), 1)
        self.assertEqual(len(expand(suite, roots=ROOTS)), 2)

    def test_every_dataset_model_and_method_gets_one_run(self):
        runs = expand(canary_suite(parse_suite(document())), roots=ROOTS)
        self.assertEqual(len(runs), (2 + 1) * 2)  # three setups x two methods


class TestMatrix(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.runs = expand(canary_suite(parse_suite(document())), roots=ROOTS)

    def test_rows_report_status_and_error_type(self):
        fake = Fake(fail={("LABEL", "MLP")})
        run_suite(self.runs, self.out, evaluate=fake, log=lambda *_: None)
        rows = matrix_rows(self.runs, load_records(self.out))
        failed = [r for r in rows if r["status"] == "failed"]
        self.assertEqual(len(failed), 1)
        self.assertEqual(
            (failed[0]["dataset"], failed[0]["model"], failed[0]["method"], failed[0]["error_type"]),
            ("mimic3", "mlp", "label", "NotImplementedError"),
        )
        self.assertEqual(sum(r["status"] == "success" for r in rows), 5)

    def test_runs_without_records_are_not_run(self):
        rows = matrix_rows(self.runs, {})
        self.assertEqual({r["status"] for r in rows}, {"not run"})

    def test_the_table_shows_ok_fail_and_the_error_type(self):
        run_suite(self.runs, self.out, evaluate=Fake(fail={("LABEL", "MLP")}), log=lambda *_: None)
        text = format_matrix(matrix_rows(self.runs, load_records(self.out)))
        lines = text.splitlines()
        self.assertTrue(lines[0].startswith("dataset/task/model"))
        self.assertIn("naive", lines[0])
        self.assertIn("label", lines[0])
        mlp_line = next(line for line in lines if "mimic3/MortalityPredictionMIMIC3/mlp" in line)
        self.assertIn("ok", mlp_line)
        self.assertIn("FAIL NotImplementedError", mlp_line)
        self.assertEqual(len(lines), 1 + 3)

    def test_error_messages_never_appear_in_the_table(self):
        run_suite(self.runs, self.out, evaluate=Fake(fail={("LABEL", "MLP")}), log=lambda *_: None)
        text = format_matrix(matrix_rows(self.runs, load_records(self.out)))
        self.assertNotIn("112233", text)
        self.assertNotIn("patient", text)


class TestRunCompat(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def test_it_runs_the_canary_resumes_and_writes_a_private_free_summary(self):
        suite = parse_suite(document())
        fake = Fake(fail={("BaseConformal", "RNN")})
        with mock.patch(RUNNER, fake):
            rows, counts = run_compat(suite, self.out, roots=ROOTS, log=lambda *_: None)
        self.assertEqual((counts["ran"], counts["failed"]), (6, 2))
        self.assertEqual(len(rows), 6)
        written = (self.out / "compat.json").read_text()
        self.assertEqual(len(json.loads(written)), 6)
        self.assertNotIn("112233", written)
        again = Fake()
        with mock.patch(RUNNER, again):
            _, counts = run_compat(suite, self.out, roots=ROOTS, log=lambda *_: None)
        self.assertEqual((again.calls, counts["skipped"]), (0, 6))

    def test_failed_combinations_are_retried_on_request(self):
        suite = parse_suite(document())
        with mock.patch(RUNNER, Fake(fail={("BaseConformal", "RNN")})):
            run_compat(suite, self.out, roots=ROOTS, log=lambda *_: None)
        retry = Fake()
        with mock.patch(RUNNER, retry):
            rows, _ = run_compat(suite, self.out, roots=ROOTS, retry_failed=True, log=lambda *_: None)
        self.assertEqual(retry.calls, 2)
        self.assertTrue(all(r["status"] == "success" for r in rows))


class TestCompatCommand(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.suite = self.root / "suite.yaml"
        self.suite.write_text(textwrap.dedent(
            """
            name: cmd
            seeds: [1, 2]
            alphas: [0.1]
            metrics: [accuracy]
            methods:
              - {name: naive, class: pyhealth.calib.predictionset.BaseConformal}
              - {name: label, class: pyhealth.calib.predictionset.LABEL}
            datasets:
              - name: mimic3
                task: {class: pyhealth.tasks.MortalityPredictionMIMIC3}
                models:
                  - {name: rnn, class: pyhealth.models.RNN}
            """
        ))
        self.roots = self.root / "roots.yaml"
        self.roots.write_text(f"mimic3: {DEMO / 'mimic3demo'}\n")
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def invoke(self, *extra, fake=None):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch(RUNNER, fake or Fake()), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main([
                "compat", "--suite", str(self.suite), "--roots", str(self.roots),
                "--cache", str(self.root / "cache"), "--out", str(self.root / "out"), *extra,
            ])
        return code, out.getvalue(), err.getvalue()

    def test_prints_the_matrix_and_exits_zero(self):
        code, out, _ = self.invoke()
        self.assertEqual(code, 0, out)
        self.assertIn("dataset/task/model", out)
        self.assertIn("mimic3/MortalityPredictionMIMIC3/rnn", out)
        self.assertTrue((self.root / "out" / "compat.json").is_file())

    def test_a_failure_is_shown_and_fail_on_error_gives_exit_one(self):
        fake = Fake(fail={("LABEL", "RNN")})
        code, out, _ = self.invoke(fake=fake)
        self.assertEqual(code, 0)
        self.assertIn("FAIL NotImplementedError", out)
        code, _, _ = self.invoke("--fail-on-error", fake=Fake(fail={("LABEL", "RNN")}))
        self.assertEqual(code, 1)

    def test_it_needs_a_cache_directory(self):
        out, err = io.StringIO(), io.StringIO()
        with mock.patch(RUNNER, Fake()), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(["compat", "--suite", str(self.suite), "--roots", str(self.roots),
                         "--out", str(self.root / "out")])
        self.assertEqual(code, 1)
        self.assertIn("no cache directory", err.getvalue())


class TestCanaryKeepsEveryCombination(unittest.TestCase):
    def test_a_setup_listed_twice_runs_the_union_of_its_methods_once(self):
        suite = load_suite()
        entry = suite.datasets[0]
        first = dataclasses.replace(entry, profile="smoke", methods=("naive",))
        second = dataclasses.replace(entry, profile="full", methods=("label",))
        again = dataclasses.replace(entry, profile="full", methods=("naive",))
        other = dataclasses.replace(entry.models[0], name="wider", params={"hidden_dim": 64})
        third = dataclasses.replace(entry, models=(other,), methods=("label",))
        canary = canary_suite(dataclasses.replace(suite, datasets=(first, second, again, third)))
        self.assertEqual(
            {(d.models[0].name, d.methods, d.profile) for d in canary.datasets},
            {("rnn", ("naive", "label"), "smoke"), ("wider", ("label",), "smoke")},
        )
        self.assertEqual(len(canary.datasets), 2)


if __name__ == "__main__":
    unittest.main()
