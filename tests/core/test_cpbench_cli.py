"""The CPBench command line: check, run, report and their exit codes."""

import contextlib
import importlib
import io
import json
import os
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from pyhealth.benchmarks import Result
from pyhealth.benchmarks.cpbench.cli import build_parser, main

DEMO = Path(__file__).resolve().parents[2] / "test-resources" / "core" / "mimic3demo"
RUNNER = "pyhealth.benchmarks.cpbench.protocol.runner.default_evaluate"
SECRET = "patient 555444 admitted 2149-05-05"

SUITE = textwrap.dedent(
    """
    name: cli-test
    seeds: [1, 2]
    alphas: [0.1]
    metrics: [accuracy]
    methods:
      - {name: naive, class: pyhealth.calib.predictionset.BaseConformal}
    datasets:
      - name: mimic3
        profile: smoke
        task: {class: pyhealth.tasks.MortalityPredictionMIMIC3}
        models:
          - {name: rnn, class: pyhealth.models.RNN}
    """
)


class FakeEvaluate:
    def __init__(self, fail_seeds=()):
        self.fail_seeds = set(fail_seeds)
        self.calls = 0

    def __call__(self, evaluation, cache_dir):
        self.calls += 1
        if evaluation.params["protocol"]["seed"] in self.fail_seeds:
            return Result("failed", {}, {"error_type": "RuntimeError", "error": SECRET})
        return Result("success", {"accuracy": 0.8}, {"class_labels": [0, 1]})


def cli(*arguments):
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(list(arguments))
    return code, out.getvalue(), err.getvalue()


class CliCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.suite = self.root / "suite.yaml"
        self.suite.write_text(SUITE)
        self.roots = self.root / "roots.yaml"
        self.roots.write_text(f"mimic3: {DEMO}\n")
        self.cache = self.root / "cache"
        self.out = self.root / "out"
        # main() sets environment variables; restore them after each test.
        patcher = mock.patch.dict(os.environ, {}, clear=False)
        patcher.start()
        self.addCleanup(patcher.stop)
        for name in [k for k in os.environ if k.startswith("CPBENCH_")]:
            os.environ.pop(name)

    def common(self):
        return ["--suite", str(self.suite), "--roots", str(self.roots)]


class TestListAndCheck(CliCase):
    def test_list_datasets_names_the_registry(self):
        code, out, _ = cli("list-datasets")
        self.assertEqual(code, 0)
        for name in ("mimic3", "mimic4", "eicu", "tuev", "tuab", "chestxray14", "ptbxl"):
            self.assertIn(name, out)

    def test_check_reports_roots_and_the_run_count(self):
        code, out, _ = cli("check", *self.common())
        self.assertEqual(code, 0, out)
        self.assertIn("ok", out)
        self.assertIn("2 runs in 1 cells", out)
        self.assertIn("mimic3 [smoke] MortalityPredictionMIMIC3: 2 runs", out)

    def test_check_fails_when_a_root_is_missing(self):
        bad = self.root / "bad.yaml"
        bad.write_text(f"mimic3: {self.root / 'nowhere'}\n")
        code, out, _ = cli("check", "--suite", str(self.suite), "--roots", str(bad))
        self.assertEqual(code, 1)
        self.assertIn("MISSING", out)

    def test_the_packaged_smoke_suite_is_found_by_name(self):
        both = self.root / "both.yaml"
        both.write_text(f"mimic4: {DEMO.parent / 'mimic4demo'}\n")
        code, out, _ = cli("check", "--suite", "smoke", "--roots", str(both))
        self.assertEqual(code, 0, out)
        self.assertIn("suite 'smoke': 2 runs in 2 cells", out)

    def test_an_unknown_suite_is_a_clean_error(self):
        with self.assertRaises(SystemExit) as caught:
            cli("check", "--suite", "no-such-suite")
        self.assertIn("no suite", str(caught.exception))


class TestRun(CliCase):
    def run_cli(self, *extra, fake=None):
        fake = fake or FakeEvaluate()
        with mock.patch(RUNNER, fake):
            code, out, err = cli(
                "run", *self.common(), "--out", str(self.out), "--cache", str(self.cache), *extra
            )
        return code, out, err, fake

    def records(self):
        return sorted((self.out / "runs").glob("*.json"))

    def test_run_writes_one_record_per_run_and_resumes(self):
        code, out, _, fake = self.run_cli()
        self.assertEqual(code, 0, out)
        self.assertEqual(fake.calls, 2)
        self.assertEqual(len(self.records()), 2)
        self.assertIn("2 ran (2 succeeded, 0 failed)", out)
        code, out, _, again = self.run_cli()
        self.assertEqual((code, again.calls), (0, 0))
        self.assertIn("2 already done", out)

    def test_run_needs_a_cache_directory(self):
        with mock.patch(RUNNER, FakeEvaluate()):
            code, _, err = cli("run", *self.common(), "--out", str(self.out))
        self.assertEqual(code, 1)
        self.assertIn("no cache directory", err)
        self.assertFalse(self.out.exists())

    def test_the_cache_can_come_from_the_environment(self):
        os.environ["CPBENCH_CACHE_DIR"] = str(self.cache)
        with mock.patch(RUNNER, FakeEvaluate()):
            code, out, _ = cli("run", *self.common(), "--out", str(self.out))
        self.assertEqual(code, 0, out)

    def test_shards_split_the_work_as_the_hash_assigns_it(self):
        from pyhealth.benchmarks.cpbench.protocol import expand, load_suite, shard_of
        from pyhealth.benchmarks.cpbench.protocol.manifest import portable_id

        runs = expand(load_suite(self.suite), roots={"mimic3": DEMO})
        expected = [
            sum(1 for run in runs if shard_of(portable_id(run.evaluation), 2) == index)
            for index in (0, 1)
        ]
        _, _, _, first = self.run_cli("--shard", "0/2")
        _, _, _, second = self.run_cli("--shard", "1/2")
        self.assertEqual((first.calls, second.calls), tuple(expected))
        self.assertEqual(len(self.records()), 2)

    def test_limit_stops_early(self):
        _, _, _, fake = self.run_cli("--limit", "1")
        self.assertEqual(fake.calls, 1)

    def test_a_failure_gives_exit_one_and_is_retried_only_on_request(self):
        code, out, _, _ = self.run_cli(fake=FakeEvaluate(fail_seeds={2}))
        self.assertEqual(code, 1)
        self.assertIn("1 failed", out)
        code, _, _, fake = self.run_cli()
        self.assertEqual((code, fake.calls), (0, 0))
        code, _, _, fake = self.run_cli("--retry-failed")
        self.assertEqual((code, fake.calls), (0, 1))

    def test_show_errors_prints_the_message_of_each_failure(self):
        code, out, _, _ = self.run_cli(fake=FakeEvaluate(fail_seeds={2}))
        self.assertNotIn("555444", out)
        code, out, _, _ = self.run_cli("--retry-failed", "--show-errors", fake=FakeEvaluate(fail_seeds={2}))
        self.assertEqual(code, 1)
        self.assertIn("555444", out)

    def test_a_bad_shard_is_a_clean_error(self):
        code, _, err, _ = self.run_cli("--shard", "9/2")
        self.assertEqual(code, 1)
        self.assertIn("shard", err)


class TestReport(CliCase):
    def run_all(self, **kwargs):
        with mock.patch(RUNNER, FakeEvaluate(**kwargs)):
            cli("run", *self.common(), "--out", str(self.out), "--cache", str(self.cache))

    def report(self, *extra):
        with mock.patch.dict(os.environ, {"CPBENCH_COMMIT": "abc123", "CPBENCH_DIRTY": "0"}):
            return cli("report", *self.common(), "--out", str(self.out), *extra)

    def test_report_writes_the_summary_and_manifest(self):
        self.run_all()
        code, out, _ = self.report()
        self.assertEqual(code, 0, out)
        self.assertIn("1 cells, 1 complete, 0 incomplete", out)
        for name in ("summary.json", "summary.csv", "manifest.json"):
            self.assertTrue((self.out / name).is_file(), name)
        rows = json.loads((self.out / "summary.json").read_text())
        self.assertAlmostEqual(rows[0]["metrics"]["accuracy"]["mean"], 0.8)

    def test_strict_report_fails_on_an_incomplete_cell_and_hides_the_error_text(self):
        self.run_all(fail_seeds={2})
        code, out, _ = self.report()
        self.assertEqual(code, 0)
        self.assertIn("1 incomplete", out)
        code, _, _ = self.report("--strict")
        self.assertEqual(code, 2)
        published = "".join((self.out / n).read_text() for n in ("summary.json", "summary.csv", "manifest.json"))
        self.assertNotIn("555444", published)
        self.assertIn("RuntimeError", published)

    def test_report_pools_other_directories(self):
        self.run_all(fail_seeds={1, 2})
        elsewhere = self.root / "other"
        with mock.patch(RUNNER, FakeEvaluate()):
            cli("run", *self.common(), "--out", str(elsewhere), "--cache", str(self.cache))
        code, out, _ = self.report("--also", str(elsewhere))
        self.assertEqual(code, 0)
        self.assertIn("1 complete", out)


class TestWiring(unittest.TestCase):
    def test_the_module_entry_point_imports(self):
        module = importlib.import_module("pyhealth.benchmarks.cpbench.__main__")
        self.assertTrue(callable(module.main))

    def test_every_command_is_registered(self):
        parser = build_parser()
        choices = next(a for a in parser._actions if a.dest == "command").choices
        self.assertEqual(set(choices), {"list-datasets", "list-methods", "check", "compat", "run", "report"})


class TestPoolingAndCompatData(CliCase):
    def test_strict_report_warns_and_fails_on_differing_versions(self):
        common = ("--suite", str(self.suite), "--roots", str(self.roots), "--out", str(self.out))
        with mock.patch(RUNNER, FakeEvaluate()):
            code, _, err = cli("run", *common, "--cache", str(self.cache))
        self.assertEqual(code, 0, err)
        code, out, _ = cli("report", *common, "--strict")
        self.assertEqual(code, 0, out)
        self.assertNotIn("warning", out)
        first = sorted((self.out / "runs").glob("*.json"))[0]
        record = json.loads(first.read_text())
        record["environment"]["pyhealth_commit"] = "another"
        first.write_text(json.dumps(record))
        code, out, _ = cli("report", *common, "--strict")
        self.assertEqual(code, 2, out)
        self.assertIn("2 code or library versions", out)

    def test_compat_takes_data(self):
        with mock.patch(RUNNER, FakeEvaluate()):
            code, out, err = cli(
                "compat", "--suite", str(self.suite), "--data", str(DEMO),
                "--cache", str(self.cache), "--out", str(self.out),
            )
        self.assertEqual(code, 0, err)
        self.assertEqual(os.environ["CPBENCH_ROOT_MIMIC3"], str(DEMO))


class TestCheckAndBadFiles(CliCase):
    def test_a_suite_that_is_not_yaml_is_a_message_not_a_traceback(self):
        self.suite.write_text("name: [unclosed\n")
        code, _, err = cli("check", "--suite", str(self.suite), "--roots", str(self.roots))
        self.assertEqual(code, 1)
        self.assertTrue(err.startswith("error:"), err)

    def test_check_counts_each_task_of_a_dataset_on_its_own(self):
        second = SUITE.split("datasets:")[1].replace("MortalityPredictionMIMIC3", "ReadmissionPredictionMIMIC3")
        self.suite.write_text(SUITE.rstrip() + "\n" + second.lstrip("\n"))
        code, out, err = cli("check", "--suite", str(self.suite), "--roots", str(self.roots))
        self.assertEqual(code, 0, out + err)
        for task in ("MortalityPredictionMIMIC3", "ReadmissionPredictionMIMIC3"):
            self.assertIn(f"mimic3 [smoke] {task}: 2 runs", out)


if __name__ == "__main__":
    unittest.main()
