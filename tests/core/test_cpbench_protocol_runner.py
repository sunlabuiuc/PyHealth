"""The resumable, shardable runner and its records."""

import dataclasses
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from examples.cpbench.synthetic_data import SyntheticDataset
from pyhealth.benchmarks import Result
from pyhealth.benchmarks.cpbench.protocol import expand, load_suite, parse_suite
from pyhealth.benchmarks.cpbench.protocol.manifest import portable_id
from pyhealth.benchmarks.cpbench.protocol.runner import (
    load_records,
    load_results,
    make_record,
    parse_shard,
    read_record,
    record_path,
    run_suite,
    shard_of,
    write_report,
)

BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {"seed": 5, "mode": "multiclass"}}}
SECRET = "patient 987654 admitted 2150-01-01"


def make_suite(seeds=(1, 2, 3), alphas=(0.1, 0.2)):
    return parse_suite(
        {
            "name": "unit",
            "seeds": list(seeds),
            "alphas": list(alphas),
            "metrics": ["accuracy"],
            "split": {"ratios": [0.4, 0.4, 0.2]},
            "methods": [{"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"}],
            "datasets": [
                {
                    "name": "synthetic",
                    "task": {
                        "class": "examples.cpbench.synthetic_data.SyntheticTask",
                        "params": {"mode": "multiclass"},
                    },
                    "models": [
                        {
                            "name": "mlp",
                            "class": "pyhealth.models.MLP",
                            "params": {"embedding_dim": 4, "hidden_dim": 4},
                            "training": {"epochs": 1},
                        }
                    ],
                }
            ],
        }
    )


class FakeEvaluate:
    """Stands in for CPBench: records calls, succeeds with a seed-dependent metric."""

    def __init__(self, fail_seeds=()):
        self.calls = []
        self.fail_seeds = set(fail_seeds)

    def __call__(self, evaluation, cache_dir):
        seed = evaluation.params["protocol"]["seed"]
        self.calls.append(evaluation.id)
        if seed in self.fail_seeds:
            return Result("failed", {}, {"error_type": "RuntimeError", "error": SECRET})
        return Result("success", {"accuracy": 0.5 + 0.1 * seed}, {"class_labels": [0, 1, 2]})


class TestShards(unittest.TestCase):
    def test_parse_shard(self):
        self.assertEqual(parse_shard("0/1"), (0, 1))
        self.assertEqual(parse_shard("3/8"), (3, 8))
        for bad in ("8/8", "-1/4", "a/b", "3", "1/0", "1/2/3"):
            with self.subTest(text=bad):
                with self.assertRaises(ValueError):
                    parse_shard(bad)

    def test_shards_partition_the_runs_and_are_stable(self):
        runs = expand(make_suite(), dataset_blocks=BLOCKS)
        ids = [portable_id(r.evaluation) for r in runs]
        for count in (1, 2, 3, 5):
            owners = [shard_of(pid, count) for pid in ids]
            self.assertTrue(all(0 <= o < count for o in owners))
            self.assertEqual(owners, [shard_of(pid, count) for pid in ids])
        self.assertGreater(len({shard_of(pid, 4) for pid in ids}), 1)

    def test_shard_assignment_does_not_depend_on_the_data_location(self):
        demo = Path(__file__).resolve().parents[2] / "test-resources" / "core" / "mimic3demo"
        suite = parse_suite(
            {
                "name": "location",
                "seeds": [1, 2],
                "alphas": [0.1],
                "metrics": ["accuracy"],
                "methods": [{"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"}],
                "datasets": [
                    {
                        "name": "mimic3",
                        "profile": "smoke",
                        "task": {"class": "pyhealth.tasks.MortalityPredictionMIMIC3"},
                        "models": [{"name": "rnn", "class": "pyhealth.models.RNN"}],
                    }
                ],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            moved = Path(tmp) / "elsewhere" / "mimic3demo"
            shutil.copytree(demo, moved)
            here = expand(suite, roots={"mimic3": demo})
            there = expand(suite, roots={"mimic3": moved})
        self.assertNotEqual(
            [r.evaluation.id for r in here], [r.evaluation.id for r in there]
        )
        ids_here = [portable_id(r.evaluation) for r in here]
        ids_there = [portable_id(r.evaluation) for r in there]
        self.assertEqual(ids_here, ids_there)
        self.assertEqual(
            [shard_of(i, 4) for i in ids_here], [shard_of(i, 4) for i in ids_there]
        )


class TestRun(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        self.runs = expand(make_suite(), dataset_blocks=BLOCKS)  # 6 runs

    def test_every_run_gets_a_record(self):
        fake = FakeEvaluate()
        counts = run_suite(self.runs, self.out, evaluate=fake, log=lambda *_: None)
        self.assertEqual(counts, {"selected": 6, "skipped": 0, "ran": 6, "succeeded": 6, "failed": 0})
        self.assertEqual(len(fake.calls), 6)
        self.assertEqual(len(load_records(self.out)), 6)
        for run in self.runs:
            record = read_record(record_path(self.out, portable_id(run.evaluation)))
            self.assertEqual(record["status"], "success")
            self.assertEqual(record["seed"], run.seed)
            self.assertEqual(record["evaluation_id"], run.evaluation.id)
            self.assertIn("gpu", record)

    def test_a_second_pass_skips_finished_runs(self):
        run_suite(self.runs, self.out, evaluate=FakeEvaluate(), log=lambda *_: None)
        fake = FakeEvaluate()
        counts = run_suite(self.runs, self.out, evaluate=fake, log=lambda *_: None)
        self.assertEqual((counts["skipped"], counts["ran"]), (6, 0))
        self.assertEqual(fake.calls, [])

    def test_an_interrupted_pass_resumes_where_it_stopped(self):
        run_suite(self.runs, self.out, limit=2, evaluate=FakeEvaluate(), log=lambda *_: None)
        self.assertEqual(len(load_records(self.out)), 2)
        fake = FakeEvaluate()
        counts = run_suite(self.runs, self.out, evaluate=fake, log=lambda *_: None)
        self.assertEqual((counts["skipped"], counts["ran"]), (2, 4))
        self.assertEqual(len(load_records(self.out)), 6)

    def test_failures_are_recorded_and_retried_only_on_request(self):
        run_suite(self.runs, self.out, evaluate=FakeEvaluate(fail_seeds={2}), log=lambda *_: None)
        statuses = sorted(r["status"] for r in load_records(self.out).values())
        self.assertEqual(statuses.count("failed"), 2)
        fake = FakeEvaluate()
        run_suite(self.runs, self.out, evaluate=fake, log=lambda *_: None)
        self.assertEqual(fake.calls, [], "failed runs must not be retried by default")
        counts = run_suite(self.runs, self.out, retry_failed=True, evaluate=fake, log=lambda *_: None)
        self.assertEqual((counts["ran"], counts["succeeded"]), (2, 2))
        self.assertTrue(all(r["status"] == "success" for r in load_records(self.out).values()))

    def test_error_text_stays_in_the_private_section(self):
        run_suite(self.runs, self.out, evaluate=FakeEvaluate(fail_seeds={1}), log=lambda *_: None)
        failed = [r for r in load_records(self.out).values() if r["status"] == "failed"]
        self.assertEqual(len(failed), 2)
        for record in failed:
            self.assertEqual(record["private"]["error"], SECRET)
            self.assertEqual(record["metadata"]["error_type"], "RuntimeError")
            self.assertNotIn(SECRET, json.dumps(record["metadata"]))
            self.assertNotIn(SECRET, json.dumps(record["metrics"]))

    def test_shards_cover_the_grid_exactly_once(self):
        fakes = [FakeEvaluate() for _ in range(3)]
        for index, fake in enumerate(fakes):
            run_suite(self.runs, self.out, shard=(index, 3), evaluate=fake, log=lambda *_: None)
        called = [c for fake in fakes for c in fake.calls]
        self.assertEqual(len(called), 6)
        self.assertEqual(len(set(called)), 6)
        self.assertEqual(len(load_records(self.out)), 6)

    def test_limit_counts_runs_not_skips(self):
        run_suite(self.runs, self.out, limit=1, evaluate=FakeEvaluate(), log=lambda *_: None)
        counts = run_suite(self.runs, self.out, limit=2, evaluate=FakeEvaluate(), log=lambda *_: None)
        self.assertEqual((counts["skipped"], counts["ran"]), (1, 2))

    def test_a_half_written_record_is_ignored_and_rerun(self):
        run = self.runs[0]
        path = record_path(self.out, portable_id(run.evaluation))
        path.parent.mkdir(parents=True)
        path.write_text('{"status": "succ')
        self.assertIsNone(read_record(path))
        fake = FakeEvaluate()
        run_suite([run], self.out, evaluate=fake, log=lambda *_: None)
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(read_record(path)["status"], "success")

    def test_invalid_shard_count_is_rejected(self):
        with self.assertRaises(ValueError):
            run_suite(self.runs, self.out, shard=(0, 0), evaluate=FakeEvaluate())

    def test_invalid_shard_count_is_rejected_even_with_nothing_to_run(self):
        with self.assertRaises(ValueError):
            run_suite([], self.out, shard=(0, 0), evaluate=FakeEvaluate())


class TestPoolingAndReport(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.suite = make_suite()
        self.runs = expand(self.suite, dataset_blocks=BLOCKS)

    def test_results_are_matched_by_portable_id_across_directories(self):
        first, second = self.root / "serv1", self.root / "serv2"
        run_suite(self.runs, first, shard=(0, 2), evaluate=FakeEvaluate(), log=lambda *_: None)
        run_suite(self.runs, second, shard=(1, 2), evaluate=FakeEvaluate(), log=lambda *_: None)
        results, records = load_results(self.runs, first, second)
        self.assertEqual(len(results), 6)
        self.assertEqual(len(records), 6)

    def test_a_success_in_any_directory_beats_a_failure(self):
        first, second = self.root / "a", self.root / "b"
        run_suite(self.runs, first, evaluate=FakeEvaluate(fail_seeds={1, 2, 3}), log=lambda *_: None)
        run_suite(self.runs, second, evaluate=FakeEvaluate(), log=lambda *_: None)
        results, _ = load_results(self.runs, first, second)
        self.assertTrue(all(r.status == "success" for r in results.values()))
        results, _ = load_results(self.runs, first)
        self.assertTrue(all(r.status == "failed" for r in results.values()))

    def test_the_report_summarises_every_cell_and_never_publishes_errors(self):
        run_suite(self.runs, self.root, evaluate=FakeEvaluate(fail_seeds={3}), log=lambda *_: None)
        with mock.patch.dict("os.environ", {"CPBENCH_COMMIT": "abc", "CPBENCH_DIRTY": "0"}):
            paths = write_report(self.suite, self.runs, self.root)
        rows = json.loads(paths["json"].read_text())
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertFalse(row["complete"])
            self.assertEqual((row["n_success"], row["n_failed"]), (2, 1))
            self.assertAlmostEqual(row["metrics"]["accuracy"]["mean"], 0.65)
            self.assertEqual(row["failures"], [{"seed": 3, "error_type": "RuntimeError"}])
        published = paths["json"].read_text() + paths["csv"].read_text() + paths["manifest"].read_text()
        self.assertNotIn("987654", published)
        manifest = json.loads(paths["manifest"].read_text())
        self.assertEqual(manifest["pyhealth_commit"], "abc")
        self.assertEqual(sorted(r["status"] for r in manifest["runs"]).count("failed"), 2)

    def test_mixed_hardware_within_a_cell_is_flagged(self):
        run_suite(self.runs, self.root, evaluate=FakeEvaluate(), log=lambda *_: None)
        record = next(iter(load_records(self.root).values()))
        path = record_path(self.root, record["portable_id"])
        record["gpu"] = "NVIDIA RTX A6000"
        path.write_text(json.dumps(record))
        with mock.patch.dict("os.environ", {"CPBENCH_COMMIT": "abc"}):
            rows = json.loads(write_report(self.suite, self.runs, self.root)["json"].read_text())
        flags = {row["alpha"]: row["mixed_hardware"] for row in rows}
        self.assertEqual(sorted(flags.values()), [False, True])
        mixed = next(row for row in rows if row["mixed_hardware"])
        self.assertEqual(len(mixed["gpu_classes"]), 2)

    def test_hardware_is_found_for_cells_with_further_fields(self):
        # re-draw suites add calibrate_on (or a budget) to what names a cell
        runs = [
            dataclasses.replace(run, cell={**run.cell, "calibrate_on": "pool"}) for run in self.runs
        ]
        run_suite(runs, self.root, evaluate=FakeEvaluate(), log=lambda *_: None)
        record = next(iter(load_records(self.root).values()))
        record["gpu"] = "NVIDIA RTX A6000"
        record_path(self.root, record["portable_id"]).write_text(json.dumps(record))
        with mock.patch.dict("os.environ", {"CPBENCH_COMMIT": "abc"}):
            rows = json.loads(write_report(self.suite, runs, self.root)["json"].read_text())
        self.assertTrue(all(row["gpu_classes"] for row in rows), [row["gpu_classes"] for row in rows])
        self.assertEqual(sorted(row["mixed_hardware"] for row in rows), [False, True])


class TestRecordFormat(unittest.TestCase):
    def test_record_is_strict_json_with_nan_as_null(self):
        run = expand(make_suite(seeds=[1], alphas=[0.1]), dataset_blocks=BLOCKS)[0]
        record = make_record(run, Result("success", {"rate": float("nan"), "ok": 0.5}), 1.23456)
        text = json.dumps(record, allow_nan=False)
        self.assertIsNone(json.loads(text)["metrics"]["rate"])
        self.assertEqual(record["seconds"], 1.235)
        self.assertEqual(record["portable_id"], portable_id(run.evaluation))


class TestEndToEnd(unittest.TestCase):
    def test_a_real_cpbench_run_is_recorded_and_reported(self):
        suite = make_suite(seeds=(1, 2), alphas=(0.1,))
        runs = expand(suite, dataset_blocks=BLOCKS)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            counts = run_suite(runs, out, log=lambda *_: None)
            self.assertEqual(counts["succeeded"], 2, counts)
            again = run_suite(runs, out, log=lambda *_: None)
            self.assertEqual((again["skipped"], again["ran"]), (2, 0))
            with mock.patch.dict("os.environ", {"CPBENCH_COMMIT": "abc"}):
                rows = json.loads(write_report(suite, runs, out)["json"].read_text())
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]["complete"])
        self.assertEqual(rows[0]["gpu_classes"], ["cpu"])


class TestRecordedDeviceAndVersions(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def run_once(self, device, commit, out):
        suite = dataclasses.replace(make_suite(seeds=(1, 2), alphas=(0.1,)), device=device)
        runs = expand(suite, dataset_blocks=BLOCKS)
        with mock.patch.dict("os.environ", {"CPBENCH_COMMIT": commit, "CPBENCH_DIRTY": "0"}):
            run_suite(runs, out, evaluate=FakeEvaluate(), log=lambda line: None)
        return suite, runs

    def test_a_cpu_run_on_a_gpu_machine_is_labelled_cpu(self):
        with mock.patch("torch.cuda.is_available", return_value=True), mock.patch(
            "torch.cuda.get_device_name", return_value="Fake GPU"
        ):
            self.run_once("cpu", "aaa", self.out / "cpu")
            self.run_once("cuda", "aaa", self.out / "gpu")
        self.assertEqual({r["gpu"] for r in load_records(self.out / "cpu").values()}, {"cpu"})
        self.assertEqual({r["gpu"] for r in load_records(self.out / "gpu").values()}, {"Fake GPU"})

    def test_pooled_records_of_different_code_are_flagged(self):
        suite, runs = self.run_once("cpu", "aaa", self.out / "one")
        records = load_records(self.out / "one")
        self.assertEqual({r["environment"]["pyhealth_commit"] for r in records.values()}, {"aaa"})
        paths = write_report(suite, runs, self.out / "one")
        row = json.loads(paths["json"].read_text())[0]
        self.assertFalse(row["mixed_code"])
        self.assertEqual(len(json.loads(paths["manifest"].read_text())["record_versions"]), 1)

        # the second seed again, on other code, pooled from another directory
        (self.out / "two" / "runs").mkdir(parents=True)
        path = record_path(self.out / "one", portable_id(runs[1].evaluation))
        record = json.loads(path.read_text())
        record["environment"]["pyhealth_commit"] = "bbb"
        record_path(self.out / "two", record["portable_id"]).write_text(json.dumps(record))
        path.unlink()
        paths = write_report(suite, runs, self.out / "one", self.out / "two")
        row = json.loads(paths["json"].read_text())[0]
        self.assertTrue(row["mixed_code"])
        self.assertEqual(len(row["code_versions"]), 2)
        self.assertEqual(len(json.loads(paths["manifest"].read_text())["record_versions"]), 2)

    def test_two_releases_without_a_checkout_are_told_apart(self):
        with mock.patch("pyhealth.__version__", "1.0.0"):
            suite, runs = self.run_once("cpu", "aaa", self.out / "one")
        path = record_path(self.out / "one", portable_id(runs[1].evaluation))
        record = json.loads(path.read_text())
        self.assertEqual(record["environment"]["pyhealth_version"], "1.0.0")
        record["environment"]["pyhealth_version"] = "1.1.0"
        path.write_text(json.dumps(record))
        row = json.loads(write_report(suite, runs, self.out / "one")["json"].read_text())[0]
        self.assertTrue(row["mixed_code"])


class TestOneBadRunDoesNotStopTheSuite(unittest.TestCase):
    def test_a_method_without_an_adapter_is_a_failed_run(self):
        suite = make_suite(seeds=(1,), alphas=(0.1,))
        unadapted = dataclasses.replace(
            suite.methods[0],
            name="unadapted",
            cls="tests.core.cpbench_protocol_utils.MethodWithoutAdapter",
        )
        suite = dataclasses.replace(suite, methods=(unadapted, suite.methods[0]))
        runs = expand(suite, dataset_blocks=BLOCKS)
        with tempfile.TemporaryDirectory() as directory:
            counts = run_suite(runs, directory, log=lambda line: None)
            records = list(load_records(directory).values())
        self.assertEqual((counts["ran"], counts["succeeded"], counts["failed"]), (2, 1, 1))
        failed = next(r for r in records if r["status"] == "failed")
        self.assertEqual(failed["cell"]["method"], "unadapted")
        self.assertEqual(failed["metadata"]["error_type"], "ValueError")
        self.assertIn("No CPBench adapter", failed["private"]["error"])

    def test_a_result_that_cannot_be_saved_is_a_failed_run(self):
        def evaluate(evaluation, cache_dir):
            return Result("success", {"accuracy": 1.0}, {"odd": {1: "a key that is not a string"}})

        runs = expand(make_suite(seeds=(1, 2), alphas=(0.1,)), dataset_blocks=BLOCKS)
        with tempfile.TemporaryDirectory() as directory:
            counts = run_suite(runs, directory, evaluate=evaluate, log=lambda line: None)
        self.assertEqual((counts["ran"], counts["failed"]), (len(runs), len(runs)))


class TestPackagedSmokeSuite(unittest.TestCase):
    def test_it_loads_expands_and_runs(self):
        suite = load_suite()
        runs = expand(suite, dataset_blocks={"mimic4": BLOCKS["synthetic"]})
        with tempfile.TemporaryDirectory() as directory:
            counts = run_suite(runs, directory, evaluate=FakeEvaluate(), log=lambda line: None)
        self.assertEqual(counts["succeeded"], len(runs))
        self.assertEqual({run.cell["method"] for run in runs}, {"naive", "label"})

    def test_it_succeeds_on_the_demo_data(self):
        """Run for real: a stand-in evaluator cannot tell that a task is unsupported."""
        demo = Path(__file__).resolve().parents[2] / "test-resources" / "core" / "mimic4demo"
        runs = expand(load_suite(), roots={"mimic4": demo})
        with tempfile.TemporaryDirectory() as directory:
            counts = run_suite(
                runs, Path(directory) / "out", cache_dir=Path(directory) / "cache", log=lambda line: None
            )
            errors = [r["private"]["error"] for r in load_records(Path(directory) / "out").values()]
        self.assertEqual(counts["succeeded"], len(runs), errors)


if __name__ == "__main__":
    unittest.main()
