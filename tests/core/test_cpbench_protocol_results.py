"""Aggregation across seeds and run manifests."""

import csv
import dataclasses
import json
import math
import os
import tempfile
import unittest
from collections import OrderedDict
from pathlib import Path
from unittest import mock

import numpy as np

import pyhealth
from examples.cpbench.synthetic_data import SyntheticDataset
from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks.cpbench import CPBench
from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.aggregate import (
    aggregate,
    flatten,
    write_csv,
    write_json,
)
from pyhealth.benchmarks.cpbench.protocol.manifest import (
    ManifestMismatch,
    build_manifest,
    code_version,
    compare_manifests,
    portable_id,
    require_comparable,
    suite_hash,
    write_manifest,
)

BLOCKS = {"synthetic": {"class": SyntheticDataset, "params": {"seed": 5, "mode": "multiclass"}}}
SEEDS = [1, 2, 3]
from pyhealth.benchmarks.cpbench.protocol import load_suite
from pyhealth.benchmarks.cpbench.protocol.manifest import MACHINE_PARAMETERS
from pyhealth.benchmarks.cpbench.registry import load_specs


def make_suite(seeds=SEEDS, alphas=(0.1,)):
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


def success(**metrics):
    return Result("success", metrics)


def failure(error_type="ValueError", error="boom"):
    return Result("failed", {}, {"error_type": error_type, "error": error})


class TestAggregate(unittest.TestCase):
    def setUp(self):
        self.runs = expand(make_suite(), dataset_blocks=BLOCKS)
        self.by_seed = {run.seed: run for run in self.runs}

    def results(self, per_seed):
        return {self.by_seed[seed].evaluation: result for seed, result in per_seed.items()}

    def test_mean_and_sample_standard_deviation(self):
        values = {1: 0.5, 2: 0.7, 3: 0.9}
        rows = aggregate(
            self.runs, self.results({s: success(accuracy=v) for s, v in values.items()})
        )
        self.assertEqual(len(rows), 1)
        summary = rows[0]["metrics"]["accuracy"]
        self.assertAlmostEqual(summary["mean"], 0.7)
        self.assertAlmostEqual(summary["std"], np.std(list(values.values()), ddof=1))
        self.assertEqual((summary["min"], summary["max"], summary["n"], summary["n_nan"]), (0.5, 0.9, 3, 0))
        self.assertTrue(rows[0]["complete"])
        self.assertEqual((rows[0]["n_expected"], rows[0]["n_success"]), (3, 3))

    def test_failed_runs_are_listed_and_make_the_cell_incomplete(self):
        rows = aggregate(
            self.runs,
            self.results({1: success(accuracy=0.5), 2: failure("RuntimeError"), 3: success(accuracy=0.7)}),
        )
        row = rows[0]
        self.assertFalse(row["complete"])
        self.assertEqual((row["n_success"], row["n_failed"], row["n_missing"]), (2, 1, 0))
        self.assertEqual(row["n_expected"], 3)
        self.assertEqual(row["failures"], [{"seed": 2, "error_type": "RuntimeError"}])
        self.assertAlmostEqual(row["metrics"]["accuracy"]["mean"], 0.6)

    def test_error_messages_never_reach_any_output(self):
        secret = "patient 123456 admitted 2152-03-04"
        results = self.results(
            {1: failure(error=secret), 2: success(accuracy=0.5), 3: success(accuracy=0.6)}
        )
        rows = aggregate(self.runs, results)
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = write_csv(rows, Path(tmp) / "t.csv")
            json_path = write_json(rows, Path(tmp) / "t.json")
            text = csv_path.read_text() + json_path.read_text() + json.dumps(rows, default=str)
        self.assertNotIn("123456", text)
        self.assertNotIn("patient", text)
        self.assertIn("ValueError", text)

    def test_runs_without_a_result_are_missing_not_dropped(self):
        rows = aggregate(self.runs, self.results({1: success(accuracy=0.5)}))
        row = rows[0]
        self.assertEqual((row["n_success"], row["n_missing"], row["complete"]), (1, 2, False))
        self.assertEqual(row["n_expected"], 3)
        self.assertEqual(row["missing_seeds"], [2, 3])
        self.assertTrue(math.isnan(row["metrics"]["accuracy"]["std"]))

    def test_nan_values_are_counted_and_excluded_from_the_mean(self):
        rows = aggregate(
            self.runs,
            self.results(
                {1: success(rate=0.2), 2: success(rate=float("nan")), 3: success(rate=0.4)}
            ),
        )
        summary = rows[0]["metrics"]["rate"]
        self.assertEqual(summary["n_nan"], 1)
        self.assertAlmostEqual(summary["mean"], 0.3)
        self.assertEqual(summary["n"], 3)

    def test_a_metric_that_is_nan_everywhere_stays_nan(self):
        rows = aggregate(
            self.runs, self.results({s: success(rate=float("nan")) for s in SEEDS})
        )
        summary = rows[0]["metrics"]["rate"]
        self.assertTrue(math.isnan(summary["mean"]))
        self.assertEqual(summary["n_nan"], 3)

    def test_array_metrics_are_summarised_elementwise(self):
        arrays = {1: [0.1, 0.5], 2: [0.3, 0.7], 3: [0.2, 0.6]}
        rows = aggregate(
            self.runs,
            self.results({s: success(per_class=np.array(a)) for s, a in arrays.items()}),
        )
        summary = rows[0]["metrics"]["per_class"]
        np.testing.assert_allclose(summary["mean"], [0.2, 0.6])
        np.testing.assert_allclose(summary["std"], [0.1, 0.1])

    def test_incompatible_or_non_numeric_metrics_are_flagged(self):
        rows = aggregate(
            self.runs,
            self.results(
                {1: success(v=np.zeros(2)), 2: success(v=np.zeros(3)), 3: success(v=np.zeros(2))}
            ),
        )
        self.assertIn("error", rows[0]["metrics"]["v"])
        rows = aggregate(self.runs, self.results({s: success(label="x") for s in SEEDS}))
        self.assertIn("error", rows[0]["metrics"]["label"])

    def test_a_single_run_has_no_standard_deviation(self):
        runs = expand(make_suite(seeds=[7]), dataset_blocks=BLOCKS)
        rows = aggregate(runs, {runs[0].evaluation: success(accuracy=0.5)})
        self.assertTrue(math.isnan(rows[0]["metrics"]["accuracy"]["std"]))
        self.assertTrue(rows[0]["complete"])

    def test_each_cell_gets_its_own_row_in_run_order(self):
        runs = expand(make_suite(seeds=[1, 2], alphas=[0.1, 0.2]), dataset_blocks=BLOCKS)
        results = {r.evaluation: success(accuracy=r.cell["alpha"]) for r in runs}
        rows = aggregate(runs, results)
        self.assertEqual([row["alpha"] for row in rows], [0.1, 0.2])
        self.assertEqual([row["metrics"]["accuracy"]["mean"] for row in rows], [0.1, 0.2])


class TestTables(unittest.TestCase):
    def setUp(self):
        self.runs = expand(make_suite(), dataset_blocks=BLOCKS)
        results = {
            r.evaluation: success(accuracy=0.5 + 0.1 * r.seed, v=np.zeros(2)) for r in self.runs
        }
        results[self.runs[1].evaluation] = failure()
        self.rows = aggregate(self.runs, results)

    def test_flatten_gives_scalar_columns_and_skips_arrays(self):
        (line,) = flatten(self.rows)
        self.assertIn("accuracy_mean", line)
        self.assertIn("accuracy_std", line)
        self.assertIn("accuracy_n_nan", line)
        self.assertNotIn("v_mean", line)
        self.assertEqual(line["failed_seeds"], "2")
        self.assertFalse(line["complete"])

    def test_csv_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_csv(self.rows, Path(tmp) / "out" / "t.csv")
            with open(path, newline="") as handle:
                (line,) = list(csv.DictReader(handle))
        self.assertEqual(line["dataset"], "synthetic")
        self.assertAlmostEqual(float(line["accuracy_mean"]), 0.7)

    def test_json_is_strict_with_nan_as_null(self):
        rows = aggregate(self.runs, {r.evaluation: success(rate=float("nan")) for r in self.runs})
        with tempfile.TemporaryDirectory() as tmp:
            path = write_json(rows, Path(tmp) / "t.json")
            text = path.read_text()
            loaded = json.loads(text)
        self.assertNotIn("NaN", text)
        self.assertIsNone(loaded[0]["metrics"]["rate"]["mean"])


class TestManifest(unittest.TestCase):
    def test_portable_id_ignores_where_the_data_lives(self):
        def evaluation(root, seed=1):
            return Evaluation(
                {
                    "dataset": {
                        "class": OrderedDict,
                        "params": {"root": root, "cache_dir": root + "/c", "num_workers": 4, "dev": True},
                    },
                    "seed": seed,
                }
            )

        self.assertEqual(portable_id(evaluation("/a")), portable_id(evaluation("/b")))
        self.assertNotEqual(evaluation("/a").id, evaluation("/b").id)
        self.assertNotEqual(portable_id(evaluation("/a", 1)), portable_id(evaluation("/a", 2)))

    def test_portable_id_still_separates_real_differences(self):
        def evaluation(**params):
            return Evaluation({"dataset": {"class": OrderedDict, "params": {"root": "/a", **params}}})

        self.assertNotEqual(portable_id(evaluation(dev=True)), portable_id(evaluation(dev=False)))

    def test_manifest_describes_the_run(self):
        suite = make_suite()
        runs = expand(suite, dataset_blocks=BLOCKS)
        results = {runs[0].evaluation: success(accuracy=0.5), runs[1].evaluation: failure()}
        manifest = build_manifest(suite, runs, results, extra={"job": "unit"})
        self.assertEqual(manifest["suite_hash"], suite_hash(suite))
        self.assertEqual(manifest["suite"]["name"], "unit")
        self.assertEqual(manifest["extra"], {"job": "unit"})
        self.assertEqual([r["status"] for r in manifest["runs"]], ["success", "failed", "missing"])
        self.assertEqual([r["seed"] for r in manifest["runs"]], SEEDS)
        self.assertEqual(
            {r["evaluation_id"] for r in manifest["runs"]}, {r.evaluation.id for r in runs}
        )
        for key in ("torch", "numpy", "python", "hardware", "created", "datasets"):
            self.assertIn(key, manifest)
        self.assertIn("gpu_classes", manifest["hardware"])
        self.assertNotIn("boom", json.dumps(manifest, default=str))

    def test_commit_can_be_supplied_when_there_is_no_git_checkout(self):
        with mock.patch.dict(os.environ, {"CPBENCH_COMMIT": "abc123", "CPBENCH_DIRTY": "0"}):
            self.assertEqual(
                code_version(),
                {"pyhealth_version": pyhealth.__version__, "pyhealth_commit": "abc123", "pyhealth_dirty": False},
            )
        with mock.patch.dict(os.environ, {"CPBENCH_COMMIT": "abc123", "CPBENCH_DIRTY": "1"}):
            self.assertTrue(code_version()["pyhealth_dirty"])

    def test_manifest_is_written_as_strict_json(self):
        suite = make_suite()
        runs = expand(suite, dataset_blocks=BLOCKS)
        manifest = build_manifest(suite, runs, {})
        with tempfile.TemporaryDirectory() as tmp:
            path = write_manifest(manifest, Path(tmp) / "m" / "manifest.json")
            loaded = json.loads(path.read_text())
        self.assertEqual(loaded["suite_hash"], manifest["suite_hash"])

    def test_comparability_requires_same_code_libraries_and_suite(self):
        base = {
            "pyhealth_commit": "a", "pyhealth_dirty": False, "torch": "2.14.1",
            "numpy": "2.5", "suite_hash": "s",
        }
        self.assertEqual(compare_manifests(base, dict(base)), [])
        for field, other in (
            ("pyhealth_commit", "b"), ("pyhealth_dirty", True), ("torch", "2.15"),
            ("pyhealth_version", "9.9.9"),
            ("numpy", "2.6"), ("suite_hash", "t"),
        ):
            with self.subTest(field=field):
                problems = compare_manifests(base, {**base, field: other})
                self.assertEqual(len(problems), 1)
                self.assertIn(field, problems[0])
                with self.assertRaises(ManifestMismatch):
                    require_comparable([base, {**base, field: other}])
        require_comparable([base, dict(base), dict(base)])

    def test_every_manifest_is_checked_not_only_the_second(self):
        base = {
            "pyhealth_commit": "a", "pyhealth_dirty": False, "torch": "2.14.1",
            "numpy": "2.5", "suite_hash": "s",
        }
        with self.assertRaisesRegex(ManifestMismatch, "manifest 2"):
            require_comparable([base, dict(base), {**base, "torch": "2.15"}])

    def test_different_gpu_classes_do_not_block_pooling_but_stay_recorded(self):
        base = {
            "pyhealth_commit": "a", "pyhealth_dirty": False, "torch": "2.14.1",
            "numpy": "2.5", "suite_hash": "s", "hardware": {"gpu_classes": ["RTX 2080 Ti"]},
        }
        other = {**base, "hardware": {"gpu_classes": ["RTX A6000"]}}
        self.assertEqual(compare_manifests(base, other), [])

    def test_a_changed_suite_changes_its_hash(self):
        self.assertNotEqual(suite_hash(make_suite(seeds=[1, 2])), suite_hash(make_suite(seeds=[1, 3])))
        self.assertEqual(suite_hash(make_suite()), suite_hash(make_suite()))


class TestEndToEnd(unittest.TestCase):
    def test_a_real_run_aggregates_and_matches_a_manual_mean(self):
        suite = make_suite(seeds=[1, 2, 3], alphas=[0.1, 0.2])
        runs = expand(suite, dataset_blocks=BLOCKS)
        results = CPBench().evaluate([run.evaluation for run in runs])
        rows = aggregate(runs, results)
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertTrue(row["complete"], row["failures"])
            members = [r for r in runs if r.cell_key == tuple(sorted(
                {k: row[k] for k in ("dataset", "profile", "task", "model", "method", "alpha")}.items()
            ))]
            manual = np.mean([float(results[m.evaluation].metrics["accuracy"]) for m in members])
            self.assertAlmostEqual(row["metrics"]["accuracy"]["mean"], manual)
        manifest = build_manifest(suite, runs, results)
        self.assertEqual({r["status"] for r in manifest["runs"]}, {"success"})


class TestPortableIdIgnoresEveryRegistryPath(unittest.TestCase):
    def test_every_path_the_registry_fills_in_is_machine_specific(self):
        for name, spec in load_specs().items():
            filled = {
                key
                for key, value in spec.init_kwargs.items()
                if isinstance(value, str) and "{cache_root}" in value
            }
            if not spec.pooled:
                filled.add(spec.root_kwarg)
            with self.subTest(dataset=name):
                self.assertLessEqual(filled, MACHINE_PARAMETERS)

    def test_moving_the_data_and_cache_keeps_the_id(self):
        suite = load_suite()
        entry = dataclasses.replace(suite.datasets[0], name="msd_heart")
        suite = dataclasses.replace(suite, datasets=(entry,))
        with tempfile.TemporaryDirectory() as here_dir, tempfile.TemporaryDirectory() as there_dir:
            for directory in (here_dir, there_dir):
                (Path(directory) / "dataset.json").write_text("{}")  # the registry's marker
            here = expand(suite, roots={"msd_heart": here_dir}, cache_root=Path(here_dir) / "cache")
            there = expand(suite, roots={"msd_heart": there_dir}, cache_root=Path(there_dir) / "cache")
        self.assertIn("metadata_dir", here[0].evaluation.params["dataset"]["params"])
        self.assertNotEqual(here[0].evaluation.id, there[0].evaluation.id)
        self.assertEqual(portable_id(here[0].evaluation), portable_id(there[0].evaluation))


class TestCoverageNeedsBothSizes(unittest.TestCase):
    def test_one_recorded_size_gives_no_coverage_columns(self):
        runs = expand(load_suite(), dataset_blocks={"mimic4": {"class": dict, "params": {}}})[:1]
        results = {
            runs[0].evaluation: Result("success", {"miscoverage_overall_ps": 0.1}, {"n_calibration": 9})
        }
        self.assertNotIn("meets_target", aggregate(runs, results)[0])


if __name__ == "__main__":
    unittest.main()
