"""Calibration and prediction times of CPBench runs."""

import json
import tempfile
import time
import unittest
from pathlib import Path

from pyhealth.benchmarks.cpbench.protocol import expand, parse_suite
from pyhealth.benchmarks.cpbench.protocol.runner import (
    load_records,
    portable_id,
    run_suite,
    write_report,
)
from pyhealth.benchmarks.cpbench.protocol.timing import TIMING_KEYS, method_timing
from tests.core.cpbench_protocol_utils import BLOCKS, document


class Parent:
    def forward(self, wait=0.0):
        time.sleep(wait)
        return "predicted"

    def __call__(self, wait=0.0):
        return self.forward(wait)


class Method(Parent):
    def fit(self):
        time.sleep(0.03)

    def calibrate(self):
        time.sleep(0.03)
        return self(0.05)  # prediction used during calibration


class TestTiming(unittest.TestCase):
    def test_phases_are_separated_and_nested_calls_count_once(self):
        method = Method()
        with method_timing(Method) as seconds:
            method.fit()
            self.assertEqual(method.calibrate(), "predicted")
        self.assertGreaterEqual(seconds["calibration_seconds"], 0.11)
        self.assertEqual(seconds["prediction_seconds"], 0.0)
        with method_timing(Method) as seconds:
            method(0.02)
            method(0.02)
        self.assertGreaterEqual(seconds["prediction_seconds"], 0.04)
        self.assertEqual(seconds["calibration_seconds"], 0.0)

    def test_the_class_is_restored_even_after_an_error(self):
        own, inherited = Method.__dict__["calibrate"], Parent.__dict__["forward"]
        with self.assertRaises(KeyError):
            with method_timing(Method):
                self.assertIsNot(Method.__dict__["calibrate"], own)
                raise KeyError
        self.assertIs(Method.__dict__["calibrate"], own)
        self.assertNotIn("forward", Method.__dict__)
        self.assertIs(Method.forward, inherited)

    def test_a_failing_call_is_still_counted(self):
        class Fails:
            def calibrate(self):
                time.sleep(0.02)
                raise ValueError("no")

        with method_timing(Fails) as seconds:
            with self.assertRaises(ValueError):
                Fails().calibrate()
            with self.assertRaises(ValueError):
                Fails().calibrate()
        self.assertGreaterEqual(seconds["calibration_seconds"], 0.04)


class TestRuns(unittest.TestCase):
    def test_records_and_report_rows_carry_the_times(self):
        spec = parse_suite(document(
            alphas=[0.2, 0.3],
            methods=[{"name": "naive", "class": "pyhealth.calib.predictionset.BaseConformal"}],
        ))
        runs = expand(spec, dataset_blocks=BLOCKS)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            counts = run_suite(runs, out / "r", cache_dir=out / "cache", log=lambda line: None)
            self.assertEqual(counts["succeeded"], 4)
            records = load_records(out / "r")
            for record in records.values():
                self.assertEqual(sorted(record["timing"]), sorted(TIMING_KEYS))
                self.assertTrue(all(value > 0 for value in record["timing"].values()))
                self.assertNotIn("calibration_seconds", record["metadata"])
            # a distinct time per run shows which runs each row averages
            for number, portable in enumerate(sorted(records)):
                path = out / "r" / "runs" / f"{portable}.json"
                record = json.loads(path.read_text())
                record["timing"] = {"calibration_seconds": 10.0**number, "prediction_seconds": 1.0}
                path.write_text(json.dumps(record))
            paths = write_report(spec, runs, out / "r")
            rows = json.loads(paths["json"].read_text())
        rows = rows["rows"] if isinstance(rows, dict) else rows
        self.assertEqual(len(rows), 2)
        order = sorted(records)
        for row in rows:
            members = [r for r in runs if r.cell["alpha"] == row["alpha"]]
            expected = [10.0 ** order.index(portable_id(r.evaluation)) for r in members]
            self.assertAlmostEqual(row["calibration_seconds"], sum(expected) / 2)
            self.assertEqual(row["prediction_seconds"], 1.0)


if __name__ == "__main__":
    unittest.main()
