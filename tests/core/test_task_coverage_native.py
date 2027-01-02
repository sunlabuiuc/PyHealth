# Zhaojie Chai (ZhaojieC)
"""Task windows, paired counts and independent two-seed checks."""

import json
import unittest
from math import sqrt
from unittest.mock import patch

import polars as pl

from examples.task_coverage_native import TASK, fixtures, moments, sweep, task_view
from pyhealth.data import Patient
from pyhealth.tasks import EHRFoundationModelTask


class TestTaskView(unittest.TestCase):
    def test_windows(self):
        patients, config = fixtures()
        task, view = task_view(patients, config)
        self.assertEqual(task, "BenchmarkEHRShot/guo_icu/fm_events")
        rows = view["windows"]
        self.assertEqual([len(r["events"]) for r in rows], [2, 4, 1, 1, 1, 0, 1])
        self.assertEqual(rows[0]["events"], rows[1]["events"][:2])
        for row in rows:
            self.assertEqual(set(row), {"patient", "events", "cutoff"})
            for stamp, code, _, _ in row["events"]:
                self.assertLessEqual(stamp, row["cutoff"])
                self.assertNotEqual(code, "future-only")
        self.assertEqual(rows[1]["events"][-1][0], rows[1]["cutoff"])
        # Task membership and times remain fixed when dummy outputs change.
        changed = [
            Patient(
                p.patient_id,
                p.data_source.with_columns(pl.lit("1").alias(f"{TASK}/value")),
            )
            for p in patients
        ]
        self.assertEqual(task_view(changed, config), (task, view))

    def test_paired_summary(self):
        patients, config = fixtures()
        result = sweep(patients, config, [1, 2], [0.5, 1])
        self.assertEqual(result, sweep(patients[::-1], config, [1, 2], [0.5, 1]))
        self.assertEqual(len(result["across_seeds"]), 18)
        for model, hits, partial in [("CLMBR", 5, 1), ("HFEHR", 6, 0)]:
            first = result["runs"][0]["partitions"]["train"][model]
            self.assertEqual((first["events"], first["mapped_events"]), (7, hits))
            self.assertEqual(first["distinct_coverage"], 2 / 3)
            self.assertEqual(first["partially_mapped_codes"], partial)
            audit = first["unit_audit"]
            self.assertEqual(audit["failed_events"]["missing"], 1)
            self.assertEqual(audit["comparable_event_coverage"], 5 / 7)
            for cell in result["across_seeds"]:
                rate = cell["rates"]["event_coverage"]
                if (
                    cell["partition"] == "validation"
                    or cell["tokenizer"] == "text_only"
                ):
                    self.assertEqual(
                        rate,
                        {"defined": 0, "mean": None, "std": None, "sample_sd": None},
                    )
                elif cell["partition"] == "train" and cell["tokenizer"] == model:
                    if cell["fraction"] == 0.5:
                        self.assertAlmostEqual(rate["mean"], (hits / 7 + 1 / 2) / 2)
                        self.assertAlmostEqual(
                            rate["sample_sd"], (hits / 7 - 1 / 2) / sqrt(2)
                        )
                    else:
                        self.assertEqual(rate["sample_sd"], 0)
                        self.assertEqual(rate["mean"], (hits + 1) / 9)
        text = json.dumps(result, allow_nan=False)
        for sentinel in [
            "sentinel-",
            "example/",
            "future-only",
            "patient_id",
            "label",
            "embedding",
        ]:
            self.assertNotIn(sentinel, text)

    def test_reject_ambiguous_windows(self):
        patients, config = fixtures()
        p = patients[0]
        frame = p.data_source
        for broken in [
            frame.with_columns(pl.lit("test").alias("splits/split")),
            frame.with_columns(pl.lit("other").alias("patient_id")),
            frame.with_columns(
                pl.when(pl.col("event_type") == TASK)
                .then(None)
                .otherwise(pl.col("timestamp"))
                .alias("timestamp")
            ),
            pl.concat([frame, frame.filter(pl.col("event_type") == TASK)]),
        ]:
            with self.assertRaises(ValueError):
                task_view([Patient(p.patient_id, broken), *patients[1:]], config)
        for subset in [patients[:-1], patients + [p]]:
            with self.assertRaises(ValueError):
                task_view(subset, config)
        with (
            patch.object(EHRFoundationModelTask, "__call__", return_value=[]),
            self.assertRaises(ValueError),
        ):
            task_view(patients, config)

    def test_summary_guards(self):
        self.assertEqual(
            moments([0.5, None]),
            {"defined": 1, "mean": None, "std": None, "sample_sd": None},
        )
        self.assertEqual(moments([0.5])["std"], 0)
        self.assertEqual(moments([0.25, 0.75])["std"], 0.25)
        self.assertIsNone(moments([0.5])["sample_sd"])
        for seeds, fractions in [
            ([1, 1], [1]),
            ([1], [0.5, 0.5]),
            ([], [1]),
            ([1], []),
        ]:
            with self.assertRaises(ValueError):
                sweep(*fixtures(), seeds, fractions)
