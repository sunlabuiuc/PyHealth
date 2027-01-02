"""Tests for the Delphi MIMIC-IV example. Made-up data and the bundled demo rows."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

from examples.delphi_mimic4_disease_auc import (
    WarmupCosineAdamW,
    disease_auc,
    full_histories,
    main,
    parse_args,
    prediction_points,
)
from pyhealth.datasets import create_sample_dataset

DEMO = Path(__file__).parents[2] / "test-resources" / "core" / "mimic4demo"
YEAR = 365.25


def _samples():
    """One woman with visits at 50 (A, B) and 51 (C, D), one man with one visit."""
    histories = {
        "p1": [
            ("Female", 0.0),
            ("A", 50 * YEAR),
            ("B", 50 * YEAR),
            ("C", 51 * YEAR),
            ("D", 51 * YEAR + 0.05),
        ],
        "p2": [("Male", 0.0), ("A", 60 * YEAR)],
    }
    rows = []
    for patient, events in histories.items():
        for end in range(1, len(events)):
            rows.append(
                {
                    "patient_id": patient,
                    "codes": [code for code, _ in events[:end]],
                    "ages": [age for _, age in events[:end]],
                    "next_code": events[end][0],
                    "time_to_next": events[end][1] - events[end - 1][1],
                }
            )
    return create_sample_dataset(
        rows,
        {"codes": "sequence", "ages": "tensor"},
        {"next_code": "multiclass", "time_to_next": "tensor"},
    )


class TestDelphiMimic4Example(unittest.TestCase):
    def test_learning_rate_schedule(self):
        weight = torch.nn.Parameter(torch.zeros(1))
        optimizer = WarmupCosineAdamW(
            [weight], lr=1.0, min_lr=0.1, warmup_steps=2, total_steps=6
        )
        rates = []
        for _ in range(8):
            weight.grad = torch.ones(1)
            optimizer.step()
            rates.append(optimizer.param_groups[0]["lr"])
        np.testing.assert_allclose(
            rates, [0.0, 0.5, 1.0, 0.868198, 0.55, 0.231802, 0.1, 0.1], atol=1e-6
        )

    def test_steps_must_be_a_multiple_of_eval_every(self):
        self.assertEqual(parse_args(["--root", "x"]).steps, 200_000)
        for steps in ("500", "1500"):
            with (
                self.subTest(steps=steps),
                contextlib.redirect_stderr(io.StringIO()) as error,
            ):
                with self.assertRaises(SystemExit):
                    parse_args(["--root", "x", "--steps", steps])
                self.assertIn("multiple of --eval-every", error.getvalue())

    def test_points_group_the_codes_of_a_visit(self):
        samples = _samples()
        self.assertEqual(
            full_histories(samples).patient_to_index, {"p1": [0], "p2": [1]}
        )
        self.assertEqual(len(full_histories(samples)[0]["codes"]), 4)
        indices, points = prediction_points(samples)
        # Before each visit, never between two codes of the same one.
        self.assertEqual(indices, [0, 2, 4])
        self.assertEqual(
            points.select("point", "sex", "code").rows(),
            [
                (0, "Female", "A"),
                (0, "Female", "B"),
                (1, "Female", "C"),
                (1, "Female", "D"),
                (2, "Male", "A"),
            ],
        )
        self.assertEqual([round(age) for age in points["age"]], [0, 0, 50, 50, 0])

    def test_auc_compares_within_sex_and_age(self):
        rows, scores = [], []

        def add(patient, sex, age, code, value):
            rows.append((len(scores), patient, sex, age, code))
            scores.append([value, 0.0])

        # Women of 40 to 45: every case scores above every control. Women of 45
        # to 50 score higher overall, and one case is below one control.
        for name, age, code, value in (
            ("a", 41.0, "X", 0.4),
            ("b", 42.0, "X", 0.3),
            ("c", 43.0, "Y", 0.2),
            ("d", 44.0, "Y", 0.1),
            ("e", 46.0, "X", 0.9),
            ("f", 46.0, "X", 0.7),
            ("g", 47.0, "Y", 0.8),
            ("h", 47.0, "Y", 0.6),
        ):
            add(name, "Female", age, code, value)
        # A case's own earlier visit is not a control, and one man is too few.
        add("a", "Female", 40.0, "Y", 5.0)
        add("m", "Male", 41.0, "X", 0.0)
        columns = ["point", "patient", "sex", "age", "code"]
        points = pl.DataFrame(rows, schema=columns, orient="row")
        table = disease_auc(points, np.array(scores), {"X": 0}, [40, 45, 50])
        self.assertEqual(table.rows(), [("X", 0.875, 2, 4, 4)])
        self.assertEqual(
            disease_auc(points, np.array(scores), {"Z": 1}, [40, 50]).height, 0
        )

    def test_runs_on_the_demo_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            table = main(
                f"--root {DEMO} --cache-dir {folder}/cache --output-dir {folder} --steps 2 "
                "--eval-every 1 --split 0.5 0.1 0.4 --ages 0 120 --min-cases 1 "
                "--device cpu".split()
            )
            self.assertEqual(
                pl.read_csv(Path(folder, "disease_auc.csv")).columns, table.columns
            )
            self.assertGreater(table.height, 0)


if __name__ == "__main__":
    unittest.main()
