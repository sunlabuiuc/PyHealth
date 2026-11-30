"""Offline checks for full-budget data selection and uncertainty summaries.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

import argparse
import json
from pathlib import Path
import runpy
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


class TestDuETTFullBudget(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        examples = Path(__file__).resolve().parents[2] / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            cls.runner = runpy.run_path(str(examples / "duett_full_budget.py"))
            cls.report = runpy.run_path(str(examples / "duett_full_budget_report.py"))

    def arguments(self, *extra: str) -> argparse.Namespace:
        with patch.object(sys, "argv", ["full", "--device", "cpu", *extra]):
            return self.runner["_arguments"]()

    def test_real_defaults_are_full_budget_and_three_seeds(self) -> None:
        args = self.arguments()
        self.assertEqual((args.ssl_epochs, args.finetune_epochs), (300, 50))
        self.assertEqual(
            (args.batch_size, args.ssl_warmup, args.finetune_warmup), (512, 2000, 1000)
        )
        self.assertEqual(args.seeds, [2020, 2021, 2022])
        self.assertEqual(args.trials, 100)

    def test_imported_splits_restore_all_training_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = dict(
                train=["t0", "t1"], unused_train=["t2", "t3"], val=["v"], test=["s"]
            )
            path = root / "prior_splits.json"
            path.write_text(json.dumps(old))
            args = self.arguments(
                "--output-dir",
                str(root / "new"),
                "--splits",
                str(path),
                "--configs",
                "A",
            )
            args.output.mkdir()
            captured = []

            def fake_run(
                options: argparse.Namespace, source: Path, synthetic: bool
            ) -> None:
                captured.append(options)
                options.output_dir.mkdir()
                restored = json.loads(options.splits.read_text())
                (options.output_dir / "cohort.json").write_text("{}")
                (options.output_dir / "splits.json").write_text(json.dumps(restored))
                (options.output_dir / "preprocessing.json").write_text(
                    json.dumps(dict(training_patient_ids=restored["train"]))
                )

            prepare = self.runner["_prepare"]
            with patch.dict(prepare.__globals__, {"_run": fake_run}):
                exports = prepare(args)
            self.assertIsNone(captured[0].train_limit)
            restored = json.loads((exports[32] / "splits.json").read_text())
            self.assertEqual(restored["train"], ["t0", "t1", "t2", "t3"])
            self.assertEqual(restored["val"], old["val"])
            self.assertEqual(restored["test"], old["test"])
            self.assertEqual(restored["unused_train"], [])

    def test_reduced_cached_exports_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data = root / "data32"
            data.mkdir()
            (data / "cohort.json").write_text("{}")
            (data / "splits.json").write_text(
                json.dumps(
                    dict(train=["t0"], unused_train=["t1"], val=["v"], test=["s"])
                )
            )
            (data / "preprocessing.json").write_text(
                json.dumps(dict(training_patient_ids=["t0"]))
            )
            args = self.arguments("--output-dir", str(root), "--configs", "A")
            with self.assertRaisesRegex(ValueError, "complete training pool"):
                self.runner["_prepare"](args)

    def example_results(self) -> dict:
        clean = [
            dict(run_id="A", seed=seed, test=dict(pr_auc=value, roc_auc=value))
            for seed, value in [(1, 0.5), (2, 0.7)]
        ]
        corrupted = [
            dict(
                run_id="A",
                seed=seed,
                corruption_seed=i,
                missingness_rate=0.5,
                pr_auc=value,
                roc_auc=value,
            )
            for seed, values in [(1, [0.1, 0.2, 0.3]), (2, [0.6, 0.7, 0.8])]
            for i, value in enumerate(values)
        ]
        return dict(neural=clean, missingness=corrupted)

    def test_corruptions_are_averaged_before_training_seed_sd(self) -> None:
        summary, per_seed = self.report["_missingness_summary"](self.example_results())
        condition = next(r for r in summary if r["missingness_rate"] == 0.5)
        self.assertEqual(condition["training_seed_count"], 2)
        self.assertAlmostEqual(condition["pr_auc_mean"], 0.45)
        self.assertAlmostEqual(
            condition["pr_auc_training_sd"], np.std([0.2, 0.7], ddof=1)
        )
        self.assertAlmostEqual(condition["pr_auc_delta_mean"], -0.15)
        self.assertAlmostEqual(condition["pr_auc_mean_corruption_sd"], 0.1)
        self.assertEqual(len(per_seed), 4)

    def test_duplicate_corruptions_cannot_inflate_replication(self) -> None:
        results = self.example_results()
        results["missingness"].append(results["missingness"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate corruption"):
            self.report["_missingness_summary"](results)

    def test_single_seed_smoke_has_null_sd(self) -> None:
        result = self.runner["_summarize"](
            [dict(run_id="A", test=dict(pr_auc=0.5, roc_auc=0.6))], []
        )
        self.assertIsNone(result["A"]["pr_auc"]["sample_sd"])
        json.dumps(result, allow_nan=False)
