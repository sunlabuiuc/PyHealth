"""Offline tests for DuETT metrics, paired corruption and tree features.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

import copy
import hashlib
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.tasks import DuETTPreprocessor, build_duett_sample


class TestDuETTEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = Path(__file__).resolve().parents[2] / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            cls.functions = runpy.run_path(str(examples / "duett_evaluation.py"))
            cls.indicator_functions = runpy.run_path(
                str(examples / "duett_indicator_ablation.py")
            )

    def test_indicator_comparison_requires_a_matched_training_recipe(self):
        reference = dict.fromkeys(
            (
                "bins",
                "seed",
                "training_records",
                "validation_records",
                "test_records",
                "ssl_epochs",
                "finetune_epochs",
                "batch_size",
                "warmup_steps",
                "data_fingerprints",
                "optimizer_updates",
                "architecture_version",
                "synthetic",
                "tiny_model",
                "torch",
            ),
            "unchanged",
        )
        reference["model_config"] = {"count_mode": "counts", "dropout": 0.5}
        for stage in ("ssl", "finetune"):
            reference[stage] = {
                "training_config": {"source_fingerprints": {"source": "old"}, "lr": 0.1}
            }
        ablation = copy.deepcopy(reference)
        ablation["model_config"]["count_mode"] = "none"
        ablation["ssl"]["training_config"]["source_fingerprints"] = {"source": "new"}
        check = self.indicator_functions["_check_recipe"]
        check(reference, ablation)
        for field in ("seed", "data_fingerprints"):
            changed = copy.deepcopy(ablation)
            changed[field] = "different"
            with self.subTest(field=field), self.assertRaises(ValueError):
                check(reference, changed)
        changed = copy.deepcopy(ablation)
        changed["model_config"]["dropout"] = 0.0
        with self.assertRaises(ValueError):
            check(reference, changed)
        changed = copy.deepcopy(ablation)
        changed["ssl"]["training_config"]["lr"] = 0.2
        with self.assertRaises(ValueError):
            check(reference, changed)

    def raw_fixture(self):
        records = {
            f"p{i}": {
                "minutes": [5, 10, 90],
                "parameters": ["HR", "HR", "Temp"],
                "raw_values": [70 + i * 10, 80 + i * 10, 0],
                "static": np.arange(8, dtype=np.float32) + i,
                "mortality": i,
            }
            for i in range(2)
        }
        samples = [
            {
                "patient_id": pid,
                "static": record["static"],
                "mortality": record["mortality"],
                **build_duett_sample(
                    record["minutes"],
                    record["parameters"],
                    record["raw_values"],
                    n_bins=2,
                    observation_hours=3,
                    variables=["HR", "Temp"],
                ),
            }
            for pid, record in records.items()
        ]
        prep = DuETTPreprocessor(
            n_bins=2, observation_hours=3, variables=["HR", "Temp"]
        ).fit(samples)
        clean = self.functions["rebuild_test"](records, prep, list(records), 0.0, 0)
        return records, prep, clean

    def test_known_average_precision_and_auc(self):
        scores = self.functions["binary_scores"](
            [0, 0, 1, 1], [[0.1], [0.4], [0.35], [0.8]]
        )
        self.assertAlmostEqual(scores["pr_auc"], 5 / 6)
        self.assertAlmostEqual(scores["roc_auc"], 0.75)
        tied = self.functions["binary_scores"]([0, 1, 0, 1], [0.5] * 4)
        self.assertEqual(tied, {"pr_auc": 0.5, "roc_auc": 0.5})

    def test_invalid_metric_inputs_rejected(self):
        invalid = [
            ([], []),
            ([0, 0], [0.1, 0.2]),
            ([0, 2], [0.1, 0.2]),
            ([0, 1], [0.1]),
            ([0, 1], [float("nan"), 0.1]),
            ([0, 1], [0.1, float("inf")]),
            ([0, 1], [-0.1, 1.0]),
            ([0, 1], [0.1, 1.1]),
            ([0, 1], [[0.2, 0.8], [0.8, 0.2]]),
        ]
        for labels, probabilities in invalid:
            with (
                self.subTest(labels=labels, probabilities=probabilities),
                self.assertRaises(ValueError),
            ):
                self.functions["binary_scores"](labels, probabilities)

    def test_export_contains_patient_predictions_and_curve_coordinates(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "predictions.npz"
            self.functions["save_predictions"](path, ["a", "b"], [0, 1], [0.2, 0.8])
            with np.load(path) as saved:
                self.assertEqual(saved["patient_ids"].tolist(), ["a", "b"])
                self.assertEqual(saved["y_true"].tolist(), [0, 1])
            with np.load(path.with_stem("predictions_curves")) as curves:
                self.assertEqual(
                    len(curves["precision"]), len(curves["pr_thresholds"]) + 1
                )
                self.assertEqual(len(curves["fpr"]), len(curves["tpr"]))
            with self.assertRaisesRegex(ValueError, "unique"):
                self.functions["save_predictions"](path, ["a", "a"], [0, 1], [0.2, 0.8])

    def test_global_metrics_are_not_mean_of_batch_metrics(self):
        records, prep, arrays = self.raw_fixture()
        del records, prep
        arrays = {key: np.concatenate([value, value]) for key, value in arrays.items()}
        arrays["patient_ids"] = np.array(["a", "b", "c", "d"])
        arrays["values"][:, 0, 0] = [0.1, 0.2, 0.8, 0.9]
        dataset = self.functions["array_dataset"](arrays)

        class FixedModel(torch.nn.Module):
            def forward(self, values, mortality, **kwargs):
                self.assert_eval = not self.training
                return {"y_prob": values[:, 0, :1], "y_true": mortality}

        model = FixedModel()
        ids, labels, probabilities = self.functions["predict_binary"](model, dataset, 2)
        self.assertEqual(ids, ["a", "b", "c", "d"])
        self.assertTrue(model.assert_eval)
        self.assertAlmostEqual(
            self.functions["binary_scores"](labels, probabilities)["pr_auc"], 5 / 6
        )
        batch_ap = [
            self.functions["binary_scores"](
                labels[i : i + 2], probabilities[i : i + 2]
            )["pr_auc"]
            for i in (0, 2)
        ]
        self.assertEqual(np.mean(batch_ap), 1.0)

    def test_tree_layout_counts_presence_and_no_input_mutation(self):
        _, _, arrays = self.raw_fixture()
        original = copy.deepcopy(arrays)
        counts = self.functions["tree_features"](arrays, "counts")
        presence = self.functions["tree_features"](arrays, "presence")
        self.assertEqual(counts.shape, (2, 16))
        np.testing.assert_array_equal(counts[:, :4], arrays["values"].reshape(2, -1))
        np.testing.assert_array_equal(counts[:, 4:8], arrays["counts"].reshape(2, -1))
        np.testing.assert_array_equal(
            presence[:, 4:8], (arrays["counts"] > 0).reshape(2, -1)
        )
        np.testing.assert_array_equal(counts[:, 8:], arrays["static"])
        for key in arrays:
            np.testing.assert_array_equal(arrays[key], original[key])

    def test_raw_corruption_reveals_previous_value_without_refitting(self):
        records, prep, _ = self.raw_fixture()
        before = prep.to_dict()
        # Choose a deterministic patient seed that retains HR=70 and drops HR=80.
        seed = next(seed for seed in range(100) if self._keeps_first_drops_second(seed))
        with patch.object(prep, "fit", side_effect=AssertionError("Must not refit")):
            corrupted = self.functions["rebuild_test"](
                records, prep, list(records), 0.5, seed
            )
        self.assertEqual(corrupted["counts"][0, 0, 0], 1)
        self.assertEqual(
            corrupted["values"][0, 0, 0],
            (70 - before["center"][0]) / before["scale"][0],
        )
        self.assertEqual(prep.to_dict(), before)

    @staticmethod
    def _keeps_first_drops_second(seed):
        key = int.from_bytes(
            hashlib.sha256(f"{seed}:p0".encode()).digest()[:8], "little"
        )
        draws = np.random.default_rng(key).random(3)
        return draws[0] >= 0.5 and draws[1] < 0.5

    def test_empty_corruption_preserves_fixed_cohort_static_and_labels(self):
        records, prep, clean = self.raw_fixture()
        corrupted = self.functions["rebuild_test"](records, prep, list(records), 1.0, 0)
        self.assertEqual(corrupted["counts"].sum(), 0)
        self.assertEqual(corrupted["values"].sum(), 0)
        for key in ("patient_ids", "mortality", "static", "bin_times"):
            np.testing.assert_array_equal(corrupted[key], clean[key])

    def test_corruption_is_reproducible_and_nested_by_rate(self):
        records, prep, clean = self.raw_fixture()
        light = self.functions["rebuild_test"](records, prep, list(records), 0.1, 2)
        heavy = self.functions["rebuild_test"](records, prep, list(records), 0.5, 2)
        repeated = self.functions["rebuild_test"](records, prep, list(records), 0.5, 2)
        self.assertTrue((heavy["counts"] <= light["counts"]).all())
        self.assertTrue((light["counts"] <= clean["counts"]).all())
        for key in heavy:
            np.testing.assert_array_equal(heavy[key], repeated[key])

    def paired_rows(self):
        rows = []
        for seed in (None, 0, 1, 2):
            for model in ("A", "C"):
                score = 0.4 if model == "C" else 0.5 + (seed or 0) / 10
                rows.append(
                    {
                        "run_id": model,
                        "missingness_rate": 0.0 if seed is None else 0.1,
                        "corruption_seed": seed,
                        "pr_auc": score,
                        "roc_auc": score,
                        "test_data_sha256": str(seed),
                    }
                )
        return rows

    def test_corruption_summary_uses_sample_spread_and_one_clean_condition(self):
        summary = self.functions["summarize_conditions"](self.paired_rows())
        a_clean, a_corrupted = summary[:2]
        self.assertEqual(a_clean["n"], 1)
        self.assertIsNone(a_clean["pr_auc_std"])
        self.assertEqual(a_corrupted["n"], 3)
        self.assertAlmostEqual(a_corrupted["pr_auc_mean"], 0.6)
        self.assertAlmostEqual(a_corrupted["pr_auc_std"], 0.1)
        paired = self.functions["paired_differences"](self.paired_rows())
        self.assertAlmostEqual(paired[1]["pr_auc_mean"], 0.2)

    def test_duplicate_clean_conditions_and_unpaired_data_are_rejected(self):
        rows = self.paired_rows()
        with self.assertRaises(ValueError):
            self.functions["summarize_conditions"]([*rows, rows[0]])
        rows[1]["test_data_sha256"] = "different"
        with self.assertRaises(ValueError):
            self.functions["paired_differences"](rows)
        with self.assertRaises(ValueError):
            self.functions["paired_differences"](rows[:-1])


if __name__ == "__main__":
    unittest.main()
