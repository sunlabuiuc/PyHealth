# Author: Aditya Kumar
# Description: Tests of the clinical score machinery (BTY-110).

import math
import tempfile
import unittest
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import torch

from pyhealth.benchmarks import ClinicalScore, ModelBenchmark, ScoreItem
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CaliForest
from pyhealth.tasks import BaseTask
from pyhealth.trainer import Trainer

# Every item absent: yes/no findings 0, and each measurement just short of
# scoring: temperature and neutrophils below their inclusive cutoffs, WBC at its
# exclusive one.
ABSENT = {
    "migration_of_pain": 0.0,
    "anorexia": 0.0,
    "nausea_vomiting": 0.0,
    "rlq_tenderness": 0.0,
    "rebound_tenderness": 0.0,
    "temperature": 37.2,
    "wbc_count": 10.0,
    "neutrophil_percentage": 74.9,
}
# The smallest value that scores, and the published points.
PRESENT = {
    "migration_of_pain": (1.0, 1),
    "anorexia": (1.0, 1),
    "nausea_vomiting": (1.0, 1),
    "rlq_tenderness": (1.0, 2),
    "rebound_tenderness": (1.0, 1),
    "temperature": (37.3, 1),
    "wbc_count": (10.1, 2),
    "neutrophil_percentage": (75.0, 1),
}
ALL_PRESENT = {name: value for name, (value, _) in PRESENT.items()}
CONFIG = """version: "1.0"
tables:
  visits:
    file_path: "visits.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes: [{columns}]
"""


def make_dataset(rows, schema=None, output_schema=None):
    samples = [
        {"patient_id": f"p{i}", **row, "label": i % 2} for i, row in enumerate(rows)
    ]
    return create_sample_dataset(
        samples=samples,
        input_schema=schema or dict.fromkeys(rows[0], "tensor"),
        output_schema=output_schema or {"label": "binary"},
    )


class DemoScore(ClinicalScore):
    """A score invented for these tests, not a published one.

    Its items cover every kind the machinery supports: yes/no findings, an
    inclusive ``at_least`` cutoff, a strict ``above`` one, and an item worth
    more than a point. The published scores live with the benchmark that uses
    them and are tested there.
    """

    items: ClassVar[tuple[ScoreItem, ...]] = (
        ScoreItem("migration_of_pain", 1),
        ScoreItem("anorexia", 1),
        ScoreItem("nausea_vomiting", 1),
        ScoreItem("rlq_tenderness", 2),
        ScoreItem("rebound_tenderness", 1),
        ScoreItem("temperature", 1, at_least=37.3, unit="Celsius"),
        ScoreItem("wbc_count", 2, above=10.0, unit="x10^9/L"),
        ScoreItem("neutrophil_percentage", 1, at_least=75.0, unit="%"),
    )
    cutoffs: ClassVar[Mapping[str, int]] = {"low": 5, "likely": 7, "high": 9}


def run(rows, model=DemoScore):
    dataset = make_dataset(rows)
    batch = next(iter(get_dataloader(dataset, batch_size=len(rows))))
    return model(dataset)(**batch)


def totals(rows, model=DemoScore):
    return run(rows, model)["score"].flatten().tolist()


class AppendicitisTask(BaseTask):
    task_name = "synthetic_appendicitis"
    input_schema: ClassVar = dict.fromkeys(ABSENT, "tensor")
    output_schema: ClassVar = {"label": "binary"}

    def __call__(self, patient):
        return [
            {
                "patient_id": patient.patient_id,
                **{name: [float(event[name])] for name in ABSENT},
                "label": int(event["label"]),
            }
            for event in patient.get_events("visits")
        ]


class TestClinicalScore(unittest.TestCase):
    def test_each_item_adds_its_points(self):
        rows = [{**ABSENT, name: value} for name, (value, _) in PRESENT.items()]
        self.assertEqual(totals(rows), [float(p) for _, p in PRESENT.values()])

    def test_range_is_zero_to_ten(self):
        self.assertEqual(DemoScore.max_score(), 10)
        self.assertEqual(totals([ABSENT, ALL_PRESENT]), [0.0, 10.0])

    def test_missing_values_add_no_points(self):
        nan = dict.fromkeys(ABSENT, math.nan)
        no_labs = {
            **ALL_PRESENT,
            "wbc_count": math.nan,
            "neutrophil_percentage": math.nan,
        }
        self.assertEqual(totals([nan, no_labs]), [0.0, 7.0])

    def test_zero_imputation_for_learned_models_keeps_the_total(self):
        # Learned models need NaN replaced, so a shared task may impute zeros.
        rows = [{**ALL_PRESENT, "wbc_count": math.nan, "anorexia": math.nan}, ABSENT]
        schema = dict.fromkeys(ABSENT, ("tensor", {"impute_strategy": "zero"}))
        dataset = make_dataset(rows, schema)
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        score = DemoScore(dataset)(**batch)["score"]
        self.assertEqual(score.flatten().tolist(), totals(rows))
        self.assertEqual(score.flatten().tolist(), [7.0, 0.0])

    def test_thresholds_select_totals_at_or_above_the_cutoff(self):
        # Present items added one at a time: totals 1, 2, 3, 5, 6, 7, 9, 10.
        rows, row = [ABSENT], dict(ABSENT)
        for name, value in ALL_PRESENT.items():
            row = {**row, name: value}
            rows.append(row)
        output = run(rows)
        for cutoff, total in {"low": 5, "likely": 7, "high": 9}.items():
            with self.subTest(cutoff=cutoff):
                flagged = output["y_prob"] >= DemoScore.threshold(cutoff)
                self.assertEqual(flagged.tolist(), (output["score"] >= total).tolist())

    def test_feature_keys_rename_input_fields(self):
        rows = [
            {("WBC_Count" if k == "wbc_count" else k): v for k, v in row.items()}
            for row in (ABSENT, ALL_PRESENT)
        ]
        dataset = make_dataset(rows)
        with self.assertRaisesRegex(ValueError, "wbc_count"):
            DemoScore(dataset)
        model = DemoScore(dataset, feature_keys={"wbc_count": "WBC_Count"})
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        self.assertEqual(model(**batch)["score"].flatten().tolist(), [0.0, 10.0])

    def test_rejects_inputs_it_would_score_wrongly(self):
        rows = [ABSENT, ALL_PRESENT]
        with self.assertRaisesRegex(ValueError, "no items"):
            DemoScore(make_dataset(rows), feature_keys={"fever": "temperature"})
        for options in (
            {"normalization": "zscore"},
            {"missing_indicators": True},
        ):
            schema = {
                **dict.fromkeys(ABSENT, "tensor"),
                "temperature": ("tensor", options),
            }
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "raw values"),
            ):
                DemoScore(make_dataset(rows, schema))
        with self.assertRaisesRegex(ValueError, "yes/no"):
            totals([{**ABSENT, "anorexia": 2.0}, ABSENT])
        with self.assertRaisesRegex(ValueError, "binary"):
            DemoScore(make_dataset(rows, output_schema={"label": "regression"}))

    def test_score_item_cutoffs(self):
        values = torch.tensor([9.9, 10.0, 10.1, math.nan])
        above = ScoreItem("wbc_count", 2, above=10.0)
        self.assertEqual(above.score(values).tolist(), [0.0, 0.0, 2.0, 0.0])
        at_least = ScoreItem("wbc_count", 2, at_least=10.0)
        self.assertEqual(at_least.score(values).tolist(), [0.0, 2.0, 2.0, 0.0])
        # 37.6 is below 37.6 once stored as float32, which must not matter.
        fever = ScoreItem("temperature", 1, at_least=37.6)
        self.assertEqual(fever.score(torch.tensor([37.5, 37.6])).tolist(), [0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "not several"):
            ScoreItem("wbc_count", 2, above=10.0, at_least=10.0)

    def test_downward_cutoffs(self):
        values = torch.tensor([99.0, 100.0, 101.0, math.nan])
        below = ScoreItem("sbp", 1, below=100.0)
        self.assertEqual(below.score(values).tolist(), [1.0, 0.0, 0.0, 0.0])
        at_most = ScoreItem("sbp", 1, at_most=100.0)
        self.assertEqual(at_most.score(values).tolist(), [1.0, 1.0, 0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "not several"):
            ScoreItem("sbp", 1, below=100.0, at_most=100.0)

    def test_sum_of_adds_the_parts_of_one_finding(self):
        item = ScoreItem("gcs", 1, below=15.0, sum_of=("egcs", "vgcs", "mgcs"))
        self.assertEqual(item.inputs, ("egcs", "vgcs", "mgcs"))
        self.assertEqual(ScoreItem("anorexia", 1).inputs, ("anorexia",))
        with self.assertRaisesRegex(ValueError, "two or more fields"):
            ScoreItem("gcs", 1, sum_of=("egcs",))


def run_benchmark(root, models):
    """Runs ``models`` on 40 synthetic patients and returns results by model id."""
    columns = [*ABSENT, "label"]
    lines = [",".join(["patient_id", "timestamp", *columns])]
    for i in range(40):
        # The score separates the classes, so its AUROC must be 1.
        row = ALL_PRESENT if i % 2 else ABSENT
        values = [*(str(v) for v in row.values()), str(i % 2)]
        lines.append(",".join([f"p{i}", "2024-01-01 00:00:00", *values]))
    (root / "visits.csv").write_text("\n".join(lines) + "\n")
    (root / "config.yaml").write_text(CONFIG.format(columns=", ".join(columns)))
    task = {
        "task": {
            "id": "appendicitis",
            "target": f"{__name__}.AppendicitisTask",
            "dataset": {
                "target": "pyhealth.datasets.BaseDataset",
                "root": str(root),
                "tables": ["visits"],
                "dataset_name": "synthetic",
                "config_path": str(root / "config.yaml"),
            },
        },
        "split": {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {"ratios": [0.6, 0.2, 0.2], "seeds": [42, 1337]},
        },
        "training": {
            "batch_size": 8,
            "epochs": 1,
            "metrics": ["roc_auc", "pr_auc"],
        },
        "models": models,
    }
    env = {
        "compute": {"device": "cpu"},
        "paths": {"cache_dir": str(root / "cache"), "output_dir": str(root / "out")},
    }
    return {
        ev.params["model_id"]: result
        for ev, result in ModelBenchmark(env, [task]).run().items()
    }


class TestModelBenchmark(unittest.TestCase):
    def test_runs_beside_a_learned_model_on_the_same_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            results = run_benchmark(
                root,
                [
                    {
                        "id": "demo_score",
                        "version": "1",
                        "target": f"{__name__}.DemoScore",
                    },
                    {
                        "id": "logistic_regression",
                        "version": "1",
                        "target": "pyhealth.models.LogisticRegression",
                        "params": {"embedding_dim": 4},
                    },
                ],
            )
            for model_id, result in results.items():
                self.assertEqual(result.status, "success", (model_id, result.metadata))
            metrics = results["demo_score"].metrics
            self.assertEqual(metrics["roc_auc"], {"mean": 1.0, "std": 0.0})
            for seed in (42, 1337):
                splits = [
                    (
                        root / "out/appendicitis" / m / f"seed{seed}/split.json"
                    ).read_text()
                    for m in results
                ]
                self.assertEqual(splits[0], splits[1])

    def test_fits_an_existing_model_outside_the_trainer(self):
        # CaliForest sets fit_outside_trainer, so Trainer.train refuses it. The
        # benchmark must fit it once per seed through its own fit, on the
        # training split alone, and never through Trainer.train.
        fitted = []
        fit_model = CaliForest.fit_model

        def record(model, **kwargs):
            fitted.append(len(kwargs["labels"]))
            return fit_model(model, **kwargs)

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(CaliForest, "fit_model", record),
            patch.object(Trainer, "train") as train,
        ):
            results = run_benchmark(
                Path(tmp),
                [
                    {
                        "id": "califorest",
                        "version": "1",
                        "target": "pyhealth.models.CaliForest",
                        "params": {"n_estimators": 20},
                    }
                ],
            )
        result = results["califorest"]
        self.assertEqual(result.status, "success", result.metadata)
        self.assertEqual(result.metrics["roc_auc"], {"mean": 1.0, "std": 0.0})
        self.assertEqual(fitted, [24, 24])
        train.assert_not_called()


if __name__ == "__main__":
    unittest.main()
