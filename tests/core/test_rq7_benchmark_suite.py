"""Unit and end-to-end integration tests for the RQ7 benchmark suite (BTY-117)."""

from __future__ import annotations

import copy
import math
import runpy
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from typing import Any, ClassVar
from unittest import mock

import numpy as np

from pyhealth.benchmarks import (
    RQ7_ALERT_RATES,
    RQ7_DEFAULT_VIEWS,
    RQ7_MODEL_FAMILIES,
    RQ7_SEEDS,
    RQ7_SPLIT_RATIOS,
    RQ7_TASK_VIEWS,
    HistGradientBoostingModel,
    RQ7BenchmarkSuite,
    RQ7FoundationModel,
    RQ7TaskSpec,
    RQ7TaskViewAdapter,
    adapt_task_for_view,
    build_clmbr_dictionary,
    build_rq7_task_config,
    get_rq7_task_registry,
    list_rq7_tasks,
    load_report_config,
    load_results,
    load_rq7_suite_configs,
    register_rq7_task,
    run_rq7_synthetic_suite,
    validate_rq7_suite_config,
)
from pyhealth.benchmarks.leakage import check_patient_overlap
from pyhealth.benchmarks.rq7 import (
    _RQ7_TASK_REGISTRY,
    _default_task_specs,
    _SyntheticCodeTask,
    _SyntheticDKATask,
    _SyntheticInHospitalMortalityTask,
    _SyntheticMIMIC4Cohort,
    _SyntheticYAIBAKITask,
    _SyntheticYAIBMortalityTask,
)
from pyhealth.datasets import PatientSplit, create_sample_dataset, get_dataloader
from pyhealth.tasks import BaseTask
from pyhealth.trainer import Trainer

REPO_ROOT = Path(__file__).resolve().parents[2]
LEADERBOARD_RQ7 = REPO_ROOT / "leaderboard" / "model" / "rq7"
EXAMPLES_DIR = REPO_ROOT / "examples" / "clinical_tasks"


class _NativeViewTask(BaseTask):
    """Task implementing the PR #1590-style ``for_view`` selector."""

    task_name: str = "native_view_demo"
    input_schema: ClassVar[dict[str, Any]] = {"codes": "sequence"}
    output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

    def __init__(self, active_view: str = "native") -> None:
        self.active_view = active_view

    def for_view(self, view: str) -> _NativeViewTask:
        return _NativeViewTask(active_view=view)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        return [{"patient_id": f"p{patient}", "codes": ["A", "B"], "label": 1}]


class TestRQ7TaskRegistry(unittest.TestCase):
    def setUp(self) -> None:
        self._snapshot = dict(_RQ7_TASK_REGISTRY)

    def tearDown(self) -> None:
        _RQ7_TASK_REGISTRY.clear()
        _RQ7_TASK_REGISTRY.update(self._snapshot)

    def test_default_registry_contains_existing_and_new_tasks(self) -> None:
        registry = get_rq7_task_registry()
        existing_ids = [s.task_id for s in list_rq7_tasks(role="existing")]
        self.assertEqual(
            existing_ids,
            [
                "yaib_mimic4_mortality",
                "yaib_mimic4_aki",
                "yaib_mimic4_sepsis",
                "mortality",
                "readmission",
            ],
        )
        new_ids = [s.task_id for s in list_rq7_tasks(role="new")]
        for expected in (
            "dka",
            "cauti",
            "cardiac_arrest",
            "unplanned_intubation",
            "asthma_exacerbation",
            "antibiotic_susceptibility",
            "rop",
        ):
            self.assertIn(expected, new_ids)

        implemented = [s.task_id for s in list_rq7_tasks(implemented_only=True)]
        self.assertEqual(
            implemented,
            [
                "yaib_mimic4_mortality",
                "yaib_mimic4_aki",
                "yaib_mimic4_sepsis",
                "mortality",
                "readmission",
                "dka",
            ],
        )
        self.assertEqual(
            registry["mimic4/mortality"].target,
            "pyhealth.tasks.InHospitalMortalityMIMIC4",
        )
        self.assertEqual(
            registry["mimic4/mortality"].display_name,
            "In-hospital mortality",
        )
        self.assertEqual(registry["mimic4/mortality"].tables, ("labevents",))
        self.assertFalse(registry["mimic4/cauti"].implemented)
        self.assertEqual(registry["mimic4/cauti"].bounty, "BTY-119")
        self.assertEqual(registry["fundus_rop/rop"].bounty, "BTY-123")

    def test_register_and_overwrite_placeholder_hook(self) -> None:
        cauti_impl = RQ7TaskSpec(
            task_id="cauti",
            dataset="mimic4",
            role="new",
            display_name="Catheter-associated UTI",
            target="pyhealth.tasks.InHospitalMortalityMIMIC4",
            dataset_target="pyhealth.datasets.MIMIC4EHRDataset",
            tables=("diagnoses_icd", "labevents"),
            bounty="BTY-119",
        )
        with self.assertRaises(ValueError):
            register_rq7_task(cauti_impl)
        registered = register_rq7_task(cauti_impl, overwrite=True)
        self.assertTrue(registered.implemented)
        self.assertEqual(
            get_rq7_task_registry()["mimic4/cauti"].target,
            "pyhealth.tasks.InHospitalMortalityMIMIC4",
        )

    def test_spec_and_filter_validation(self) -> None:
        with self.assertRaises(ValueError):
            RQ7TaskSpec(
                task_id="bad",
                dataset="mimic4",
                role="unknown",
                display_name="Bad",
            )
        with self.assertRaises(ValueError):
            RQ7TaskSpec(
                task_id="bad",
                dataset="mimic4",
                role="new",
                display_name="Bad",
                label_mode="multiclass",
            )
        with self.assertRaises(ValueError):
            list_rq7_tasks(role="invalid")
        self.assertEqual(len(_default_task_specs()), 12)


class TestRQ7LeaderboardConfigs(unittest.TestCase):
    def test_repo_leaderboard_configs_match_report_yaml_and_protocol(self) -> None:
        env, tasks = load_rq7_suite_configs(LEADERBOARD_RQ7)
        self.assertIn("compute", env)
        self.assertIn("paths", env)
        self.assertEqual(len(tasks), 6)

        report_cfg = load_report_config(EXAMPLES_DIR / "rq7_report.yaml")
        expected_models = [
            mid for ids in RQ7_MODEL_FAMILIES.values() for mid in ids
        ]
        found_ids = set()
        for task_cfg in tasks:
            errs = validate_rq7_suite_config(task_cfg, report_config=report_cfg)
            self.assertEqual(errs, [], f"{task_cfg['task']['id']}: {errs}")
            found_ids.add(task_cfg["task"]["id"])
            self.assertEqual(
                [m["id"] for m in task_cfg["models"]], expected_models
            )
            self.assertEqual(
                tuple(task_cfg["split"]["params"]["seeds"]), RQ7_SEEDS
            )
            self.assertEqual(
                tuple(task_cfg["split"]["params"]["ratios"]), RQ7_SPLIT_RATIOS
            )
            for model_cfg in task_cfg["models"]:
                self.assertEqual(
                    model_cfg["view"], RQ7_DEFAULT_VIEWS[model_cfg["id"]]
                )

        by_id = {cfg["task"]["id"]: cfg for cfg in tasks}
        self.assertEqual(
            by_id["mortality"]["task"]["target"],
            "pyhealth.tasks.InHospitalMortalityMIMIC4",
        )
        self.assertEqual(
            by_id["mortality"]["task"]["name"],
            "In-hospital mortality",
        )
        self.assertEqual(
            by_id["mortality"]["task"]["dataset"]["tables"],
            ["labevents"],
        )
        for model_cfg in by_id["mortality"]["models"]:
            if model_cfg["target"] == "pyhealth.models.RNN_V2":
                self.assertIn("labs", model_cfg["params"]["embedding_dim"])

        self.assertEqual(
            found_ids,
            {
                "yaib_mimic4_mortality",
                "yaib_mimic4_aki",
                "yaib_mimic4_sepsis",
                "mortality",
                "readmission",
                "dka",
            },
        )

    def test_load_subset_and_missing_errors(self) -> None:
        _, subset = load_rq7_suite_configs(
            LEADERBOARD_RQ7, task_ids=["dka", "mortality"]
        )
        self.assertEqual([t["task"]["id"] for t in subset], ["dka", "mortality"])
        with self.assertRaises(ValueError):
            load_rq7_suite_configs(LEADERBOARD_RQ7, task_ids=["nonexistent"])
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaises(FileNotFoundError),
        ):
            load_rq7_suite_configs(tmp)

    def test_config_builder_and_validator_catch_errors(self) -> None:
        with self.assertRaises(ValueError):
            build_rq7_task_config("mimic4/cauti")
        with self.assertRaises(ValueError):
            build_rq7_task_config("mimic4/dka", model_ids=["not_a_model"])
        with self.assertRaises(KeyError):
            build_rq7_task_config("mimic4/does_not_exist")

        cfg = build_rq7_task_config("yaib_mimic4_mortality")
        self.assertEqual(validate_rq7_suite_config(cfg), [])

        # Missing static embedding_dim on YAIB RNN_V2 must be flagged.
        broken_yaib = copy.deepcopy(cfg)
        for m in broken_yaib["models"]:
            if m["id"] == "rnn_gru":
                del m["params"]["embedding_dim"]["static"]
        errs = validate_rq7_suite_config(broken_yaib)
        self.assertTrue(any("static" in err for err in errs), errs)

        # Missing labs embedding_dim on InHospitalMortalityMIMIC4 RNN_V2 must be flagged.
        mort_cfg = build_rq7_task_config("mimic4/mortality")
        self.assertEqual(validate_rq7_suite_config(mort_cfg), [])
        broken_mort = copy.deepcopy(mort_cfg)
        for m in broken_mort["models"]:
            if m["id"] == "rnn_gru":
                del m["params"]["embedding_dim"]["labs"]
        errs = validate_rq7_suite_config(broken_mort)
        self.assertTrue(any("labs" in err for err in errs), errs)

        # Wrong seeds / split / view / duplicate model ID must be flagged.
        broken = copy.deepcopy(cfg)
        broken["split"]["target"] = "pyhealth.datasets.RandomSplit"
        broken["split"]["params"]["seeds"] = [1, 2]
        broken["split"]["params"]["ratios"] = [0.5, 0.5]
        broken["training"]["metrics"] = ["roc_auc"]
        broken["models"][0]["view"] = "bad_view"
        broken["models"].append(copy.deepcopy(broken["models"][0]))
        errs = validate_rq7_suite_config(broken)
        self.assertGreaterEqual(len(errs), 5)
        self.assertTrue(validate_rq7_suite_config({"task": {}}))
        missing_model = copy.deepcopy(cfg)
        missing_model["models"] = [{"version": "", "target": ""}]
        self.assertTrue(validate_rq7_suite_config(missing_model))


class TestTaskViewAdapters(unittest.TestCase):
    def test_native_for_view_hook_takes_precedence(self) -> None:
        task = _NativeViewTask()
        self.assertIs(adapt_task_for_view(task, "native"), task)
        projected = adapt_task_for_view(task, "tabular")
        self.assertIsInstance(projected, _NativeViewTask)
        self.assertEqual(projected.active_view, "tabular")

        with self.assertRaises(ValueError):
            adapt_task_for_view(task, "unsupported_view")

    def test_adapter_nested_sequence_empty_and_prefilter_edge_cases(self) -> None:
        class _NestedTask(BaseTask):
            task_name: str = "nested_demo"
            input_schema: ClassVar[dict[str, Any]] = {
                "visits": "nested_sequence",
                "vitals": "tensor",
            }
            output_schema: ClassVar[dict[str, Any]] = {"label": "binary"}

            def __call__(self, patient: Any) -> list[dict[str, Any]]:
                if patient == -1:
                    return []
                return [
                    {
                        "patient_id": f"p{patient}",
                        "visits": [["A", "B"], ["C"]] if patient else [],
                        "vitals": [1.0, float("nan")] if patient else [],
                        "label": int(patient > 0),
                    }
                ]

        base = _NestedTask()
        for view in ("tabular", "sequence", "stagenet", "events"):
            adapted = RQ7TaskViewAdapter(base, view=view)
            self.assertEqual(adapted(-1), [])
            self.assertEqual(adapted.pre_filter("df"), "df")
            self.assertEqual(len(adapted(0)), 1)
            self.assertEqual(len(adapted(1)), 1)

    def test_views_across_yaib_timeseries_code_and_dka_schemas(self) -> None:
        for base_task in (
            _SyntheticYAIBMortalityTask(),
            _SyntheticInHospitalMortalityTask(),
            _SyntheticCodeTask(),
            _SyntheticDKATask(),
        ):
            base_samples = base_task(0)
            for view in RQ7_TASK_VIEWS:
                adapted = adapt_task_for_view(base_task, view)
                projected = adapted(0)
                self.assertEqual(len(projected), len(base_samples))
                self.assertEqual(
                    projected[0]["patient_id"], base_samples[0]["patient_id"]
                )
                if view == "events":
                    self.assertIn("events", projected[0])
                    self.assertIn("birth_datetime", projected[0])
                    self.assertGreater(len(projected[0]["events"]), 0)
                # Ensure every adapted schema creates a valid SampleDataset.
                samples = [s for p in range(6) for s in adapted(p)]
                ds = create_sample_dataset(
                    samples,
                    adapted.input_schema,
                    adapted.output_schema,
                    in_memory=True,
                )
                self.assertEqual(len(ds), 6)

    def test_timeseries_view_edge_cases(self) -> None:
        class _EdgeTimeseriesTask(BaseTask):
            task_name: str = "edge_ts"
            input_schema: ClassVar[dict[str, Any]] = {"labs": "timeseries"}
            output_schema: ClassVar[dict[str, Any]] = {"mortality": "binary"}

            def __call__(self, patient: Any) -> list[dict[str, Any]]:
                if patient == 0:
                    # Numeric timestamps and 1D values with NaN
                    return [
                        {
                            "patient_id": "p0",
                            "labs": ([0.0, 2.5], [1.0, float("nan")]),
                            "mortality": 1,
                        }
                    ]
                # Plain ndarray fallback without timestamps
                return [
                    {
                        "patient_id": "p1",
                        "labs": np.array([[float("nan"), 3.0]]),
                        "mortality": 0,
                    }
                ]

        base = _EdgeTimeseriesTask()
        tab = adapt_task_for_view(base, "tabular")
        self.assertEqual(len(tab(0)[0]["labs"]), 5)
        self.assertEqual(len(tab(1)[0]["labs"]), 10)
        stg = adapt_task_for_view(base, "stagenet")
        self.assertEqual(stg.input_schema["labs"], ("stagenet_tensor", {}))
        self.assertEqual(stg(0)[0]["labs"][0], [0.0, 2.5])
        ev = adapt_task_for_view(base, "events")
        self.assertEqual(ev(0)[0]["events"][0][1], "labs/f0")
        self.assertEqual(ev(1)[0]["events"][0][1], "labs/f1")

    def test_hourly_causal_prefix_expansion_has_zero_future_leakage(self) -> None:
        base = _SyntheticYAIBAKITask()
        raw_sample = base(3)[0]
        raw_times = raw_sample["dynamic"]["time"]
        raw_vals = np.asarray(raw_sample["dynamic"]["values"], dtype=float)
        raw_labels = np.asarray(raw_sample["aki"]["values"], dtype=float).reshape(-1)

        # Sequence view preserves the per-hour prefix trajectory.
        seq_adapter = RQ7TaskViewAdapter(base, view="sequence")
        expanded = seq_adapter(3)
        self.assertEqual(len(expanded), len(raw_times))
        self.assertEqual(seq_adapter.output_schema["aki"], "binary")
        for step, row in enumerate(expanded):
            self.assertEqual(row["patient_id"], raw_sample["patient_id"])
            self.assertEqual(row["aki"], round(raw_labels[step]))
            step_times, step_vals = row["dynamic"]
            # Must ONLY include observations at or before the current hour.
            self.assertEqual(len(step_times), step + 1)
            self.assertEqual(step_times[-1], raw_times[step])
            np.testing.assert_allclose(
                np.asarray(step_vals, dtype=float), raw_vals[: step + 1]
            )


class TestCoreModels(unittest.TestCase):
    def test_hist_gradient_boosting_binary_bag_of_codes_and_checkpoint(self) -> None:
        rows = [
            {
                "patient_id": f"p{i}",
                "codes": ["HIGH", "A"] if i % 2 else ["LOW", "B"],
                "num": [float(i % 2) * 3.0 + 0.1 * (i % 5), float(i % 3)],
                "label": int(i % 2),
            }
            for i in range(40)
        ]
        ds = create_sample_dataset(
            rows,
            input_schema={"codes": "sequence", "num": "tensor"},
            output_schema={"label": "binary"},
            in_memory=True,
        )
        loader = get_dataloader(ds, batch_size=16, shuffle=False)
        model = HistGradientBoostingModel(
            ds,
            max_iter=20,
            max_depth=3,
            min_samples_leaf=2,
            bag_of_codes=True,
            scale_pos_weight="balanced",
        )
        model.fit(loader)
        trainer = Trainer(
            model=model, metrics=["roc_auc", "pr_auc"], device="cpu", enable_logging=False
        )
        before = trainer.evaluate(loader)
        self.assertGreater(before["roc_auc"], 0.9)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = str(Path(tmp) / "hgb.ckpt")
            trainer.save_ckpt(ckpt)
            rebuilt = HistGradientBoostingModel(
                ds,
                max_iter=20,
                max_depth=3,
                min_samples_leaf=2,
                bag_of_codes=True,
                scale_pos_weight="balanced",
            )
            reloaded = Trainer(
                model=rebuilt,
                metrics=["roc_auc", "pr_auc"],
                device="cpu",
                enable_logging=False,
            )
            reloaded.load_ckpt(ckpt)
            after = reloaded.evaluate(loader)
            self.assertAlmostEqual(before["loss"], after["loss"], places=5)
            self.assertAlmostEqual(before["roc_auc"], after["roc_auc"], places=5)

        with self.assertRaises(NotImplementedError):
            model.explain(**next(iter(loader)))

    def test_hist_gradient_boosting_regression(self) -> None:
        rows = [
            {"patient_id": f"p{i}", "x": [float(i), float(i * 2)], "y": float(i) * 0.5}
            for i in range(30)
        ]
        ds = create_sample_dataset(
            rows,
            input_schema={"x": "tensor"},
            output_schema={"y": "regression"},
            in_memory=True,
        )
        loader = get_dataloader(ds, batch_size=15, shuffle=False)
        model = HistGradientBoostingModel(ds, max_iter=15, min_samples_leaf=2)
        model.fit(loader)
        out = model(**next(iter(loader)))
        self.assertEqual(out["y_prob"].shape, (15, 1))
        self.assertTrue(math.isfinite(float(out["loss"].item())))

    def test_rq7_foundation_model_auto_vocab_and_checkpoint_reload(self) -> None:
        t0 = datetime(2020, 1, 1)
        rows = [
            {
                "patient_id": f"p{i}",
                "birth_datetime": t0,
                "events": [
                    (t0, "cond/A" if i % 2 else "cond/B", None, None),
                    (t0, "lab/0", float(10.0 if i % 2 else 1.0), None),
                ],
                "label": int(i % 2),
            }
            for i in range(24)
        ]
        ds = create_sample_dataset(
            rows,
            input_schema={"events": "raw", "birth_datetime": "raw"},
            output_schema={"label": "binary"},
            in_memory=True,
        )
        dictionary = build_clmbr_dictionary(ds, n_bins=3)
        self.assertGreaterEqual(len(dictionary["vocab"]), 4)

        loader = get_dataloader(ds, batch_size=8, shuffle=False)
        fm = RQ7FoundationModel(
            ds,
            auto_vocab=True,
            mode="finetune",
            hidden_size=16,
            intermediate_size=32,
            n_heads=2,
            n_layers=1,
            attention_width=16,
            init_seed=7,
        )
        fm(**next(iter(loader)))
        report = fm.coverage_report()
        self.assertEqual(report["coverage"], 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(
                model=fm,
                metrics=["roc_auc"],
                device="cpu",
                output_path=tmp,
                enable_logging=False,
            )
            trainer.train(
                train_dataloader=loader,
                val_dataloader=loader,
                epochs=1,
                monitor="loss",
                monitor_criterion="min",
                load_best_model_at_last=True,
            )
            scores = trainer.evaluate(loader)
            ckpt = str(Path(tmp) / "best.ckpt")
            trainer.save_ckpt(ckpt)

            rebuilt = RQ7FoundationModel(
                ds,
                auto_vocab=True,
                mode="finetune",
                hidden_size=16,
                intermediate_size=32,
                n_heads=2,
                n_layers=1,
                attention_width=16,
                init_seed=7,
            )
            reloaded = Trainer(model=rebuilt, device="cpu", enable_logging=False)
            reloaded.load_ckpt(ckpt)
            _, _, loss_after, _ = reloaded.inference(loader, return_patient_ids=True)
            self.assertAlmostEqual(scores["loss"], loss_after, places=5)


class TestRQ7SuiteEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        patcher = mock.patch.object(tempfile, "tempdir", folder.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_patient_split_has_zero_overlap_and_hourly_families_share_cohort(self) -> None:
        cohort = _SyntheticMIMIC4Cohort(n_patients=160)
        split = PatientSplit(ratios=[0.6, 0.1, 0.3], seed=42)
        train_ds, val_ds, test_ds = cohort.set_task(_SyntheticDKATask(), split)
        report = check_patient_overlap(
            {
                "train": [s["patient_id"] for s in train_ds],
                "val": [s["patient_id"] for s in val_ds],
                "test": [s["patient_id"] for s in test_ds],
            }
        )
        self.assertEqual([f.n_leaking for f in report.findings], [0, 0, 0])

        # Hourly YAIB AKI: RNN_V2 (jagged) vs HistGradientBoostingModel &
        # LogisticRegression (tabular, causally expanded) MUST share identical
        # test cohort digests!
        cfg = build_rq7_task_config(
            "mimic4/yaib_mimic4_aki",
            model_ids=["logistic_regression", "gradient_boosting", "rnn_gru"],
            version="synthetic",
            seeds=(42,),
            ratios=(0.6, 0.1, 0.3),
            epochs=1,
            batch_size=32,
            synthetic_models=True,
        )
        cfg["task"]["target"] = _SyntheticYAIBAKITask
        cfg["task"]["dataset"] = {
            "target": _SyntheticMIMIC4Cohort,
            "n_patients": 180,
        }
        env = {
            "compute": {"device": "cpu"},
            "paths": {"output_dir": str(self.root / "hourly" / "mimic4")},
        }
        suite = RQ7BenchmarkSuite(env, [cfg], n_boot=10)
        evals = suite.run()
        for res in evals.values():
            self.assertEqual(res.status, "success", res.metadata)

        saved = load_results(self.root / "hourly")
        self.assertEqual(len(saved), 3)
        digests = {
            r.model: r.seeds["42"]["translation"]["cohort"] for r in saved
        }
        self.assertEqual(len(set(digests.values())), 1, digests)

    def test_full_six_family_synthetic_suite_and_rq7_report_handoff(self) -> None:
        out = run_rq7_synthetic_suite(
            self.root / "e2e",
            n_patients=220,
            seeds=(42, 1337),
            n_boot=15,
            epochs=1,
            batch_size=32,
            include_hourly=False,
            run_report=True,
        )
        for ev, res in out["evaluations"].items():
            self.assertEqual(
                res.status, "success", f"{ev.params}: {res.metadata}"
            )

        saved = load_results(out["results_dir"])
        # 4 tasks (yaib_mimic4_mortality, mortality, readmission, dka) x 7 models
        self.assertEqual(len(saved), 28)

        # Every task & seed shares the EXACT same cohort digest across all 7 models,
        # contains calibration & alert_rate_metrics, and leaks zero patient IDs.
        by_task_seed: dict[tuple[str, str], set[str]] = {}
        for rec in saved:
            self.assertEqual(rec.version, "synthetic")
            for seed_str, payload in rec.seeds.items():
                details = payload["translation"]
                self.assertNotIn("suppressed", details)
                self.assertIn("ECE", details["metrics"])
                self.assertIn("calibration_slope", details["metrics"])
                self.assertEqual(
                    tuple(a["rate"] for a in details["alerts"].values()),
                    RQ7_ALERT_RATES,
                )
                by_task_seed.setdefault((rec.task, seed_str), set()).add(
                    details["cohort"]
                )
        for key, digests in by_task_seed.items():
            self.assertEqual(len(digests), 1, f"Cohort mismatch on {key}: {digests}")

        for json_path in Path(out["results_dir"]).rglob("result.json"):
            self.assertNotRegex(json_path.read_text(encoding="utf-8"), r"syn_p\d+")

        report = out["report"]
        self.assertIsNotNone(report)
        self.assertTrue(report.synthetic)
        self.assertEqual(len(report.taus), 2)  # roc_auc & pr_auc on mimic4/dka
        for tau_row in report.taus:
            self.assertEqual(tau_row["task"], "mimic4/dka")
            self.assertEqual(len(tau_row["existing"]), 3)
            self.assertEqual(len(tau_row["ranks"]), 6)
            self.assertTrue(math.isfinite(tau_row["tau"]))
            self.assertIsNotNone(tau_row["lower"])
            self.assertIsNotNone(tau_row["upper"])

        report_names = {p.name for p in out["report_files"]}
        self.assertEqual(
            report_names,
            {"rq7_table.md", "rq7_table.csv", "rq7_tau.csv", "rq7_ranks.png"},
        )

        # Direct handoff into examples/clinical_tasks/rq7_report.py CLI!
        cli_report_dir = self.root / "cli_report"
        report_script = str(EXAMPLES_DIR / "rq7_report.py")
        with mock.patch.object(
            sys,
            "argv",
            [
                report_script,
                "--results",
                str(out["results_dir"]),
                "--output",
                str(cli_report_dir),
            ],
        ):
            runpy.run_path(report_script, run_name="__main__")
        self.assertIn(
            "SYNTHETIC", (cli_report_dir / "rq7_table.md").read_text(encoding="utf-8")
        )
        self.assertTrue(
            (cli_report_dir / "rq7_ranks.png").read_bytes().startswith(b"\x89PNG")
        )

    def test_rq7_benchmark_cli_synthetic_smoke(self) -> None:
        cli_out = self.root / "cli_bench"
        bench_script = str(EXAMPLES_DIR / "rq7_benchmark.py")
        with mock.patch.object(
            sys,
            "argv",
            [
                bench_script,
                "--synthetic",
                "--output",
                str(cli_out),
                "--n-patients",
                "160",
                "--seeds",
                "42",
                "--n-boot",
                "10",
                "--epochs",
                "1",
            ],
        ):
            runpy.run_path(bench_script, run_name="__main__")
        self.assertTrue((cli_out / "report" / "rq7_table.md").is_file())
        self.assertTrue((cli_out / "report" / "rq7_ranks.png").is_file())


if __name__ == "__main__":
    unittest.main()
