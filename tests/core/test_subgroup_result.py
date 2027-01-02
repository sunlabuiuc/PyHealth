# Zhaojie Chai (ZhaojieC)
"""Synthetic checks of the score-to-result boundary."""

import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

from pyhealth.benchmarks.base import Result
from pyhealth.benchmarks.model import ModelBenchmark, _write_json
from pyhealth.benchmarks.subgroup_events import subgroup_row
from pyhealth.benchmarks.subgroup_result import METRIC, with_sex_auroc_gap

POLICY = {"groups": ("A", "B"), "min_patients_per_class": 2, "max_unknown": 0.2}


def base():
    seeds = {k: {"metrics": {"other": 1.0}} for k in ("7", "42")}
    seeds["7"]["selected_config"] = {"width": 2}
    return Result("success", {"other": {"mean": 1.0, "std": 0.0}}, {"seeds": seeds})


def run(seed, threshold):
    rows, preds = [], []
    for i, group in enumerate(["A"] * 4 + ["B"] * 4 + [None] * 2):
        key = {"patient_id": f"private-{i}", "stay_id": str(i), "as_of": "hour-24"}
        y = i % 2
        p = float(y)
        if seed == 7 and group == "B":
            p = 0.5
        if seed == 42 and group == "A":
            p = float(1 - y)
        rows.append(dict(key, label=y, sex=group))
        preds.append(dict(key, prob=p))
    return seed, rows, preds[::-1], threshold


def augment(runs, **options):
    return with_sex_auroc_gap(base(), runs, **{**POLICY, **options})


def write_example(path):
    result = augment([run(42, 0.8), run(7, 0.3)])
    _write_json(
        path,
        {
            "version": "synthetic-v1",
            "metrics": result.metrics,
            "metadata": result.metadata,
        },
    )


class TestGap(unittest.TestCase):
    def test_saved_and_version(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = {
                "task": {"id": "toy"},
                "models": [{"id": "m", "version": "synthetic-v1"}],
            }
            bench = ModelBenchmark({}, [task])
            ev = next(iter(bench.run_configs))
            path = bench.run_output_dir(ev, root) / "result.json"
            write_example(path)
            data = json.loads(path.read_text())
            self.assertNotIn("private-", json.dumps(data, allow_nan=False))
            self.assertEqual(set(data), {"version", "metrics", "metadata"})
            got = bench.saved(ev, root)
            self.assertEqual(got.metrics["worst_auc__sex"]["mean"], 0.25)
            self.assertEqual(got.metrics[METRIC], {"mean": 0.75, "std": 0.25})
            self.assertEqual(got.metadata["seeds"]["7"]["metrics"][METRIC], 0.5)
            self.assertEqual(got.metadata["seeds"]["42"]["metrics"][METRIC], 1)
            self.assertEqual(
                got.metadata["seeds"]["7"]["selected_config"], {"width": 2}
            )
            _write_json(path, dict(data, version="stale"))
            self.assertIsNone(bench.saved(ev, root))

    def test_c206_sidecars(self):
        seed, rows, preds, threshold = run(7, 0.8)
        for r in rows:
            event = SimpleNamespace(
                event_type="patient",
                attr_dict={"patientunitstayid": r["stay_id"], "gender": r.pop("sex")},
            )
            patient = SimpleNamespace(
                patient_id=r["patient_id"], get_events=lambda event_type, e=event: [e]
            )
            side, mask = subgroup_row(
                patient,
                r,
                "YAIBMortalityEICU",
                available=lambda e, f: timedelta(0),
                categories={("patient", "gender", k): k for k in ("A", "B")},
            )
            self.assertEqual(mask["sex"], side["sex"] is not None)
            r.update(side)
        got = augment([(seed, rows, preds, threshold), run(42, 0.2)])
        self.assertEqual(got.metrics[METRIC], {"mean": 0.75, "std": 0.25})

    def test_minimum_is_separate_from_gap(self):
        # Equal gaps need not imply equal performance at the low end.
        stats = augment([run(7, 0.3), run(42, 0.8)])
        name = "worst_auc__sex"
        self.assertEqual(stats.metrics[name], {"mean": 0.25, "std": 0.25})
        self.assertEqual(stats.metrics[METRIC], {"mean": 0.75, "std": 0.25})
        self.assertEqual(stats.metadata["seeds"]["42"]["metrics"][name], 0.0)
        for positive in (False, True):
            runs = [run(7, 0.1), run(42, 0.9)]
            for _, samples, predictions, _ in runs:
                for sample, pred in zip(samples, reversed(predictions)):
                    pred["prob"] = float(positive == bool(sample["label"]))
            summary = augment(runs).metrics
            self.assertEqual(summary[METRIC]["mean"], 0.0)
            self.assertEqual(summary[name]["mean"], float(positive))
        original = base()
        original.metrics[name] = {"mean": 0.0, "std": 0.0}
        with self.assertRaises(ValueError):
            with_sex_auroc_gap(original, runs, **POLICY)

    def test_five_positive_stays_need_five_patients(self):
        def cohort(seed):
            rows, preds = [], []
            for group in ("A", "B"):
                for i in range(5):
                    for y in (0, 1):
                        key = {
                            "patient_id": f"{group}{i}",
                            "stay_id": f"{group}{i}-{y}",
                            "as_of": "hour-24",
                        }
                        rows.append(dict(key, sex=group, label=y))
                        score = 0.5 if seed == 7 and group == "B" else float(y)
                        preds.append(dict(key, prob=score))
            return seed, rows, preds, 0.5

        runs = [cohort(7), cohort(42)]
        full = augment(runs, min_patients_per_class=5, max_unknown=0.05)
        # Move one A-positive stay to another A patient. Keep all 20 stays.
        _, rows, preds, _ = runs[0]
        for row in rows + preds:
            if row["stay_id"] == "A4-1":
                row["patient_id"] = "A3"
        short = augment(runs, min_patients_per_class=5, max_unknown=0.05)
        for name in (METRIC, "worst_auc__sex"):
            self.assertEqual(full.metadata["seeds"]["7"]["metrics"][name], 0.5)
            self.assertIn(name, full.metrics)
            self.assertIsNone(short.metadata["seeds"]["7"]["metrics"][name])
            self.assertNotIn(name, short.metrics)
        self.assertEqual(short.metadata["seeds"]["42"], full.metadata["seeds"]["42"])

    def test_unusable_seed(self):
        for fault in ("unknown", "new_group", "missing", "small", "repeat", "conflict"):
            with self.subTest(fault=fault):
                seed, rows, preds, threshold = run(7, 0.4)
                if fault == "unknown":
                    for r in rows:
                        r.pop("sex")
                elif fault in ("new_group", "missing"):
                    for r in rows[4:8]:
                        r["sex"] = "C" if fault == "new_group" else "A"
                elif fault == "small":
                    rows.pop(0)
                    preds.pop()
                else:
                    pid = rows[2 if fault == "repeat" else 4]["patient_id"]
                    rows[0]["patient_id"] = preds[-1]["patient_id"] = pid
                got = augment(
                    [(seed, rows, preds, threshold), run(42, 0.4)], max_unknown=1
                )
                self.assertNotIn("worst_auc__sex", got.metrics)
                self.assertNotIn(METRIC, got.metrics)
                self.assertIsNone(got.metadata["seeds"]["7"]["metrics"][METRIC])
                self.assertEqual(got.metadata["seeds"]["42"]["metrics"][METRIC], 1)

    def test_single_class_and_unknown_limit(self):
        a, b = run(7, 0.3), run(42, 0.5)
        self.assertNotIn(METRIC, augment([a, b], max_unknown=0.19).metrics)
        for r in a[1][:4]:
            r["label"] = 0
        with self.assertWarnsRegex(UserWarning, "single class"):
            self.assertNotIn(METRIC, augment([a, b]).metrics)

    def test_zero_gap_is_defined(self):
        runs = [run(7, 0.1), run(42, 0.9)]
        for _, samples, predictions, _ in runs:
            for sample, pred in zip(samples, reversed(predictions)):
                pred["prob"] = float(sample["label"])
        self.assertEqual(augment(runs).metrics[METRIC], {"mean": 0.0, "std": 0.0})

    def test_bad_plan_and_replay(self):
        a, b = run(7, 0.3), run(42, 0.5)
        for runs in ([a], [a, a], [a, run(55, 0.5)], [a, run(42, None)]):
            with self.assertRaises(ValueError):
                augment(runs)
        for plan in (
            {"groups": ["A", "unknown"]},
            {"groups": ["A", "A"]},
            {"min_patients_per_class": 0},
            {"max_unknown": float("nan")},
        ):
            with self.assertRaises(ValueError):
                augment([a, b], **plan)
        original = base()
        got = with_sex_auroc_gap(original, [a, b], **POLICY)
        self.assertEqual(original, base())
        with self.assertRaises(ValueError):
            with_sex_auroc_gap(got, [a, b], **POLICY)
        b[2].pop()
        with self.assertRaises(ValueError):
            augment([a, b])
