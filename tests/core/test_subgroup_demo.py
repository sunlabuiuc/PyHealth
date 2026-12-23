# Zhaojie Chai (ZhaojieC)
"""Contract checks for the isolated four-source demo."""

import json
import tempfile
import unittest
from pathlib import Path

from examples.subgroup_demo import (
    START,
    TASKS,
    SyntheticPatient,
    example,
    fixture,
    masked,
    write_demo,
)
from pyhealth.benchmarks.base import Evaluation
from pyhealth.benchmarks.model import ModelBenchmark, _write_json
from pyhealth.benchmarks.subgroup_events import subgroup_row


class TestDemo(unittest.TestCase):
    def test_export(self):
        missing = {TASKS[0]: "race", TASKS[1]: "ethnicity", TASKS[2]: "race"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            existing = root / "result.json"
            existing.write_text("preserve")
            dest = root / "synthetic"
            write_demo(dest)
            for path in (root, dest):
                with self.assertRaises(FileExistsError):
                    write_demo(path)
            self.assertEqual(existing.read_text(), "preserve")
            self.assertEqual(len(list(dest.iterdir())), 4)
            self.assertFalse((dest / "result.json").exists())
            for task in TASKS:
                raw = (dest / f"{task}.synthetic.json").read_text()
                for token in ("synthetic-person-", "patient_id", "stay_id", "as_of"):
                    self.assertNotIn(token, raw)
                data = json.loads(raw)
                self.assertEqual(data["version"], "synthetic-only-" + task)
                self.assertEqual(
                    data["metrics"]["sex_auroc_gap"], {"mean": 0.75, "std": 0.25}
                )
                meta = data["metadata"]
                self.assertEqual(
                    (meta["eligible"], meta["masked"], meta["observed"]["sex"]),
                    (10, 1, 8),
                )
                for seed, gap in [("7", 0.5), ("42", 1)]:
                    entry = meta["seeds"][seed]
                    self.assertEqual(entry["metrics"]["sex_auroc_gap"], gap)
                    groups = entry["synthetic_subgroups"]["groups"]
                    self.assertEqual(
                        groups["sex"]["counts"], {"F": 4, "M": 4, "unknown": 2}
                    )
                    for name in ("age_group", "race", "ethnicity", "sex"):
                        self.assertEqual(
                            groups[name]["scores"] is None, name == missing.get(task)
                        )
                        self.assertEqual(sum(groups[name]["counts"].values()), 10)

    def test_local_harness_round_trip(self):
        """Exercise the native reader in disposable storage only."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "subgroups"
            for task in TASKS:
                record = example(task)
                version = record["version"]
                self.assertTrue(record["metadata"]["synthetic"])
                self.assertTrue(version.startswith("synthetic-only-"))
                model = {"id": "fixture", "version": version}
                spec = {"task": {"id": task}, "models": [model]}
                store = ModelBenchmark({}, [spec])
                key = {"task_id": task, "model_id": model["id"], "version": version}
                ev = Evaluation(key)
                path = store.run_output_dir(ev, root) / "result.json"
                self.assertEqual(path, root / task / model["id"] / "result.json")
                _write_json(path, record)
                self.assertIsNone(
                    store.saved(Evaluation(dict(key, version="stale")), root)
                )
                scores = store.saved(ev, root).metrics
                self.assertEqual(scores["worst_auc__sex"], {"mean": 0.25, "std": 0.25})
                self.assertEqual(scores["sex_auroc_gap"], {"mean": 0.75, "std": 0.25})

    def test_mask_before_metrics(self):
        row, _, key = fixture(TASKS[0], 0)
        kept = dict(row, observed=True)
        pad = dict(row, observed=False, stay_id="padded")
        preds = [dict(key, stay_id="padded", prob=None), dict(key, prob=0.2)]
        self.assertEqual(masked(iter([kept, pad]), preds), ([kept], [preds[1]]))
        for bad in (
            preds[1:],
            preds + preds[:1],
            [dict(preds[0], as_of="late"), preds[1]],
        ):
            with self.assertRaises(ValueError):
                masked([kept, pad], bad)
        with self.assertRaises(ValueError):
            masked(iter([kept, dict(pad, observed=1)]), preds)

    def test_visibility(self):
        for task in TASKS:
            for i in (8, 9):
                row, mask, _ = fixture(task, i)
                self.assertIsNone(row["sex"])
                self.assertFalse(mask["sex"])

    def test_malformed_birth(self):
        p = SyntheticPatient("example")
        p.add(
            "visit_occurrence",
            START,
            visit_occurrence_id=1,
            visit_end_datetime=str(START),
        )
        p.add("person", year_of_birth=1950, month_of_birth=2, day_of_birth=31)
        row, mask = subgroup_row(
            p.build(),
            {"patient_id": "example", "visit_id": 1},
            "ReadmissionPredictionOMOP",
            available=lambda e, k: START,
            categories={},
        )
        self.assertIsNone(row["age_group"])
        self.assertFalse(mask["age_group"])
