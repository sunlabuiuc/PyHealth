"""Runs the RQ5 signal runner end to end on tiny synthetic ECGs."""

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[2]
SIGNAL = ROOT / "leaderboard" / "research" / "rq5" / "signal"
HAS_WFDB = importlib.util.find_spec("wfdb") is not None

_spec = importlib.util.spec_from_file_location("rq5_signal_run", SIGNAL / "run.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def write_ptbxl(root: Path, patients: int = 40) -> None:
    """Two ECGs per patient, folds 1 to 10, NORM or MI, 12 leads at 100 Hz."""
    fixture = ROOT / "test-resources" / "core" / "ptbxl"
    source = pd.read_csv(fixture / "ptbxl_database.csv")
    root.mkdir(parents=True)
    shutil.copy(fixture / "scp_statements.csv", root)
    rng = np.random.default_rng(0)
    beat = np.exp(-0.5 * (np.arange(-5, 6) / 1.5) ** 2)
    rows = []
    for i in range(2 * patients):
        patient, sick = i // 2, (i // 20) % 2
        rel = f"records100/00000/{i + 1:05d}_lr"
        row = source.iloc[0].to_dict()
        row.update(
            ecg_id=i + 1, patient_id=float(patient + 1), strat_fold=patient % 10 + 1,
            filename_lr=rel, filename_hr=rel,
            scp_codes="{'IMI': 100.0}" if sick else "{'NORM': 100.0}",
        )
        rows.append(row)
        signal = rng.normal(0, 0.02, (1000, 12))
        for peak in range(50, 960, 80):
            signal[peak - 5 : peak + 6] += beat[:, None] * (0.6 if sick else 1.2)
        base = root / rel
        base.parent.mkdir(parents=True, exist_ok=True)
        np.round(signal * 1000).astype("<i2").tofile(f"{base}.dat")
        lines = [f"{base.name} 12 100 1000"] + [
            f"{base.name}.dat 16 1000.0(0)/mV 16 0 0 0 0 {lead}" for lead in range(12)
        ]
        Path(f"{base}.hea").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows).to_csv(root / "ptbxl_database.csv", index=False)


class TestStatistics(unittest.TestCase):
    def test_macro_auroc_matches_sklearn_with_ties(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 2, (60, 4))
        p = np.round(rng.random((60, 4)), 1)
        self.assertAlmostEqual(
            runner.macro_auroc(y, p), roc_auc_score(y, p, average="macro")
        )

    def test_macro_auroc_leaves_out_undefined_classes(self):
        y = np.array([[0, 0], [1, 0], [0, 0], [1, 0]])
        p = np.array([[0.1, 0.5], [0.9, 0.5], [0.2, 0.5], [0.8, 0.5]])
        self.assertEqual(runner.macro_auroc(y, p), 1.0)

    def test_bootstrap_is_paired_and_groups_patients(self):
        rng = np.random.default_rng(2)
        y = rng.integers(0, 2, (80, 2))
        scores = np.clip(y + rng.normal(0, 1, y.shape), -2, 3)[None]
        patients = np.repeat(np.arange(40), 2).astype(str)
        ci = runner.bootstrap(y, scores, scores, patients, 0.7, 50)
        self.assertEqual(ci["reproduction_minus_baseline"], [0.0, 0.0])
        low, high = ci["reproduction"]
        self.assertLess(low, runner.macro_auroc(y, scores[0]))
        self.assertGreater(high, runner.macro_auroc(y, scores[0]))


@unittest.skipUnless(HAS_WFDB, "wfdb not installed")
class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        write_ptbxl(self.tmp / "data")
        spec = yaml.safe_load(
            (SIGNAL / "heartlang_ptbxl_superdiagnostic.yaml").read_text(encoding="utf-8")
        )
        spec["controls"]["seeds"] = [0, 1]
        spec["reproduction"]["params"].update(
            pretrained=False, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=16
        )
        spec["training"].update(epochs=3, warmup_epochs=1, batch_size=16)
        spec["baseline"]["training"].update(max_epochs=2, learning_rates=[0.001, 0.003])
        self.spec = spec

    def test_run_scores_both_models_on_the_official_folds(self):
        out = self.tmp / "out"
        seen = []
        original = runner.official_folds

        def record(dataset, split):
            seen.append(original(dataset, split))
            return seen[-1]

        with mock.patch.object(runner, "official_folds", record):
            result = runner.run(self.spec, self.tmp / "data", out, draws=20, commit="test")

        self.assertEqual(result["samples"], {"train": 64, "validation": 8, "test": 8})
        self.assertEqual(result["patients"], {"train": 32, "validation": 4, "test": 4})
        self.assertEqual([len(part) for part in seen[0].subjects], [32, 4, 4])
        saved = json.loads((out / "result.json").read_text())
        for role in ("reproduction", "baseline"):
            self.assertEqual(len(saved[role]["per_seed"]), 2)
        self.assertEqual(saved["reported"], 0.8752)
        self.assertNotIn("patient_id", json.dumps(saved))

        # The saved predictions give the reported means again.
        with np.load(out / "predictions.npz") as data:
            for role, key in (("reproduction", "port"), ("baseline", "gru")):
                scores = [runner.macro_auroc(data["y_true"], p) for p in data[key]]
                self.assertAlmostEqual(np.mean(scores), saved[role]["mean"], places=5)
            self.assertEqual(len(set(data["patients"])), 4)

    def test_other_splits_are_refused(self):
        self.spec["controls"]["split"]["strategy"] = "subject_folds"
        with self.assertRaisesRegex(ValueError, "official_folds"):
            runner.run(self.spec, self.tmp / "data", self.tmp / "out")


if __name__ == "__main__":
    unittest.main()
