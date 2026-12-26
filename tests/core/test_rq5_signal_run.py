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
import torch
import yaml
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[2]
SIGNAL = ROOT / "leaderboard" / "research" / "rq5" / "signal"
HAS_WFDB = importlib.util.find_spec("wfdb") is not None

_spec = importlib.util.spec_from_file_location("rq5_signal_run", SIGNAL / "run.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def write_ptbxl(root: Path, patients: int = 40, rate: int = 100) -> None:
    """Two ECGs per patient, folds 1 to 10, NORM and SR or MI and PACE, 12 leads."""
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
            scp_codes="{'IMI': 100.0, 'PACE': 0.0}" if sick
            else "{'NORM': 100.0, 'SR': 0.0}",
        )
        rows.append(row)
        signal = rng.normal(0, 0.02, (1000, 12))
        for peak in range(50, 960, 80):
            signal[peak - 5 : peak + 6] += beat[:, None] * (0.6 if sick else 1.2)
        signal = signal.repeat(rate // 100, axis=0)
        base = root / rel
        base.parent.mkdir(parents=True, exist_ok=True)
        np.round(signal * 1000).astype("<i2").tofile(f"{base}.dat")
        lines = [f"{base.name} 12 {rate} {10 * rate}"] + [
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


class TestInputs(unittest.TestCase):
    def test_steps_keep_time_order_and_leads_together(self):
        x = torch.arange(2 * 3 * 7).reshape(2, 3, 7)
        steps = runner._steps(x, 2)
        self.assertEqual(steps.shape, (2, 3, 6))
        self.assertEqual(steps[0, 1].tolist(), [2, 3, 9, 10, 16, 17])

    def test_normalization_uses_the_training_part(self):
        train, test = torch.randn(50, 2, 30) * 3 + 1, torch.zeros(4, 2, 30)
        for mode in ("train", "train_per_lead"):
            scaled, other = runner._normalize([train, test], mode)
            self.assertAlmostEqual(scaled.mean().item(), 0, places=4)
            self.assertAlmostEqual(scaled.std().item(), 1, places=2)
            self.assertLess(other.max().item(), 0)

    def test_samples_do_not_share_the_whole_array(self):
        # Pickling a view stores its full base array, which made this quadratic.
        x, y = torch.randn(6, 5, 4), torch.tensor([0.0, 1.0] * 3)
        part = mock.Mock(
            output_processors={"mi": mock.Mock(label_vocab={0: 0, 1: 1})},
            output_schema={"mi": "binary"}, __len__=lambda _: 6,
            patient_to_index={str(i): [i] for i in range(6)},
        )
        with mock.patch.object(runner, "create_sample_dataset") as create:
            runner._datasets([part], [(x, y)], "steps")
        for i, sample in enumerate(create.call_args.args[0]):
            self.assertTrue(torch.equal(sample["steps"], x[i]))
            self.assertEqual(sample["steps"].untyped_storage().nbytes(), 5 * 4 * 4)

    def test_development_split_keeps_patients_whole(self):
        import polars as pl

        frame = pl.DataFrame({
            "patient_id": [str(i // 2) for i in range(200)],
            "records/strat_fold": [str(i // 2 % 10 + 1) for i in range(200)],
        })
        dataset = mock.Mock(global_event_df=frame.lazy())
        split = {"field": "strat_fold", "test": [10], "development_ecgs": 100}
        first = runner.development_split(dataset, split, 0)
        train, validation, test = map(set, first.subjects)
        self.assertEqual([len(train), len(validation), len(test)], [40, 10, 10])
        self.assertTrue(all(int(p) % 10 == 9 for p in test))
        self.assertFalse(train & validation or (train | validation) & test)
        self.assertEqual(first, runner.development_split(dataset, split, 0))
        self.assertNotEqual(first, runner.development_split(dataset, split, 1))


def small_spec(name: str) -> dict:
    """A published spec with two seeds and a short GRU baseline."""
    spec = yaml.safe_load((SIGNAL / f"{name}.yaml").read_text(encoding="utf-8"))
    spec["controls"]["seeds"] = [0, 1]
    spec["baseline"]["training"].update(max_epochs=2, learning_rates=[0.001, 0.003])
    return spec


@unittest.skipUnless(HAS_WFDB, "wfdb not installed")
class TestEndToEnd(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.spec = small_spec("heartlang_ptbxl_superdiagnostic")
        self.spec["reproduction"]["params"].update(
            pretrained=False, embed_dim=16, depth=1, heads=2, dim_head=8, mlp_dim=16
        )
        self.spec["training"].update(epochs=3, warmup_epochs=1, batch_size=16)

    def check(self, spec: dict, rate: int, classes: int) -> dict:
        write_ptbxl(self.tmp / "data", rate=rate)
        out = self.tmp / "out"
        result = runner.run(spec, self.tmp / "data", out, draws=20, commit="test")
        self.assertEqual(result["classes"], classes)
        with np.load(out / "predictions.npz") as data:
            self.assertEqual(data["port"].shape, (2, 8, classes))
            self.assertEqual(data["gru"].shape, (2, 8, classes))
            self.assertTrue(np.isfinite(data["port"]).all())
            self.assertGreater(np.abs(data["port"][0] - data["port"][1]).max(), 0)
        return result

    def test_protoecgnet(self):
        spec = small_spec("protoecgnet_ptbxl_rhythm")
        spec["reproduction"]["params"].update(proto_dim=8, base_width=4)
        spec["training"]["stages"] = dict.fromkeys(spec["training"]["stages"], 1)
        result = self.check(spec, 100, 2)
        self.assertEqual(result["samples"], {"train": 64, "validation": 8, "test": 8})

    def test_ecgresnet(self):
        spec = small_spec("ecgresnet18_ptbxl_superdiagnostic")
        spec["training"].update(max_epochs=2, validate_every=1, batch_size=32)
        result = self.check(spec, 500, 2)
        self.assertEqual(len(result["reproduction"]["best_epochs"]), 2)

    def test_taskaug(self):
        spec = small_spec("taskaug_ptbxl_mi")
        spec["controls"]["split"]["development_ecgs"] = 40
        spec["reproduction"]["params"] = {
            "kernel_size": 7, "channels": [4, 8], "blocks": [1, 1]
        }
        spec["training"].update(epochs=2, warmup_epochs=1, batch_size=16)
        result = self.check(spec, 500, 1)
        self.assertEqual(result["metric"], "roc_auc")
        self.assertEqual(result["samples"], {"train": 32, "validation": 8, "test": 8})

    def test_run_scores_both_models_on_the_official_folds(self):
        write_ptbxl(self.tmp / "data")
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
        write_ptbxl(self.tmp / "data")
        with self.assertRaisesRegex(ValueError, "official_folds"):
            runner.run(self.spec, self.tmp / "data", self.tmp / "out")


if __name__ == "__main__":
    unittest.main()
