# Author: Junwei He
# Description: Unit tests for the RQ1 label-efficiency split and benchmark protocol (BTY-81).

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from pyhealth.benchmarks import (
    LABEL_EFFICIENCY_FRACTIONS,
    LABEL_EFFICIENCY_SEEDS,
    Evaluation,
    LabelEfficiencyBenchmark,
    LabelEfficiencySplit,
    format_fraction_tag,
    subsample_patient_count,
    subsample_training_patients,
)
from pyhealth.datasets import (
    BaseDataset,
    PatientSplit,
    Split,
    SubjectSplit,
    create_sample_dataset,
)
from pyhealth.processors.base_processor import FeatureProcessor
from pyhealth.tasks import BaseTask

SYNTHETIC_CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "visit_id"
      - "codes"
      - "value"
      - "label"
"""


class MeanCenterProcessor(FeatureProcessor):
    """Test processor learning the training mean to detect preprocessing leakage."""

    learns_statistics = True

    def __init__(self) -> None:
        self.mean: float | None = None

    def fit(self, samples, field: str) -> None:
        values = [float(sample[field][0]) for sample in samples]
        self.mean = sum(values) / len(values)

    def process(self, value) -> torch.Tensor:
        assert self.mean is not None
        return torch.tensor([float(value[0]) - self.mean], dtype=torch.float32)


class LeakageAuditTask(BaseTask):
    """Task combining a vocabulary processor and a continuous mean processor."""

    def __init__(self) -> None:
        self.task_name = "label_efficiency_leakage_audit"
        self.input_schema = {"codes": "sequence", "value": MeanCenterProcessor}
        self.output_schema = {"label": "binary"}
        super().__init__()

    def __call__(self, patient):
        samples = []
        for event in patient.get_events("events"):
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": str(event["visit_id"]),
                    "codes": str(event["codes"]).split("|"),
                    "value": [float(event["value"])],
                    "label": int(event["label"]),
                }
            )
        return samples


class TinyBenchmarkTask(BaseTask):
    """Fast sequence task for end-to-end LabelEfficiencyBenchmark tests."""

    def __init__(self) -> None:
        self.task_name = "label_efficiency_tiny_benchmark"
        self.input_schema = {"codes": "sequence"}
        self.output_schema = {"label": "binary"}
        super().__init__()

    def __call__(self, patient):
        samples = []
        for event in patient.get_events("events"):
            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "visit_id": str(event["visit_id"]),
                    "codes": str(event["codes"]).split("|"),
                    "label": int(event["label"]),
                }
            )
        return samples


class TwoPartCustomSplit(Split):
    """2-part split used to verify 3-way split validation in LabelEfficiencyBenchmark."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def split_indices(self, patient_to_index):
        all_idx = sorted(i for idx_list in patient_to_index.values() for i in idx_list)
        mid = max(1, len(all_idx) // 2)
        return [
            np.array(all_idx[:mid], dtype=np.int64),
            np.array(all_idx[mid:], dtype=np.int64),
        ]

    def to_dict(self):
        return {"kind": "two_part_custom", "seed": self.seed}


def _write_synthetic_csv(
    root: Path,
    patient_ids: list[str],
    selected_5pct: set[str] | None = None,
    full_train: set[str] | None = None,
) -> None:
    """Writes synthetic events where non-selected patients can carry sentinel values."""
    root.mkdir(parents=True, exist_ok=True)
    rows = ["patient_id,timestamp,visit_id,codes,value,label"]
    for idx, pid in enumerate(patient_ids):
        if selected_5pct is not None and full_train is not None:
            if pid in selected_5pct:
                base_codes = "SAFE_A|SAFE_B"
                val0, val1 = 10.0, 12.0
            elif pid in full_train:
                base_codes = "SAFE_A|LEAK_CODE_999"
                val0, val1 = 1_000_000.0, 1_000_000.0
            else:
                base_codes = "SAFE_A|HOLDOUT_CODE_888"
                val0, val1 = -1_000_000.0, -1_000_000.0
        else:
            base_codes = f"CODE_COMMON|CODE_GRP_{idx % 4}"
            val0, val1 = 10.0 + idx, 20.0 + idx

        rows.append(f"{pid},2024-01-01 00:00:00,{pid}_v0,{base_codes}|LOW,{val0},0")
        rows.append(f"{pid},2024-01-02 00:00:00,{pid}_v1,{base_codes}|HIGH,{val1},1")

    (root / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(SYNTHETIC_CONFIG, encoding="utf-8")


class TestLabelEfficiencyHelpers(unittest.TestCase):
    def test_protocol_constants(self):
        self.assertEqual(LABEL_EFFICIENCY_FRACTIONS, (0.01, 0.05, 0.10, 0.25, 1.0))
        self.assertEqual(LABEL_EFFICIENCY_SEEDS, (42, 1337, 2024))

    def test_subsample_patient_count_exact_and_clamped(self):
        self.assertEqual(
            [subsample_patient_count(100, f) for f in LABEL_EFFICIENCY_FRACTIONS],
            [1, 5, 10, 25, 100],
        )
        self.assertEqual(
            [subsample_patient_count(1000, f) for f in LABEL_EFFICIENCY_FRACTIONS],
            [10, 50, 100, 250, 1000],
        )
        self.assertEqual(
            [subsample_patient_count(40, f) for f in LABEL_EFFICIENCY_FRACTIONS],
            [1, 2, 4, 10, 40],
        )
        self.assertEqual(subsample_patient_count(0, 0.05), 0)
        self.assertEqual(subsample_patient_count(10, 0.01, min_patients=1), 1)
        self.assertEqual(subsample_patient_count(10, 0.01, min_patients=3), 3)
        self.assertEqual(subsample_patient_count(2, 0.01, min_patients=5), 2)

    def test_format_fraction_tag_collision_free(self):
        self.assertEqual(
            [format_fraction_tag(f) for f in LABEL_EFFICIENCY_FRACTIONS],
            ["1pct", "5pct", "10pct", "25pct", "100pct"],
        )
        self.assertEqual(format_fraction_tag(0.025), "2.5pct")
        self.assertEqual(format_fraction_tag(0.005), "0.5pct")
        # 0.07 * 100.0 in IEEE-754 float is 7.000000000000001; tag must still be "7pct"
        self.assertEqual(format_fraction_tag(0.07), "7pct")

    def test_validation_rejects_bad_inputs(self):
        for bad_type in (True, False, "0.1", None):
            with self.subTest(bad_type=bad_type), self.assertRaises(TypeError):
                subsample_patient_count(100, bad_type)  # type: ignore[arg-type]
            with self.subTest(bad_type=bad_type), self.assertRaises(TypeError):
                format_fraction_tag(bad_type)  # type: ignore[arg-type]

        for bad_val in (0.0, -0.1, 1.5, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                subsample_patient_count(100, bad_val)
            with self.subTest(bad_val=bad_val), self.assertRaises(ValueError):
                LabelEfficiencySplit(fraction=bad_val)

        with self.assertRaises(TypeError):
            subsample_patient_count(True, 0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            subsample_patient_count(-1, 0.5)
        with self.assertRaises(TypeError):
            subsample_patient_count(10, 0.5, min_patients=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            subsample_patient_count(10, 0.5, min_patients=1.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            subsample_patient_count(10, 0.5, min_patients=0)


class TestLabelEfficiencySplit(unittest.TestCase):
    def setUp(self):
        # 125 patients -> 0.8/0.1/0.1 gives 100 train, 12 val, 13 test patients.
        self.patient_ids = [f"pt_{i:03d}" for i in range(125)]
        self.patient_to_index: dict[str, list[int]] = {}
        cursor = 0
        for i, pid in enumerate(self.patient_ids):
            n_visits = 1 + (i % 3)
            self.patient_to_index[pid] = list(range(cursor, cursor + n_visits))
            cursor += n_visits
        self.index_to_patient = {
            idx: pid
            for pid, indices in self.patient_to_index.items()
            for idx in indices
        }

    def _patients_in_part(self, indices: np.ndarray) -> set[str]:
        return {self.index_to_patient[int(i)] for i in indices}

    def test_exact_counts_on_125_patients(self):
        expected_train_counts = [1, 5, 10, 25, 100]
        for fraction, expected in zip(
            LABEL_EFFICIENCY_FRACTIONS, expected_train_counts
        ):
            split = LabelEfficiencySplit(
                ratios=(0.8, 0.1, 0.1), fraction=fraction, seed=42
            )
            train_idx, val_idx, test_idx = split.split_indices(self.patient_to_index)
            self.assertEqual(len(self._patients_in_part(train_idx)), expected)
            self.assertEqual(len(self._patients_in_part(val_idx)), 12)
            self.assertEqual(len(self._patients_in_part(test_idx)), 13)
            # Every selected patient keeps all of their visits, and parts are disjoint.
            train_pts = self._patients_in_part(train_idx)
            val_pts = self._patients_in_part(val_idx)
            test_pts = self._patients_in_part(test_idx)
            self.assertFalse(train_pts & val_pts)
            self.assertFalse(train_pts & test_pts)
            self.assertFalse(val_pts & test_pts)
            expected_sample_count = sum(
                len(self.patient_to_index[p]) for p in train_pts
            )
            self.assertEqual(len(train_idx), expected_sample_count)

    def test_val_and_test_invariance_and_nested_subsamples_across_seeds(self):
        reversed_p2i = dict(reversed(list(self.patient_to_index.items())))
        subsets_at_10pct: list[set[str]] = []

        for seed in LABEL_EFFICIENCY_SEEDS:
            ref_split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=seed)
            ref_train, ref_val, ref_test = ref_split.split_indices(
                self.patient_to_index
            )
            prev_train_patients: set[str] | None = None

            for fraction in LABEL_EFFICIENCY_FRACTIONS:
                split = LabelEfficiencySplit(
                    ratios=(0.8, 0.1, 0.1), fraction=fraction, seed=seed
                )
                train_idx, val_idx, test_idx = split.split_indices(
                    self.patient_to_index
                )
                # Dictionary insertion order must never change any part.
                rev_parts = split.split_indices(reversed_p2i)
                for a, b in zip((train_idx, val_idx, test_idx), rev_parts):
                    self.assertTrue(np.array_equal(a, b))

                # Validation and test indices are byte-for-byte identical to PatientSplit.
                self.assertTrue(np.array_equal(val_idx, ref_val))
                self.assertTrue(np.array_equal(test_idx, ref_test))

                curr_train_patients = self._patients_in_part(train_idx)
                if prev_train_patients is not None:
                    self.assertTrue(prev_train_patients < curr_train_patients)
                prev_train_patients = curr_train_patients

                if fraction == 0.10:
                    subsets_at_10pct.append(curr_train_patients)
                if fraction == 1.0:
                    self.assertTrue(np.array_equal(train_idx, ref_train))
                    self.assertEqual(split.to_dict(), ref_split.to_dict())

        # Different seeds select distinct training subsets.
        self.assertNotEqual(subsets_at_10pct[0], subsets_at_10pct[1])
        self.assertNotEqual(subsets_at_10pct[1], subsets_at_10pct[2])

    def test_split_parameter_validation(self):
        with self.assertRaises(TypeError):
            LabelEfficiencySplit(ratios="0.8,0.2")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LabelEfficiencySplit(ratios=(True, 0.0))  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LabelEfficiencySplit(ratios=(0.8,))
        with self.assertRaises(ValueError):
            LabelEfficiencySplit(ratios=(0.8, -0.1, 0.3))
        with self.assertRaises(ValueError):
            LabelEfficiencySplit(ratios=(0.8, float("nan"), 0.2))
        with self.assertRaises(ValueError):
            LabelEfficiencySplit(ratios=(0.5, 0.2, 0.2))
        with self.assertRaises(TypeError):
            LabelEfficiencySplit(seed=True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            LabelEfficiencySplit(min_patients=0.5)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LabelEfficiencySplit(min_patients=0)

    def test_subsample_training_patients_helper(self):
        samples = [
            {
                "patient_id": f"pt_{i:02d}",
                "visit_id": f"v_{i}_{v}",
                "x": [float(i + v)],
                "y": (i + v) % 2,
            }
            for i in range(40)
            for v in range(2)
        ]
        ds = create_sample_dataset(
            samples=samples,
            input_schema={"x": "tensor"},
            output_schema={"y": "binary"},
        )
        prev_pts: set[str] | None = None
        for fraction, expected_pts in zip(
            LABEL_EFFICIENCY_FRACTIONS, [1, 2, 4, 10, 40]
        ):
            sub = subsample_training_patients(ds, fraction=fraction, seed=42)
            pts = set(sub.patient_to_index)
            self.assertEqual(len(pts), expected_pts)
            self.assertEqual(len(sub), expected_pts * 2)
            if prev_pts is not None:
                self.assertTrue(prev_pts <= pts)
            prev_pts = pts

        empty_ds = ds.subset([])
        empty_sub = subsample_training_patients(empty_ds, fraction=0.25, seed=42)
        self.assertEqual(len(empty_sub), 0)

        with self.assertRaises(TypeError):
            subsample_training_patients(object(), fraction=0.5)  # type: ignore[arg-type]


class TestLabelEfficiencyNoLeakage(unittest.TestCase):
    def test_processors_fit_only_on_subsampled_training_patients_and_share_100pct_cache(
        self,
    ):
        patient_ids = [f"pt_{i:03d}" for i in range(40)]
        dummy_p2i = {pid: [i] for i, pid in enumerate(patient_ids)}

        split_5 = LabelEfficiencySplit(ratios=(0.8, 0.1, 0.1), fraction=0.05, seed=42)
        split_100 = LabelEfficiencySplit(ratios=(0.8, 0.1, 0.1), fraction=1.0, seed=42)
        patient_split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=42)

        selected_5_pts = {
            patient_ids[int(i)] for i in split_5.split_indices(dummy_p2i)[0]
        }
        full_train_pts = {
            patient_ids[int(i)] for i in split_100.split_indices(dummy_p2i)[0]
        }
        self.assertEqual(len(selected_5_pts), 2)
        self.assertEqual(len(full_train_pts), 32)
        self.assertTrue(selected_5_pts < full_train_pts)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            cache_dir = tmp_path / "cache"
            _write_synthetic_csv(
                data_dir,
                patient_ids,
                selected_5pct=selected_5_pts,
                full_train=full_train_pts,
            )
            dataset = BaseDataset(
                root=str(data_dir),
                tables=["events"],
                dataset_name="LeakageAuditDataset",
                config_path=str(data_dir / "config.yaml"),
                cache_dir=str(cache_dir),
                num_workers=1,
            )
            task = LeakageAuditTask()

            train_5, val_5, test_5 = dataset.set_task(task, split=split_5)
            vocab_5 = train_5.input_processors["codes"].code_vocab
            self.assertIn("SAFE_A", vocab_5)
            self.assertIn("SAFE_B", vocab_5)
            # Codes from unselected 95% training patients and val/test MUST NOT leak.
            self.assertNotIn("LEAK_CODE_999", vocab_5)
            self.assertNotIn("HOLDOUT_CODE_888", vocab_5)

            # Continuous mean processor MUST ONLY reflect selected 5% patients ([10.0, 12.0] -> 11.0),
            # completely unaffected by 1e6 in unselected 95% train and -1e6 in val/test.
            self.assertAlmostEqual(
                train_5.input_processors["value"].mean, 11.0, places=6
            )
            self.assertEqual(set(train_5.patient_to_index), selected_5_pts)

            # At fraction=1.0, cache key matches PatientSplit and reuses the exact disk cache.
            self.assertEqual(split_100.to_dict(), patient_split.to_dict())
            train_100, val_100, test_100 = dataset.set_task(task, split=split_100)
            self.assertIn(
                "LEAK_CODE_999", train_100.input_processors["codes"].code_vocab
            )
            self.assertNotIn(
                "HOLDOUT_CODE_888", train_100.input_processors["codes"].code_vocab
            )

            with self.assertLogs("pyhealth.datasets.base_dataset", "INFO") as logs:
                p_train, p_val, p_test = dataset.set_task(task, split=patient_split)
            self.assertTrue(
                any("Found cached processed samples" in msg for msg in logs.output)
            )
            self.assertEqual(train_100.path, p_train.path)
            self.assertEqual(
                set(val_5.patient_to_index), set(p_val.patient_to_index)
            )
            self.assertEqual(
                set(test_5.patient_to_index), set(p_test.patient_to_index)
            )
            self.assertEqual(
                set(val_100.patient_to_index), set(p_val.patient_to_index)
            )
            self.assertEqual(
                set(test_100.patient_to_index), set(p_test.patient_to_index)
            )


class TestLabelEfficiencyBenchmark(unittest.TestCase):
    def test_end_to_end_benchmark_caching_invariance_and_privacy(self):
        patient_ids = [f"secret_pt_{i:03d}" for i in range(25)]
        seeds = [42, 1337]
        fractions = (0.05, 0.25, 1.0)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            cache_dir = tmp_path / "cache"
            output_dir = tmp_path / "out"
            _write_synthetic_csv(data_dir, patient_ids)

            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "input_dir": str(tmp_path),
                    "cache_dir": str(cache_dir),
                    "output_dir": str(output_dir),
                },
                "dev": False,
            }
            task_cfg = {
                "task": {
                    "id": "tiny_outcome",
                    "target": f"{TinyBenchmarkTask.__module__}.TinyBenchmarkTask",
                    "params": {},
                    "dataset": {
                        "target": "pyhealth.datasets.BaseDataset",
                        "root": "data",
                        "tables": ["events"],
                        "dataset_name": "TinySynthetic",
                        "config_path": str(data_dir / "config.yaml"),
                        "num_workers": 1,
                    },
                },
                "split": {
                    "target": "pyhealth.datasets.PatientSplit",
                    "params": {
                        "ratios": [0.8, 0.1, 0.1],
                        "seeds": seeds,
                    },
                },
                "training": {
                    "batch_size": 8,
                    "epochs": 1,
                    "metrics": ["roc_auc", "accuracy"],
                    "optimizer": {
                        "target": "torch.optim.Adam",
                        "params": {"lr": 0.01},
                    },
                    "trainer": {
                        "monitor": None,
                        "load_best_model_at_last": False,
                    },
                },
                "models": [
                    {
                        "id": "mlp",
                        "version": "sha-001",
                        "target": "pyhealth.models.MLP",
                        "params": {"embedding_dim": 8, "hidden_dim": 8},
                    },
                    {
                        "id": "rnn",
                        "version": "sha-001",
                        "target": "pyhealth.models.RNN",
                        "params": {"embedding_dim": 8, "hidden_dim": 8},
                    },
                ],
            }

            bench = LabelEfficiencyBenchmark(env, [task_cfg], fractions=fractions)
            self.assertEqual(bench.name, "label_efficiency")
            self.assertEqual(len(bench.run_configs), 6)

            dev_bench = LabelEfficiencyBenchmark(
                {**env, "dev": True}, [task_cfg], fractions=(0.05,)
            )
            first_ev = next(iter(dev_bench.run_configs))
            self.assertEqual(
                dev_bench.run_output_dir(first_ev, Path("out")),
                Path("out/dev/tiny_outcome/fraction_5pct/mlp"),
            )

            results = bench.run()
            self.assertEqual(len(results), 6)

            # 25 patients * 0.8 = 20 full train, 2 val, 3 test.
            # Fractions (0.05, 0.25, 1.0) -> 1, 5, 20 training patients.
            expected_counts = {0.05: 1, 0.25: 5, 1.0: 20}
            dummy_p2i = {pid: [i] for i, pid in enumerate(sorted(patient_ids))}

            for ev, res in results.items():
                self.assertEqual(res.status, "success")
                frac = ev.params["fraction"]
                self.assertEqual(res.metadata["fraction"], frac)
                self.assertIn("roc_auc", res.metrics)
                self.assertIn("accuracy", res.metrics)

                res_file = bench.run_output_dir(ev, output_dir) / "result.json"
                self.assertTrue(res_file.is_file())
                raw_text = res_file.read_text(encoding="utf-8")
                parsed = json.loads(raw_text)
                # Strict JSON check (no NaN/Infinity) and zero patient IDs in result.json.
                json.dumps(parsed, allow_nan=False)
                self.assertNotIn("secret_pt_", raw_text)
                for pid in patient_ids:
                    self.assertNotIn(pid, raw_text)

                for seed in seeds:
                    s_meta = res.metadata["seeds"][str(seed)]
                    self.assertEqual(
                        s_meta["n_train_patients"], expected_counts[frac]
                    )
                    self.assertEqual(s_meta["n_full_train_patients"], 20)
                    self.assertEqual(s_meta["n_val_patients"], 2)
                    self.assertEqual(s_meta["n_test_patients"], 3)
                    self.assertEqual(
                        s_meta["n_train_samples"], expected_counts[frac] * 2
                    )

                    ref_parts = PatientSplit(
                        ratios=(0.8, 0.1, 0.1), seed=seed
                    ).split_indices(dummy_p2i)
                    ref_val = [patient_ids[int(i)] for i in ref_parts[1]]
                    ref_test = [patient_ids[int(i)] for i in ref_parts[2]]
                    split_json = json.loads(
                        (
                            bench.run_output_dir(ev, output_dir)
                            / f"seed{seed}"
                            / "split.json"
                        ).read_text(encoding="utf-8")
                    )
                    self.assertEqual(split_json["val"], sorted(ref_val))
                    self.assertEqual(split_json["test"], sorted(ref_test))
                    self.assertEqual(len(split_json["train"]), expected_counts[frac])

            # Second run must hit saved result.json cache without retraining.
            bench_cached = LabelEfficiencyBenchmark(
                env, [task_cfg], fractions=fractions
            )
            with mock.patch.object(
                bench_cached, "_evaluate_one_fraction"
            ) as mocked_eval:
                cached_results = bench_cached.run()
            mocked_eval.assert_not_called()
            for ev in cached_results:
                self.assertEqual(cached_results[ev].metrics, results[ev].metrics)

            # Corrupting metadata["fraction"] or bumping version invalidates saved().
            target_ev = next(iter(bench.run_configs))
            target_json = bench.run_output_dir(target_ev, output_dir) / "result.json"
            tampered = json.loads(target_json.read_text(encoding="utf-8"))
            tampered["metadata"]["fraction"] = 0.99
            target_json.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertIsNone(bench.saved(target_ev, output_dir))

            tampered["metadata"]["fraction"] = "invalid"
            target_json.write_text(json.dumps(tampered), encoding="utf-8")
            self.assertIsNone(bench.saved(target_ev, output_dir))

            bump_ev = Evaluation({**target_ev.params, "version": "sha-002"})
            self.assertIsNone(bench.saved(bump_ev, output_dir))
            self.assertIsNone(bench.saved(target_ev, None))

    def test_supports_label_efficiency_split_subject_split_and_failure_isolation(self):
        patient_ids = [f"subj_{i:02d}" for i in range(12)]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            data_dir = tmp_path / "data"
            _write_synthetic_csv(data_dir, patient_ids)

            env = {
                "compute": {"device": "cpu"},
                "paths": {
                    "input_dir": str(tmp_path),
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "out"),
                },
            }
            base_task = {
                "id": "subject_task",
                "target": f"{TinyBenchmarkTask.__module__}.TinyBenchmarkTask",
                "params": {},
                "dataset": {
                    "target": "pyhealth.datasets.BaseDataset",
                    "root": "data",
                    "tables": ["events"],
                    "dataset_name": "SubjDataset",
                    "config_path": str(data_dir / "config.yaml"),
                    "num_workers": 1,
                },
            }
            training_cfg = {
                "batch_size": 8,
                "epochs": 1,
                "metrics": ["accuracy"],
                "trainer": {"monitor": None, "load_best_model_at_last": False},
            }

            # 1. Explicit SubjectSplit (8 train, 2 val, 2 test) wrapped across fractions.
            subj_task_cfg = {
                "task": base_task,
                "split": {
                    "target": f"{SubjectSplit.__module__}.SubjectSplit",
                    "params": {
                        "subjects": [
                            patient_ids[:8],
                            patient_ids[8:10],
                            patient_ids[10:],
                        ],
                        "seeds": [42],
                    },
                },
                "training": training_cfg,
                "models": [
                    {
                        "id": "mlp",
                        "version": "v1",
                        "target": "pyhealth.models.MLP",
                        "params": {"embedding_dim": 8, "hidden_dim": 8},
                    },
                    {
                        "id": "broken_model",
                        "version": "v1",
                        "target": "pyhealth.models.NoSuchModelExists",
                        "params": {},
                    },
                ],
            }
            bench = LabelEfficiencyBenchmark(
                env, [subj_task_cfg], fractions=(0.25, 1.0)
            )
            res = bench.run()
            by_pair = {
                (e.params["model_id"], e.params["fraction"]): r
                for e, r in res.items()
            }
            self.assertEqual(by_pair[("mlp", 0.25)].status, "success")
            self.assertEqual(
                by_pair[("mlp", 0.25)].metadata["seeds"]["42"]["n_train_patients"], 2
            )
            self.assertEqual(
                by_pair[("mlp", 0.25)].metadata["seeds"]["42"][
                    "n_full_train_patients"
                ],
                8,
            )
            self.assertEqual(by_pair[("mlp", 1.0)].status, "success")
            self.assertEqual(
                by_pair[("mlp", 1.0)].metadata["seeds"]["42"]["n_train_patients"], 8
            )
            self.assertEqual(by_pair[("broken_model", 0.25)].status, "failed")
            self.assertEqual(
                by_pair[("broken_model", 0.25)].metadata["error_type"], "ValueError"
            )

            # 2. Direct LabelEfficiencySplit target in task config.
            le_task_cfg = {
                "task": {**base_task, "id": "le_split_task"},
                "split": {
                    "target": "pyhealth.benchmarks.LabelEfficiencySplit",
                    "params": {"ratios": [0.8, 0.1, 0.1], "seeds": [42]},
                },
                "training": training_cfg,
                "models": [subj_task_cfg["models"][0]],
            }
            le_bench = LabelEfficiencyBenchmark(
                env, [le_task_cfg], fractions=(0.25,)
            )
            le_res = next(iter(le_bench.run().values()))
            self.assertEqual(le_res.status, "success")

            # 3. Non-3-way split returns failed Result cleanly.
            two_part_cfg = {
                "task": {**base_task, "id": "two_part_task"},
                "split": {
                    "target": f"{TwoPartCustomSplit.__module__}.TwoPartCustomSplit",
                    "params": {"seeds": [42]},
                },
                "training": training_cfg,
                "models": [subj_task_cfg["models"][0]],
            }
            two_bench = LabelEfficiencyBenchmark(
                env, [two_part_cfg], fractions=(0.5,)
            )
            two_res = next(iter(two_bench.run().values()))
            self.assertEqual(two_res.status, "failed")
            self.assertIn("3-way", two_res.metadata["error"])

    def test_benchmark_config_validation_errors(self):
        minimal_task = {
            "task": {"id": "t"},
            "models": [{"id": "m", "version": "1"}],
        }
        with self.assertRaises(TypeError):
            LabelEfficiencyBenchmark({}, [minimal_task], fractions="0.1")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LabelEfficiencyBenchmark({}, [minimal_task], fractions=())
        with self.assertRaises(ValueError):
            LabelEfficiencyBenchmark({}, [minimal_task], fractions=(0.1, 0.1))
        with self.assertRaises(ValueError):
            LabelEfficiencyBenchmark({}, [minimal_task], fractions=(0.0, 1.0))

        bad_split_target = {
            **minimal_task,
            "split": {"target": "json.JSONDecoder", "params": {"seeds": [42]}},
        }
        with self.assertRaises(TypeError):
            LabelEfficiencyBenchmark({}, [bad_split_target])

        non_str_target = {
            **minimal_task,
            "split": {"target": 123, "params": {"seeds": [42]}},
        }
        with self.assertRaises(TypeError):
            LabelEfficiencyBenchmark({}, [non_str_target])

        non_seq_seeds = {
            **minimal_task,
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.8, 0.1, 0.1], "seeds": "42"},
            },
        }
        with self.assertRaises(TypeError):
            LabelEfficiencyBenchmark({}, [non_seq_seeds])

        empty_seeds = {
            **minimal_task,
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.8, 0.1, 0.1], "seeds": []},
            },
        }
        with self.assertRaises(ValueError):
            LabelEfficiencyBenchmark({}, [empty_seeds])

        dup_seeds = {
            **minimal_task,
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {"ratios": [0.8, 0.1, 0.1], "seeds": [42, 42]},
            },
        }
        with self.assertRaises(ValueError):
            LabelEfficiencyBenchmark({}, [dup_seeds])


if __name__ == "__main__":
    unittest.main()
