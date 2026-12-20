# Author: Junwei He
# Description: Runnable RQ1 label-efficiency protocol example on synthetic EHR data (BTY-81).

"""Self-contained example of the RQ1 label-efficiency benchmark protocol.

Generates a synthetic 50-patient EHR dataset (40 training, 5 validation, and
5 test patients under ``PatientSplit`` 0.8/0.1/0.1), evaluates ``MLP`` and
``RNN`` across the five RQ1 training-patient fractions (1%, 5%, 10%, 25% and
100%) over two seeds (42 and 1337), verifies that validation/test splits are
invariant and training subsets are nested per seed, and prints a summary table.

Usage:
    python examples/label_efficiency_protocol.py
"""

import json
import tempfile
from pathlib import Path

from pyhealth.benchmarks import (
    LABEL_EFFICIENCY_FRACTIONS,
    LabelEfficiencyBenchmark,
    format_fraction_tag,
)
from pyhealth.datasets import PatientSplit
from pyhealth.tasks import BaseTask

DATASET_CONFIG = """version: "1.0"
tables:
  events:
    file_path: "events.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "visit_id"
      - "codes"
      - "label"
"""


class SyntheticOutcomeTask(BaseTask):
    """Binary clinical outcome prediction from synthetic diagnosis code sequences."""

    def __init__(self) -> None:
        self.task_name = "synthetic_label_efficiency_outcome"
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


def write_synthetic_ehr(root: Path, n_patients: int = 50) -> list[str]:
    """Writes a deterministic 50-patient synthetic EHR CSV and dataset YAML."""
    root.mkdir(parents=True, exist_ok=True)
    patient_ids = [f"patient_{idx:03d}" for idx in range(n_patients)]
    rows = ["patient_id,timestamp,visit_id,codes,label"]
    for idx, pid in enumerate(patient_ids):
        cohort_code = f"COHORT_{idx % 5}"
        # Visit 0: negative outcome
        neg_codes = f"DX_COMMON|DX_STABLE|{cohort_code}"
        rows.append(f"{pid},2024-01-01 08:00:00,{pid}_v0,{neg_codes},0")
        # Visit 1: positive outcome
        pos_codes = f"DX_COMMON|DX_ACUTE_RISK|{cohort_code}"
        rows.append(f"{pid},2024-01-02 08:00:00,{pid}_v1,{pos_codes},1")

    (root / "events.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    (root / "config.yaml").write_text(DATASET_CONFIG, encoding="utf-8")
    return patient_ids


def main() -> None:
    seeds = [42, 1337]
    ratios = [0.8, 0.1, 0.1]
    model_ids = ["mlp", "rnn"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        data_dir = tmp_path / "data"
        cache_dir = tmp_path / "cache"
        output_dir = tmp_path / "outputs"
        patient_ids = write_synthetic_ehr(data_dir, n_patients=50)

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
                "id": "synthetic_mortality",
                "target": f"{SyntheticOutcomeTask.__module__}.SyntheticOutcomeTask",
                "params": {},
                "dataset": {
                    "target": "pyhealth.datasets.BaseDataset",
                    "root": "data",
                    "tables": ["events"],
                    "dataset_name": "SyntheticEHR",
                    "config_path": str(data_dir / "config.yaml"),
                    "num_workers": 1,
                },
            },
            "split": {
                "target": "pyhealth.datasets.PatientSplit",
                "params": {
                    "ratios": ratios,
                    "seeds": seeds,
                },
            },
            "training": {
                "batch_size": 16,
                "epochs": 3,
                "metrics": ["roc_auc", "pr_auc", "accuracy"],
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
                    "version": "example-v1",
                    "target": "pyhealth.models.MLP",
                    "params": {"embedding_dim": 16, "hidden_dim": 16},
                },
                {
                    "id": "rnn",
                    "version": "example-v1",
                    "target": "pyhealth.models.RNN",
                    "params": {"embedding_dim": 16, "hidden_dim": 16},
                },
            ],
        }

        bench = LabelEfficiencyBenchmark(
            env=env,
            tasks=[task_cfg],
            fractions=LABEL_EFFICIENCY_FRACTIONS,
        )
        results = bench.run()

        # Verify protocol invariants across all fractions, seeds, and models.
        dummy_p2i = {pid: [i] for i, pid in enumerate(sorted(patient_ids))}
        sorted_pids = sorted(patient_ids)
        for seed in seeds:
            ref_parts = PatientSplit(ratios=ratios, seed=seed).split_indices(dummy_p2i)
            expected_val = [sorted_pids[int(i)] for i in ref_parts[1]]
            expected_test = [sorted_pids[int(i)] for i in ref_parts[2]]
            prev_train: set[str] | None = None

            for fraction in LABEL_EFFICIENCY_FRACTIONS:
                tag = f"fraction_{format_fraction_tag(fraction)}"
                splits_per_model = []
                for model_id in model_ids:
                    split_path = (
                        output_dir
                        / "synthetic_mortality"
                        / tag
                        / model_id
                        / f"seed{seed}"
                        / "split.json"
                    )
                    split_data = json.loads(split_path.read_text(encoding="utf-8"))
                    assert sorted(split_data["val"]) == sorted(expected_val)
                    assert sorted(split_data["test"]) == sorted(expected_test)
                    splits_per_model.append(set(split_data["train"]))

                    result_text = (
                        output_dir
                        / "synthetic_mortality"
                        / tag
                        / model_id
                        / "result.json"
                    ).read_text(encoding="utf-8")
                    assert "patient_" not in result_text

                assert splits_per_model[0] == splits_per_model[1]
                if prev_train is not None:
                    assert prev_train.issubset(splits_per_model[0])
                prev_train = splits_per_model[0]

        by_key = {
            (ev.params["fraction"], ev.params["model_id"]): res
            for ev, res in results.items()
        }

        print("\nRQ1 Label-Efficiency Protocol Summary (50 patients, seeds=[42, 1337])")
        print("-" * 76)
        print(
            f"{'Fraction':>8} | {'Train Pts':>9} | "
            f"{'MLP ROC-AUC':>22} | {'RNN ROC-AUC':>22}"
        )
        print("-" * 76)
        for fraction in LABEL_EFFICIENCY_FRACTIONS:
            mlp_res = by_key[(fraction, "mlp")]
            rnn_res = by_key[(fraction, "rnn")]
            assert mlp_res.status == "success"
            assert rnn_res.status == "success"
            n_train = mlp_res.metadata["seeds"]["42"]["n_train_patients"]
            n_full = mlp_res.metadata["seeds"]["42"]["n_full_train_patients"]
            mlp_auc = mlp_res.metrics["roc_auc"]
            rnn_auc = rnn_res.metrics["roc_auc"]
            print(
                f"{format_fraction_tag(fraction):>8} | "
                f"{f'{n_train}/{n_full}':>9} | "
                f"{mlp_auc['mean']:.4f} +/- {mlp_auc['std']:.4f}     | "
                f"{rnn_auc['mean']:.4f} +/- {rnn_auc['std']:.4f}"
            )
        print("-" * 76)


if __name__ == "__main__":
    main()
