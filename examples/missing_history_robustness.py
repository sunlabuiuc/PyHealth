# Author: Yuzhe Zhao
# Description: Runnable RQ4 missing-history robustness benchmark protocol (BTY-100).

"""Command-line runner for the RQ4 missing-history robustness protocol (BTY-100).

Runs :class:`~pyhealth.benchmarks.MissingHistoryBenchmark` across 0% and
10%--50% missing patient history without retraining, fitting feature
processors on each seed's training split only and reporting clean and
missing-history curves with Kendall's tau-b rank correlations (Kendall, 1945,
https://doi.org/10.1093/biomet/33.3.239).

Built-in suites (runnable from a clean checkout without credentialed data):
    1. ``synthetic`` (``synthetic_missing_history/multimodal_missing_history``):
       240-patient longitudinal EHR cohort combining nested diagnosis/procedure
       visit histories, continuous vital-sign time series, and static
       demographics across ``MLP``, ``RNN``, ``Transformer`` (Vaswani et al.,
       2017, https://arxiv.org/abs/1706.03762), and ``RETAIN`` (Choi et al.,
       2016, https://arxiv.org/abs/1608.05745).
    2. ``mimic3demo`` (``mimic3_demo/readmission_mimic3``): 30-day readmission
       prediction on the bundled open MIMIC-III demo cohort (Johnson et al.,
       2016, https://doi.org/10.1038/sdata.2016.35) under the same models,
       patient splits, and seeds.

Any PyHealth leaderboard YAML can also be run via ``--task-yaml
leaderboard/model/yaib_mimic4_mortality.yaml --env leaderboard/model/env.yaml``.

Usage:
    python examples/missing_history_robustness.py \
        --output-dir leaderboard/research/rq4
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from pyhealth.benchmarks import (
    MISSING_HISTORY_RATES,
    MISSING_HISTORY_SEEDS,
    MissingHistoryBenchmark,
    format_mask_rate_tag,
)
from pyhealth.tasks import BaseTask

REPO_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_DATASET_CONFIG = """version: "1.0"
tables:
  visits:
    file_path: "visits.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "visit_id"
      - "conditions"
      - "procedures"
      - "demographics"
  vitals:
    file_path: "vitals.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "hr"
      - "lactate"
  outcomes:
    file_path: "outcomes.csv"
    patient_id: "patient_id"
    timestamp: "timestamp"
    attributes:
      - "outcome"
"""


class SyntheticMultimodalOutcomeTask(BaseTask):
    """Predicts post-window clinical decompensation at observation-window end.

    Prediction time is the timestamp of each patient's ``outcomes`` record
    (strictly after the final longitudinal visit and vital-sign observation).
    All model inputs (``conditions``, ``procedures``, 6-hour ``vitals``, and
    baseline ``demographics``) are restricted to events strictly before the
    prediction time.
    """

    def __init__(self) -> None:
        self.task_name = "multimodal_missing_history"
        self.input_schema = {
            "conditions": "nested_sequence",
            "procedures": "nested_sequence",
            "vitals": (
                "timeseries",
                {
                    "sampling_rate": timedelta(hours=6),
                    "impute_strategy": "zero",
                    "normalization": "zscore",
                },
            ),
            "demographics": "multi_hot",
        }
        self.output_schema = {"outcome": "binary"}
        super().__init__()

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        outcome_events = patient.get_events("outcomes")
        if not outcome_events:
            return []
        pred_time = outcome_events[-1]["timestamp"]
        visit_events = [
            ev
            for ev in patient.get_events("visits")
            if ev["timestamp"] < pred_time
        ]
        vital_events = [
            ev
            for ev in patient.get_events("vitals")
            if ev["timestamp"] < pred_time
        ]
        if not visit_events or not vital_events:
            return []
        cond_seq = [str(ev["conditions"]).split("|") for ev in visit_events]
        proc_seq = [str(ev["procedures"]).split("|") for ev in visit_events]
        demographics = str(visit_events[0]["demographics"]).split("|")
        outcome = int(outcome_events[-1]["outcome"])
        timestamps = [ev["timestamp"] for ev in vital_events]
        values = np.asarray(
            [[float(ev["hr"]), float(ev["lactate"])] for ev in vital_events],
            dtype=np.float32,
        )
        return [
            {
                "patient_id": patient.patient_id,
                "conditions": cond_seq,
                "procedures": proc_seq,
                "vitals": (timestamps, values),
                "demographics": demographics,
                "outcome": outcome,
            }
        ]


def write_synthetic_multimodal_ehr(
    root: Path, n_patients: int = 240, cohort_seed: int = 2026
) -> None:
    """Writes a deterministic longitudinal EHR cohort (visits, vitals, outcomes).

    Samples five patient profiles (``control``, single-event ``sparse_dx``,
    ``sparse_pr``, ``sparse_vital``, and two-visit ``ordered_cascade``) with
    mild age-group correlation and single-code / reversed-order hard negatives
    among controls so models relying on distinct historical cues degrade at
    different rates under test-time history removal.
    """
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cohort_seed)
    visit_rows = [
        "patient_id,timestamp,visit_id,conditions,procedures,demographics"
    ]
    vital_rows = ["patient_id,timestamp,hr,lactate"]
    outcome_rows = ["patient_id,timestamp,outcome"]
    noise_dx = [f"DX_BG_{i:02d}" for i in range(5)]
    noise_pr = [f"PR_BG_{i:02d}" for i in range(4)]
    base_dt = datetime(2024, 1, 1, 8, 0, 0)
    profiles = (
        "control",
        "sparse_dx",
        "sparse_pr",
        "sparse_vital",
        "ordered_cascade",
    )
    profile_probs = (0.50, 0.13, 0.12, 0.12, 0.13)

    for idx in range(n_patients):
        pid = f"syn_p{idx:04d}"
        n_visits = int(rng.integers(5, 9))
        profile = str(rng.choice(profiles, p=profile_probs))
        if profile == "ordered_cascade":
            is_senior = bool(rng.random() < 0.75)
        elif profile == "control":
            is_senior = bool(rng.random() < 0.25)
        else:
            is_senior = bool(rng.random() < 0.45)
        sex_code = "SEX_F" if idx % 2 == 0 else "SEX_M"
        age_code = "AGE_65_PLUS" if is_senior else "AGE_ADULT"
        demo_str = f"{sex_code}|{age_code}"

        # Combine non-redundant single-event cues (each in a single modality on
        # one visit/timestep) with an ordered two-visit cascade plus single-code
        # and reversed-order hard negatives among controls.
        sig_visit = int(rng.integers(0, n_visits))
        sig_sub = int(rng.choice((0, 6)))
        ctrl_decoy = "none"
        if profile == "control":
            ctrl_decoy = str(
                rng.choice(
                    ("none", "early_only", "reversed_cascade"),
                    p=(0.64, 0.18, 0.18),
                )
            )
            prob = 0.05 if is_senior else 0.02
        else:
            prob = 0.95
        outcome = int(rng.random() < prob)

        for v_idx in range(n_visits):
            v_dt = base_dt + timedelta(hours=12 * v_idx)
            ts = v_dt.strftime("%Y-%m-%d %H:%M:%S")
            conds = [str(rng.choice(noise_dx))]
            procs = [str(rng.choice(noise_pr))]
            hr = float(rng.normal(74.0, 4.5))
            lac = float(rng.normal(1.1, 0.18))
            if profile == "sparse_dx" and v_idx == sig_visit:
                conds.append("DX_ACUTE_DECOMP")
            elif profile == "sparse_pr" and v_idx == sig_visit:
                procs.append("PR_VASOPRESSOR")
            elif profile == "ordered_cascade":
                if v_idx == 0:
                    conds.append("DX_STAGE1_WARN")
                elif v_idx == n_visits - 1:
                    conds.append("DX_STAGE2_ESC")
            elif ctrl_decoy == "early_only" and v_idx == 0:
                conds.append("DX_STAGE1_WARN")
            elif ctrl_decoy == "reversed_cascade":
                if v_idx == 0:
                    conds.append("DX_STAGE2_ESC")
                elif v_idx == n_visits - 1:
                    conds.append("DX_STAGE1_WARN")
            visit_rows.append(
                f"{pid},{ts},{pid}_v{v_idx},{'|'.join(conds)},"
                f"{'|'.join(procs)},{demo_str}"
            )
            for sub in (0, 6):
                sub_ts = (v_dt + timedelta(hours=sub)).strftime("%Y-%m-%d %H:%M:%S")
                hr_step = hr + float(rng.normal(0.0, 1.8))
                lac_step = lac + float(rng.normal(0.0, 0.07))
                if (
                    profile == "sparse_vital"
                    and v_idx == sig_visit
                    and sub == sig_sub
                ):
                    hr_step += 36.0
                    lac_step += 2.30
                vital_rows.append(
                    f"{pid},{sub_ts},{hr_step:.4f},{max(0.2, lac_step):.4f}"
                )

        pred_ts = (base_dt + timedelta(hours=12 * n_visits)).strftime(
            "%Y-%m-%d %H:%M:%S"
        )
        outcome_rows.append(f"{pid},{pred_ts},{outcome}")

    (root / "visits.csv").write_text("\n".join(visit_rows) + "\n", encoding="utf-8")
    (root / "vitals.csv").write_text("\n".join(vital_rows) + "\n", encoding="utf-8")
    (root / "outcomes.csv").write_text(
        "\n".join(outcome_rows) + "\n", encoding="utf-8"
    )
    (root / "config.yaml").write_text(SYNTHETIC_DATASET_CONFIG, encoding="utf-8")


def _default_models(version: str) -> list[dict[str, Any]]:
    """Returns the shared 4-model suite evaluated under identical splits."""
    return [
        {
            "id": "mlp",
            "version": version,
            "target": "pyhealth.models.MLP",
            "params": {"embedding_dim": 32, "hidden_dim": 32},
        },
        {
            "id": "rnn",
            "version": version,
            "target": "pyhealth.models.RNN",
            "params": {"embedding_dim": 32, "hidden_dim": 32, "dropout": 0.2},
        },
        {
            "id": "transformer",
            "version": version,
            "target": "pyhealth.models.Transformer",
            "params": {"embedding_dim": 32, "heads": 2, "dropout": 0.2},
        },
        {
            "id": "retain",
            "version": version,
            "target": "pyhealth.models.RETAIN",
            "params": {"embedding_dim": 32, "dropout": 0.2},
        },
    ]


def _detect_git_sha() -> str:
    """Returns short HEAD commit SHA if inside a git repo, else 'rq4-bty100'."""
    proc = subprocess.run(
        ["git", "rev-parse", "--short=12", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    sha = proc.stdout.strip()
    return sha if proc.returncode == 0 and sha else "rq4-bty100"


def _build_builtin_tasks(
    suite: str,
    syn_dir: Path,
    seeds: list[int],
    epochs: int,
    version: str,
) -> list[dict[str, Any]]:
    """Builds task config dicts for the synthetic and/or mimic3demo suites."""
    shared_split = {
        "target": "pyhealth.datasets.PatientSplit",
        "params": {"ratios": [0.7, 0.15, 0.15], "seeds": seeds},
    }
    shared_training = {
        "batch_size": 32,
        "epochs": epochs,
        "metrics": ["roc_auc", "pr_auc", "accuracy"],
        "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 3e-3}},
        "trainer": {
            "weight_decay": 1e-4,
            "monitor": "loss",
            "monitor_criterion": "min",
            "load_best_model_at_last": True,
        },
    }
    tasks: list[dict[str, Any]] = []
    if suite in ("synthetic", "all"):
        tasks.append(
            {
                "task": {
                    "id": "multimodal_missing_history",
                    "dataset_id": "synthetic_missing_history",
                    "target": (
                        f"{SyntheticMultimodalOutcomeTask.__module__}."
                        "SyntheticMultimodalOutcomeTask"
                    ),
                    "params": {},
                    "dataset": {
                        "target": "pyhealth.datasets.BaseDataset",
                        "root": str(syn_dir),
                        "tables": ["visits", "vitals", "outcomes"],
                        "dataset_name": "SyntheticMissingHistoryEHR",
                        "config_path": str(syn_dir / "config.yaml"),
                        "num_workers": 1,
                    },
                },
                "split": shared_split,
                "training": shared_training,
                "models": _default_models(version),
            }
        )
    if suite in ("mimic3demo", "all"):
        tasks.append(
            {
                "task": {
                    "id": "readmission_mimic3",
                    "dataset_id": "mimic3_demo",
                    "target": "pyhealth.tasks.ReadmissionPredictionMIMIC3",
                    "params": {},
                    "dataset": {
                        "target": "pyhealth.datasets.MIMIC3Dataset",
                        "root": str(
                            REPO_ROOT / "test-resources" / "core" / "mimic3demo"
                        ),
                        "tables": [
                            "diagnoses_icd",
                            "procedures_icd",
                            "prescriptions",
                        ],
                        "num_workers": 1,
                    },
                },
                "split": shared_split,
                "training": shared_training,
                "models": _default_models(version),
            }
        )
    return tasks


def _fmt_stat(metrics: dict[str, Any], key: str) -> str:
    entry = metrics.get(key)
    if not isinstance(entry, dict) or entry.get("mean") is None:
        return "     n/a     "
    return f"{entry['mean']:.3f}+/-{entry['std']:.3f}"


def render_summary(
    bench: MissingHistoryBenchmark,
    results: dict[Any, Any],
    output_dir: Path,
    header_note: str,
) -> str:
    """Formats clean-to-50% curves and Kendall tau-b stability tables."""
    rate_tags = [format_mask_rate_tag(r) for r in bench.mask_rates]
    out_lines = [header_note]
    for task in bench.tasks:
        t_meta = task["task"]
        t_id = str(t_meta["id"])
        ds_id = t_meta.get("dataset_id")
        prefix = f"{ds_id}/{t_id}" if ds_id else t_id
        metric = str(task["training"]["metrics"][0])
        cols = ["Model       ", f"Clean {metric.upper():<7}"] + [
            f"Mask {tag:<8}" for tag in rate_tags
        ] + ["AU-Curve     ", "MeanDrop     "]
        sep = "-" * (len(" | ".join(cols)))
        smoke_note = (
            " [smoke test: 2 test patients/seed]"
            if ds_id == "mimic3_demo"
            else ""
        )
        out_lines.extend(
            ["", f"Task: {prefix} (primary metric: {metric}){smoke_note}", sep]
        )
        out_lines.append(" | ".join(cols))
        out_lines.append(sep)
        for model in task["models"]:
            m_id = str(model["id"])
            match = next(
                res
                for ev, res in results.items()
                if ev.params["task_id"] == t_id
                and ev.params.get("dataset_id") == ds_id
                and ev.params["model_id"] == m_id
            )
            if match.status != "success":
                out_lines.append(f"{m_id:<12} | FAILED: {match.metadata}")
                continue
            met = match.metrics
            row = [f"{m_id:<12}", _fmt_stat(met, metric)]
            for tag in rate_tags:
                row.append(_fmt_stat(met, f"{metric}__mask_{tag}"))
            row.append(_fmt_stat(met, f"{metric}__au_missing_curve"))
            row.append(_fmt_stat(met, f"{metric}__mean_drop"))
            out_lines.append(" | ".join(row))
        out_lines.append(sep)
        stab_path = bench.task_output_dir(task, output_dir) / "rank_stability.json"
        if stab_path.is_file():
            stab_all = json.loads(stab_path.read_text(encoding="utf-8"))
            vs_clean = stab_all.get("metrics", {}).get(metric, {}).get("vs_clean", {})
            tau_parts = []
            for crit, info in vs_clean.items():
                tau = info.get("kendall_tau_b")
                inv = info.get("n_discordant", 0)
                tot = info.get("n_pairs", 0)
                t_str = f"{tau:+.3f}" if isinstance(tau, (int, float)) else "n/a"
                tau_parts.append(f"{crit}: tau_b={t_str} (inv={inv}/{tot})")
            out_lines.append("Kendall tau-b vs clean -> " + "; ".join(tau_parts))
    return "\n".join(out_lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("leaderboard/research/rq4"),
        help="Directory for aggregate result.json and rank_stability.json files.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=None,
        help="Optional path to write the formatted summary table.",
    )
    parser.add_argument(
        "--suite",
        choices=("synthetic", "mimic3demo", "all"),
        default="all",
        help="Built-in suite to run when --task-yaml is omitted (default: all).",
    )
    parser.add_argument(
        "--task-yaml",
        type=Path,
        nargs="*",
        default=None,
        help="Optional ModelBenchmark task YAML file(s) to evaluate.",
    )
    parser.add_argument(
        "--env",
        type=Path,
        default=None,
        help="Optional env.yaml file used with --task-yaml.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="PatientSplit seeds (default: 42 1337 2024 on built-in suites).",
    )
    parser.add_argument(
        "--mask-rates",
        type=float,
        nargs="+",
        default=list(MISSING_HISTORY_RATES),
        help="Positive missing-history rates in (0, 1] (default: 0.1..0.5).",
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--n-patients", type=int, default=240)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--save-artifacts",
        action="store_true",
        help="Also write per-seed checkpoints and split.json files.",
    )
    return parser.parse_args()


def _format_header(
    tasks: list[dict[str, Any]], mask_rates: tuple[float, ...], version: str
) -> str:
    seeds_list = [
        tuple(t.get("split", {}).get("params", {}).get("seeds", ()))
        for t in tasks
    ]
    epochs_list = [t.get("training", {}).get("epochs") for t in tasks]
    seeds_str = (
        str(list(seeds_list[0]))
        if seeds_list and len(set(seeds_list)) == 1
        else "per-task"
    )
    epochs_str = (
        str(epochs_list[0])
        if epochs_list and len(set(epochs_list)) == 1
        else "per-task"
    )
    return (
        f"RQ4 Missing-History Robustness Benchmark (seeds={seeds_str}, "
        f"epochs={epochs_str}, rates={list(mask_rates)}, commit={version})"
    )


def main() -> None:
    args = parse_args()
    version = _detect_git_sha()
    output_dir = args.output_dir.resolve()
    with tempfile.TemporaryDirectory(prefix="pyhealth_rq4_") as tmp:
        tmp_path = Path(tmp)
        syn_dir = tmp_path / "synthetic_ehr"
        cache_dir = tmp_path / "cache"
        if args.task_yaml:
            tasks = [
                yaml.safe_load(p.read_text(encoding="utf-8")) for p in args.task_yaml
            ]
            for task_cfg in tasks:
                if args.seeds is not None:
                    task_cfg.setdefault("split", {}).setdefault("params", {})[
                        "seeds"
                    ] = list(args.seeds)
                if args.epochs is not None:
                    task_cfg.setdefault("training", {})["epochs"] = args.epochs
            env = (
                yaml.safe_load(args.env.read_text(encoding="utf-8"))
                if args.env is not None
                else {}
            )
            compute = env.setdefault("compute", {})
            if args.device is not None:
                compute["device"] = args.device
            else:
                compute.setdefault("device", "cpu")
            paths = env.setdefault("paths", {})
            paths.setdefault("input_dir", str(REPO_ROOT))
            paths.setdefault("cache_dir", str(cache_dir))
            paths["output_dir"] = str(output_dir)
        else:
            seeds = (
                list(args.seeds)
                if args.seeds is not None
                else list(MISSING_HISTORY_SEEDS)
            )
            epochs = args.epochs if args.epochs is not None else 15
            device = args.device if args.device is not None else "cpu"
            if args.suite in ("synthetic", "all"):
                write_synthetic_multimodal_ehr(syn_dir, n_patients=args.n_patients)
            tasks = _build_builtin_tasks(
                args.suite, syn_dir, seeds, epochs, version
            )
            env = {
                "compute": {"device": device},
                "paths": {
                    "input_dir": str(REPO_ROOT),
                    "cache_dir": str(cache_dir),
                    "output_dir": str(output_dir),
                },
                "dev": False,
            }
        if env["compute"]["device"] == "cpu" and "OMP_NUM_THREADS" not in os.environ:
            torch.set_num_threads(1)
        bench = MissingHistoryBenchmark(
            env=env,
            tasks=tasks,
            mask_rates=args.mask_rates,
            save_artifacts=args.save_artifacts,
        )
        results = bench.run()
        failed = [ev for ev, res in results.items() if res.status != "success"]
        if failed:
            raise RuntimeError(f"{len(failed)} evaluation(s) failed: {failed}")
        header = _format_header(tasks, bench.mask_rates, version)
        summary_text = render_summary(bench, results, output_dir, header)
        print(summary_text)
        if args.summary_out is not None:
            args.summary_out.parent.mkdir(parents=True, exist_ok=True)
            args.summary_out.write_text(summary_text, encoding="utf-8")


if __name__ == "__main__":
    main()
