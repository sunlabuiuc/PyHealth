# Author: Yuzhe Zhao
# Description: CLI runner for the RQ6 pediatric appendicitis benchmark (BTY-112).

"""Run the RQ6 Regensburg Pediatric Appendicitis benchmark (BTY-112).

Compares the clinician-recorded Alvarado score and Pediatric Appendicitis Score
(PAS) against Platt-calibrated scores, logistic regression, histogram gradient
boosting, MLP, and multi-view ultrasound / multimodal fusion models across
patient-level splits (seeds 42, 1337 and 2024).
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image

from pyhealth.benchmarks import (
    APPENDICITIS_BENCHMARK_SEEDS,
    DEFAULT_APPENDICITIS_MODELS,
    PediatricAppendicitisBenchmark,
    compute_alvarado_score,
    compute_pas_score,
)
from pyhealth.metrics.clinical import MIN_CELL
from pyhealth.tasks import APPENDICITIS_TARGETS

_DEFAULT_REAL_OUTPUT_DIR = Path("leaderboard/research/rq6")
_DEFAULT_SYNTHETIC_OUTPUT_DIR = Path("leaderboard/research/rq6_synthetic")


def build_synthetic_regensburg_cohort(
    root: Path,
    n_patients: int = 120,
    seed: int = 42,
) -> Path:
    """Write a deterministic synthetic Regensburg CSV and US views to ``root``."""
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    us_dir = root / "US_Pictures"
    us_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for idx in range(n_patients):
        us_num = 100 + idx
        is_app = int(rng.random() < 0.58)
        is_comp = int(is_app and rng.random() < 0.28)
        is_surg = int(is_app and (is_comp or rng.random() < 0.62))
        age = round(float(rng.uniform(3.0, 17.5)), 2)
        sex = "female" if int(rng.integers(0, 2)) == 1 else "male"
        mig = "yes" if rng.random() < (0.68 if is_app else 0.25) else "no"
        anor = "yes" if rng.random() < (0.65 if is_app else 0.30) else "no"
        naus = "yes" if rng.random() < (0.70 if is_app else 0.35) else "no"
        rlq = "yes" if rng.random() < (0.90 if is_app else 0.55) else "no"
        reb = "yes" if rng.random() < (0.55 if is_app else 0.20) else "no"
        cough = "yes" if rng.random() < (0.62 if is_app else 0.22) else "no"
        temp = round(
            float(rng.normal(37.9 if is_app else 37.0, 0.55)), 1
        )
        wbc = round(
            float(max(3.5, rng.normal(14.2 if is_app else 8.8, 3.1))), 2
        )
        neut_pct = round(
            float(np.clip(rng.normal(78.0 if is_app else 61.0, 9.5), 25.0, 96.0)),
            1,
        )
        neut_flag = "yes" if neut_pct >= 75.0 else "no"
        crp_mu = 52.0 if is_comp else (24.0 if is_app else 7.0)
        crp = round(
            float(max(0.5, rng.normal(crp_mu, 14.0))),
            1,
        )
        diam = round(
            float(max(3.2, rng.normal(9.4 if is_app else 5.1, 1.6))), 1
        )
        items = {
            "migratory_pain": mig,
            "loss_of_appetite": anor,
            "nausea": naus,
            "lower_right_abd_pain": rlq,
            "contralateral_rebound_tenderness": reb,
            "coughing_pain": cough,
            "body_temperature": temp,
            "wbc_count": wbc,
            "neutrophil_percentage": neut_pct,
            "neutrophilia": neut_flag,
        }
        has_us = idx % 5 != 0
        if has_us:
            for v_idx in (1, 2):
                base_int = 185 if is_app else 70
                patch = np.clip(
                    base_int + rng.integers(-35, 36, size=(24, 24, 3)),
                    0,
                    255,
                ).astype(np.uint8)
                Image.fromarray(patch).save(
                    us_dir / f"{us_num}.{v_idx} synthetic_view.png"
                )
        mgmt = (
            ("secondary surgical" if is_comp and idx % 3 == 0 else "primary surgical")
            if is_surg
            else "conservative"
        )
        diag_label = "appendicitis" if is_app else "no appendicitis"
        perit = "generalized" if is_comp else ("local" if is_app else "no")
        rows.append(
            {
                "Age": age,
                "BMI": round(float(rng.normal(18.2, 2.8)), 2),
                "Sex": sex,
                "Height": round(float(100.0 + age * 4.2), 1),
                "Weight": round(float(14.0 + age * 2.7), 1),
                "Length_of_Stay": 6.0 if is_comp else (3.5 if is_surg else 2.0),
                "Management": mgmt,
                "Severity": "complicated" if is_comp else "uncomplicated",
                "Diagnosis_Presumptive": diag_label,
                "Diagnosis": diag_label,
                "Alvarado_Score": compute_alvarado_score(items),
                "Paedriatic_Appendicitis_Score": compute_pas_score(items),
                "Appendix_on_US": "yes" if is_app else "no",
                "Appendix_Diameter": diam if has_us else np.nan,
                "Migratory_Pain": mig,
                "Lower_Right_Abd_Pain": rlq,
                "Contralateral_Rebound_Tenderness": reb,
                "Coughing_Pain": cough,
                "Nausea": naus,
                "Loss_of_Appetite": anor,
                "Body_Temperature": temp,
                "WBC_Count": wbc,
                "Neutrophil_Percentage": neut_pct,
                "Neutrophilia": neut_flag,
                "CRP": crp,
                "Peritonitis": perit,
                "US_Performed": "yes" if has_us else "no",
                "US_Number": us_num,
                "Free_Fluids": "yes" if is_comp else "no",
                "Target_Sign": "yes" if is_app else "no",
                "Perforation": "yes" if is_comp else "no",
            }
        )
    pd.DataFrame(rows).to_csv(root / "data.csv", index=False)
    return root


def _fmt_ms(metrics: dict[str, Any], key: str) -> str:
    entry = metrics.get(key)
    if not isinstance(entry, dict) or "mean" not in entry:
        return "      n/a     "
    return f"{entry['mean']:.3f}+/-{entry['std']:.3f}"


def _has_ultrasound_files(root: Path) -> bool:
    us_dir = root / "US_Pictures"
    if not us_dir.is_dir():
        return False
    return any(
        p.suffix.lower() in (".bmp", ".png", ".jpg", ".jpeg")
        for p in us_dir.rglob("*")
        if p.is_file()
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Directory with app_data.xlsx or data.csv (and optional US_Pictures/).",
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download UCI 938 data.csv into --root when missing.",
    )
    parser.add_argument(
        "--download-ultrasound",
        action="store_true",
        help="With --download, also fetch US_Pictures.zip from Zenodo.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run on a deterministic synthetic cohort instead of real data.",
    )
    parser.add_argument(
        "--synthetic-patients",
        type=int,
        default=120,
        help="Number of synthetic admissions when --synthetic is set.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=APPENDICITIS_TARGETS,
        default=list(APPENDICITIS_TARGETS),
        help="Outcome targets to evaluate.",
    )
    parser.add_argument(
        "--management-scheme",
        choices=("binary", "multiclass"),
        default="binary",
        help="Label encoding for the management target.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model IDs from DEFAULT_APPENDICITIS_MODELS.",
    )
    parser.add_argument(
        "--require-ultrasound",
        action="store_true",
        help="Restrict cohort to admissions with >= 1 ultrasound image.",
    )
    parser.add_argument(
        "--require-scores",
        action="store_true",
        help="Restrict cohort to admissions with both recorded clinical scores.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(APPENDICITIS_BENCHMARK_SEEDS),
        help="PatientSplit random seeds.",
    )
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-3)
    parser.add_argument("--max-views", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--min-count", type=int, default=MIN_CELL)
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory (defaults to leaderboard/research/rq6, or "
            "leaderboard/research/rq6_synthetic with --synthetic)."
        ),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.synthetic and args.root is None:
        raise SystemExit("Pass --root <dir> (with optional --download) or --synthetic.")
    if args.output_dir is None:
        output_dir = (
            _DEFAULT_SYNTHETIC_OUTPUT_DIR
            if args.synthetic
            else _DEFAULT_REAL_OUTPUT_DIR
        )
    else:
        output_dir = args.output_dir
        if args.synthetic and (
            output_dir.expanduser().resolve()
            == _DEFAULT_REAL_OUTPUT_DIR.resolve()
        ):
            raise SystemExit(
                "--synthetic refuses to write into leaderboard/research/rq6; "
                "pass a separate --output-dir."
            )

    with tempfile.TemporaryDirectory(prefix="pyhealth_rq6_") as tmp:
        tmp_path = Path(tmp)
        if args.synthetic:
            data_root = build_synthetic_regensburg_cohort(
                tmp_path / "synthetic_regensburg",
                n_patients=args.synthetic_patients,
            )
            cache_dir = args.cache_dir or (tmp_path / "cache")
        else:
            assert args.root is not None
            data_root = args.root
            cache_dir = args.cache_dir

        selected = list(DEFAULT_APPENDICITIS_MODELS)
        if args.models is not None:
            wanted = set(args.models)
            known = {m["id"] for m in DEFAULT_APPENDICITIS_MODELS}
            unknown = sorted(wanted - known)
            if unknown:
                raise SystemExit(f"Unknown --models IDs: {unknown}")
            selected = [m for m in selected if m["id"] in wanted]
        elif not (
            args.synthetic
            or args.download_ultrasound
            or _has_ultrasound_files(data_root)
        ):
            selected = [
                m for m in selected if not m.get("include_ultrasound", False)
            ]

        bench = PediatricAppendicitisBenchmark(
            dataset_root=data_root,
            targets=args.targets,
            models=selected,
            seeds=args.seeds,
            management_scheme=args.management_scheme,
            require_ultrasound=args.require_ultrasound,
            require_scores=args.require_scores,
            max_views=args.max_views,
            image_size=args.image_size,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            n_boot=args.n_boot,
            min_count=args.min_count,
            device=args.device,
            download=args.download,
            download_ultrasound=args.download_ultrasound,
            cohort=(
                "synthetic_regensburg"
                if args.synthetic
                else "regensburg_pediatric_appendicitis"
            ),
        )
        results = bench.run(cache_dir=cache_dir, output_dir=output_dir)

    cohort_tag = "synthetic" if args.synthetic else "regensburg_uci938"
    header = (
        f"RQ6 Pediatric Appendicitis Benchmark (cohort={cohort_tag}, "
        f"seeds={list(args.seeds)}, epochs={args.epochs}, n_boot={args.n_boot})"
    )
    rule = "-" * 116
    cols = (
        f"{'Target':<10} | {'Model':<22} | {'AUROC':<13} | {'AUPRC':<13} | "
        f"{'Brier':<13} | {'dAUROC vs Alv':<13} | {'dAUROC vs PAS':<13}"
    )
    print(header)
    print(rule)
    print(cols)
    print(rule)
    n_failed = 0
    for ev, res in results.items():
        tgt = str(ev.params["target"])
        mid = str(ev.params["model_id"])
        if res.status != "success":
            n_failed += 1
            print(f"{tgt:<10} | {mid:<22} | FAILED ({res.metadata.get('error_type')})")
            continue
        m = dict(res.metrics)
        auroc = _fmt_ms(m, "roc_auc" if "roc_auc" in m else "roc_auc_macro_ovr")
        auprc = _fmt_ms(m, "pr_auc" if "pr_auc" in m else "f1_macro")
        brier = _fmt_ms(m, "brier" if "brier" in m else "accuracy")
        d_alv = _fmt_ms(m, "roc_auc_gain_vs_alvarado")
        d_pas = _fmt_ms(m, "roc_auc_gain_vs_pas")
        print(
            f"{tgt:<10} | {mid:<22} | {auroc:<13} | {auprc:<13} | "
            f"{brier:<13} | {d_alv:<13} | {d_pas:<13}"
        )
    print(rule)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
