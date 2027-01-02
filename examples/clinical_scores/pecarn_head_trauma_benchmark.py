# Author: Haoyang Su
# Description: CLI runner for the RQ6 pediatric head-trauma benchmark (BTY-113).

"""Run the RQ6 pediatric head-trauma benchmark (BTY-113).

Compares age-stratified PECARN decision rules (<2y and >=2y), CATCH, and
CHALICE against logistic regression, histogram gradient boosting, and MLP
models across shared patient-level splits (seeds 42, 1337, 2024).

Usage on a local copy of the PECARN TBI Public Use Dataset (requested under
its Data Use Agreement at https://pecarn.org/datasets/)::

    python examples/clinical_scores/pecarn_head_trauma_benchmark.py \\
        --root /path/to/pecarn_tbi \\
        --output-dir leaderboard/research/rq6

Smoke test on a deterministic synthetic cohort following the PECARN data
dictionary (writes to ``leaderboard/research/rq6_synthetic`` by default)::

    python examples/clinical_scores/pecarn_head_trauma_benchmark.py --synthetic
"""

from __future__ import annotations

import argparse
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pyhealth.benchmarks import (
    DEFAULT_HEAD_TRAUMA_MODELS,
    HEAD_TRAUMA_BENCHMARK_SEEDS,
    PECARNHeadTraumaBenchmark,
    compute_pecarn_risk,
)
from pyhealth.metrics.clinical import MIN_CELL
from pyhealth.tasks import HEAD_TRAUMA_AGE_STRATA, HEAD_TRAUMA_TARGETS

_DEFAULT_REAL_OUTPUT_DIR = Path("leaderboard/research/rq6")
_DEFAULT_SYNTHETIC_OUTPUT_DIR = Path("leaderboard/research/rq6_synthetic")


def build_synthetic_pecarn_cohort(
    root: Path,
    n_patients: int = 400,
    seed: int = 42,
) -> Path:
    """Write a deterministic synthetic CSV matching the PECARN PUD schema.

    Rows use official PECARN Public Use Dataset column names and skip-logic
    codings (``92`` = Not Applicable, ``91`` = Pre-verbal/non-verbal) so the
    full loader, task, clinical decision rules, and learned-model benchmark can
    be verified without bundling any patient records.
    """
    rng = np.random.default_rng(seed)
    root.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for idx in range(n_patients):
        under_2 = idx < n_patients // 3
        age_months = (
            int(rng.integers(1, 24)) if under_2 else int(rng.integers(24, 216))
        )
        age_two_plus = 1 if under_2 else 2
        gender = int(rng.integers(1, 3))  # 1 = Male, 2 = Female

        gcs_total = 14 if rng.random() < 0.08 else 15
        gcs_eye = 4 if gcs_total == 15 else 3
        gcs_verbal = 5
        gcs_motor = 6

        ams = int(gcs_total == 14 or rng.random() < 0.12)
        ams_ag = int(ams and rng.random() < 0.35) if ams else 92
        ams_sleep = int(ams and rng.random() < 0.40) if ams else 92
        ams_slow = int(ams and rng.random() < 0.25) if ams else 92
        ams_repeat = int(ams and rng.random() < 0.20) if ams else 92
        ams_oth = int(ams and rng.random() < 0.15) if ams else 92

        sfx_palp_draw = rng.random()
        if sfx_palp_draw < 0.03:
            sfx_palp = 1
        elif sfx_palp_draw < 0.06:
            sfx_palp = 2
        else:
            sfx_palp = 0
        sfx_palp_dep = int(sfx_palp == 1 and rng.random() < 0.4) if sfx_palp else 92

        sfx_bas = int(rng.random() < 0.03)
        sfx_bas_hem = int(sfx_bas and rng.random() < 0.5) if sfx_bas else 92
        sfx_bas_oto = int(sfx_bas and rng.random() < 0.2) if sfx_bas else 92
        sfx_bas_per = int(sfx_bas and rng.random() < 0.3) if sfx_bas else 92
        sfx_bas_ret = int(sfx_bas and rng.random() < 0.3) if sfx_bas else 92
        sfx_bas_rhi = int(sfx_bas and rng.random() < 0.15) if sfx_bas else 92

        hema = int(rng.random() < (0.45 if under_2 else 0.30))
        hema_loc = int(rng.choice([1, 2, 3], p=[0.50, 0.25, 0.25])) if hema else 92
        hema_size = int(rng.choice([1, 2, 3], p=[0.45, 0.35, 0.20])) if hema else 92

        loc_draw = rng.random()
        if loc_draw < 0.12:
            loc_sep = 1
        elif loc_draw < 0.18:
            loc_sep = 2
        else:
            loc_sep = 0
        loc_len = (
            int(rng.choice([1, 2, 3, 4], p=[0.30, 0.35, 0.25, 0.10]))
            if loc_sep in (1, 2)
            else 92
        )

        inj_sev = int(rng.choice([1, 2, 3], p=[0.45, 0.38, 0.17]))
        act_norm = int(rng.random() < (0.85 if not ams else 0.35))

        vomit = int(rng.random() < 0.18)
        vomit_nbr = int(rng.choice([1, 2, 3], p=[0.45, 0.30, 0.25])) if vomit else 92

        if under_2:
            ha_verb = 91
            ha_sev = 92
            amnesia_verb = 91
        else:
            ha_verb = int(rng.random() < 0.35)
            ha_sev = int(rng.choice([1, 2, 3], p=[0.50, 0.35, 0.15])) if ha_verb else 92
            amnesia_verb = int(rng.random() < 0.12)

        seiz = int(rng.random() < 0.03)
        dizzy = int(not under_2 and rng.random() < 0.10)
        font_bulg = int(under_2 and rng.random() < 0.02)
        clav = int(rng.random() < 0.55)
        neuro_d = int(rng.random() < 0.03)
        osi = int(rng.random() < 0.10)
        drugs = int(not under_2 and age_months >= 144 and rng.random() < 0.04)

        row: dict[str, Any] = {
            "PatNum": 100001 + idx,
            "AgeInMonth": age_months,
            "AgeinYears": age_months // 12,
            "AgeTwoPlus": age_two_plus,
            "Gender": gender,
            "Race": int(rng.choice([1, 2, 3, 4])),
            "Ethnicity": int(rng.choice([1, 2])),
            "GCSEye": gcs_eye,
            "GCSVerbal": gcs_verbal,
            "GCSMotor": gcs_motor,
            "GCSTotal": gcs_total,
            "GCSGroup": 2,
            "AMS": ams,
            "AMSAgitated": ams_ag,
            "AMSSleep": ams_sleep,
            "AMSSlow": ams_slow,
            "AMSRepeat": ams_repeat,
            "AMSOth": ams_oth,
            "SFxPalp": sfx_palp,
            "SFxPalpDep": sfx_palp_dep,
            "SFxBas": sfx_bas,
            "SFxBasHem": sfx_bas_hem,
            "SFxBasOto": sfx_bas_oto,
            "SFxBasPer": sfx_bas_per,
            "SFxBasRet": sfx_bas_ret,
            "SFxBasRhi": sfx_bas_rhi,
            "Hema": hema,
            "HemaLoc": hema_loc,
            "HemaSize": hema_size,
            "LOCSeparate": loc_sep,
            "LocLen": loc_len,
            "InjuryMech": int(rng.integers(1, 13)),
            "High_impact_InjSev": inj_sev,
            "ActNorm": act_norm,
            "HA_verb": ha_verb,
            "HASeverity": ha_sev,
            "HAStart": 1 if ha_verb == 1 else 92,
            "Vomit": vomit,
            "VomitNbr": vomit_nbr,
            "VomitStart": 1 if vomit == 1 else 92,
            "VomitLast": 1 if vomit == 1 else 92,
            "Amnesia_verb": amnesia_verb,
            "Seiz": seiz,
            "SeizOccur": 1 if seiz == 1 else 92,
            "SeizLen": 1 if seiz == 1 else 92,
            "Dizzy": dizzy,
            "FontBulg": font_bulg,
            "Clav": clav,
            "ClavFace": int(clav and rng.random() < 0.3) if clav else 92,
            "ClavNeck": 0 if clav else 92,
            "ClavFro": int(clav and hema_loc == 1) if clav else 92,
            "ClavOcc": int(clav and hema_loc == 2) if clav else 92,
            "ClavPar": int(clav and hema_loc == 3) if clav else 92,
            "ClavTem": 0 if clav else 92,
            "NeuroD": neuro_d,
            "NeuroDMotor": int(neuro_d) if neuro_d else 92,
            "NeuroDSensory": 0 if neuro_d else 92,
            "NeuroDCranial": 0 if neuro_d else 92,
            "NeuroDReflex": 0 if neuro_d else 92,
            "NeuroDOth": 0 if neuro_d else 92,
            "OSI": osi,
            "Drugs": drugs,
            "Intubated": 0,
            "Paralyzed": 0,
            "Sedated": 0,
        }

        # Synthetic outcome driven by PECARN tier + extra clinical findings
        pecarn_tier = compute_pecarn_risk(row)["tier"] or 0
        logit = (
            -4.4
            + 1.6 * pecarn_tier
            + 1.1 * neuro_d
            + 0.9 * seiz
            + 0.7 * int(hema == 1 and hema_size == 3)
            + 0.6 * int(vomit == 1 and vomit_nbr == 3)
        )
        prob_citbi = 1.0 / (1.0 + np.exp(-logit))
        citbi = int(rng.random() < prob_citbi)
        ct_done = int(pecarn_tier >= 1 or citbi == 1 or rng.random() < 0.15)
        pos_ct: Any = (
            int(citbi == 1 or rng.random() < min(0.85, prob_citbi * 2.2))
            if ct_done
            else np.nan
        )

        row.update(
            {
                "CTDone": ct_done,
                "EDCT": ct_done,
                "PosCT": pos_ct,
                "PosIntFinal": citbi,
                "HospHead": int(citbi == 1 or rng.random() < 0.05),
                "HospHeadPosCT": citbi,
                "Intub24Head": int(citbi == 1 and rng.random() < 0.2),
                "Neurosurgery": int(citbi == 1 and rng.random() < 0.25),
                "DeathTBI": 0,
                "EDDisposition": 2 if citbi else 1,
                "Observed": int(pecarn_tier == 1),
            }
        )
        rows.append(row)

    csv_path = root / "TBI PUD 10-08-2013.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    return csv_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the pediatric head-trauma RQ6 benchmark."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Directory holding the user's local PECARN TBI PUD CSV copy.",
    )
    parser.add_argument(
        "--csv-filename",
        type=str,
        default=None,
        help="Optional CSV filename inside --root.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate and run on a deterministic synthetic PECARN-schema cohort.",
    )
    parser.add_argument(
        "--n-synthetic",
        type=int,
        default=400,
        help="Number of synthetic encounters when --synthetic is set.",
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        choices=HEAD_TRAUMA_TARGETS,
        default=["citbi"],
        help="Outcome targets to evaluate.",
    )
    parser.add_argument(
        "--age-strata",
        nargs="+",
        choices=HEAD_TRAUMA_AGE_STRATA,
        default=["all"],
        help="Age strata to evaluate ('all', 'under_2', 'two_plus').",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Subset of model IDs from DEFAULT_HEAD_TRAUMA_MODELS.",
    )
    parser.add_argument(
        "--seeds",
        nargs="+",
        type=int,
        default=list(HEAD_TRAUMA_BENCHMARK_SEEDS),
        help="PatientSplit random seeds.",
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--min-count", type=int, default=MIN_CELL)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help=(
            "Output directory for aggregate result.json files "
            "(defaults to leaderboard/research/rq6 for real data and "
            "leaderboard/research/rq6_synthetic for --synthetic)."
        ),
    )
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pediatric head-trauma RQ6 benchmark and print a summary table."""
    args = parse_args(argv)
    if not args.synthetic and args.root is None:
        raise SystemExit(
            "Pass --root /path/to/pecarn_tbi (from https://pecarn.org/datasets/) "
            "or --synthetic for a synthetic smoke test."
        )

    output_dir = args.output_dir or (
        _DEFAULT_SYNTHETIC_OUTPUT_DIR
        if args.synthetic
        else _DEFAULT_REAL_OUTPUT_DIR
    )
    selected_models = None
    if args.models is not None:
        by_id = {m["id"]: m for m in DEFAULT_HEAD_TRAUMA_MODELS}
        missing = [m for m in args.models if m not in by_id]
        if missing:
            raise SystemExit(f"Unknown model id(s): {', '.join(missing)}")
        selected_models = [by_id[m] for m in args.models]

    with tempfile.TemporaryDirectory(prefix="pyhealth_pecarn_") as tmp:
        tmp_path = Path(tmp)
        if args.synthetic:
            data_root = tmp_path / "synthetic_pecarn"
            build_synthetic_pecarn_cohort(
                data_root, n_patients=args.n_synthetic, seed=args.seeds[0]
            )
            cache_dir = args.cache_dir or (tmp_path / "cache")
        else:
            data_root = args.root
            cache_dir = args.cache_dir

        benchmark = PECARNHeadTraumaBenchmark(
            dataset_root=data_root,
            csv_filename=args.csv_filename,
            targets=args.targets,
            age_strata=args.age_strata,
            models=selected_models,
            seeds=args.seeds,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            n_boot=args.n_boot,
            min_count=args.min_count,
        )
        results = benchmark.run(cache_dir=cache_dir, output_dir=output_dir)

    print(f"{'Evaluation':<52} {'Status':<8} {'AUROC':>8} {'AUPRC':>8} {'Brier':>8}")
    print("-" * 88)
    for ev, res in results.items():
        label = f"{ev.params['task_id']}/{ev.params['model_id']}"
        if res.status != "success":
            print(f"{label:<52} {'failed':<8} {res.metadata.get('error', '')}")
            continue
        roc = res.metrics.get("roc_auc", {}).get("mean", float("nan"))
        prc = res.metrics.get("pr_auc", {}).get("mean", float("nan"))
        brier = res.metrics.get("brier", {}).get("mean", float("nan"))
        print(f"{label:<52} {'ok':<8} {roc:8.4f} {prc:8.4f} {brier:8.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
