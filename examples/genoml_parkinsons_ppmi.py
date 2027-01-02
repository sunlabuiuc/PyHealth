"""GenoML multimodal Parkinson's disease classification on PPMI and PDBP.

Reproduces the single-modality vs. multi-modality comparison and external
cohort validation workflow of:

    Mary B. Makarious et al., "Multi-modality machine learning predicting
    Parkinson's disease," npj Parkinson's Disease 8, 35 (2022).
    https://doi.org/10.1038/s41531-022-00288-w

By default, the script runs completely offline on synthetic PPMI (discovery)
and PDBP (external validation) cohorts generated via
:func:`pyhealth.datasets.generate_synthetic_ppmi` (containing no real PPMI
or AMP-PD data). To run on credentialed PPMI/PDBP CSV tables prepared via
:func:`pyhealth.datasets.merge_ppmi_tables`, pass ``--ppmi-root`` and
optionally ``--pdbp-root``.

Usage:
    python examples/genoml_parkinsons_ppmi.py
    python examples/genoml_parkinsons_ppmi.py --tune --include-confounders
    python examples/genoml_parkinsons_ppmi.py \\
        --ppmi-root /path/to/ppmi --pdbp-root /path/to/pdbp
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from pyhealth.datasets import (
    PPMIDataset,
    generate_synthetic_ppmi,
    get_dataloader,
    split_by_patient,
)
from pyhealth.models import GenoMLClassifier
from pyhealth.tasks import ParkinsonsPredictionPPMI
from pyhealth.trainer import Trainer

MODALITY_EXPERIMENTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Clinico-demographic", ("clinical",)),
    ("Genetics (PRS + SNPs)", ("genetics",)),
    ("Transcriptomics (RNA-seq)", ("transcriptomics",)),
    ("Combined Multimodal", ("clinical", "genetics", "transcriptomics")),
)


def run_benchmark(
    ppmi_root: str | Path,
    pdbp_root: str | Path | None,
    cache_root: Path,
    tune: bool = False,
    include_confounders: bool = False,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Trains and evaluates GenoML across single- and multi-modality inputs."""
    ppmi_ds = PPMIDataset(
        root=str(ppmi_root),
        cache_dir=str(cache_root / "ppmi_cache"),
    )
    pdbp_ds = (
        PPMIDataset(
            root=str(pdbp_root),
            cache_dir=str(cache_root / "pdbp_cache"),
            dataset_name="pdbp",
        )
        if pdbp_root is not None
        else None
    )

    summary_rows: list[dict[str, object]] = []
    for label, modalities in MODALITY_EXPERIMENTS:
        task = ParkinsonsPredictionPPMI(
            modalities=modalities,
            include_confounders=include_confounders
            and bool(ppmi_ds.confounder_columns),
        )
        samples = ppmi_ds.set_task(task)
        train_ds, val_ds, test_ds = split_by_patient(
            samples, [0.6, 0.2, 0.2], seed=seed
        )

        train_loader = get_dataloader(train_ds, batch_size=64, shuffle=False)
        val_loader = get_dataloader(val_ds, batch_size=64, shuffle=False)
        test_loader = get_dataloader(test_ds, batch_size=64, shuffle=False)

        model = GenoMLClassifier(
            dataset=samples,
            metric_max="AUC",
            tune=tune,
            max_tune=15 if tune else 25,
            feature_selection_estimators=200,
            feature_names=ppmi_ds.feature_names,
            random_state=seed,
        )
        model.fit(train_loader, val_loader)
        opt_thresh = model.optimize_threshold(val_loader)

        trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc", "f1"])
        test_metrics = trainer.evaluate(test_loader)

        row: dict[str, object] = {
            "modality": label,
            "winner": model.best_algorithm_name_,
            "n_selected_features": len(model.selected_feature_names),
            "threshold": opt_thresh,
            "ppmi_roc_auc": float(test_metrics["roc_auc"]),
            "ppmi_pr_auc": float(test_metrics["pr_auc"]),
        }

        if pdbp_ds is not None:
            pdbp_samples = pdbp_ds.set_task(task)
            pdbp_loader = get_dataloader(
                pdbp_samples, batch_size=64, shuffle=False
            )
            ext_metrics = trainer.evaluate(pdbp_loader)
            row["pdbp_roc_auc"] = float(ext_metrics["roc_auc"])
            row["pdbp_pr_auc"] = float(ext_metrics["pr_auc"])

        summary_rows.append(row)

    return summary_rows


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run GenoML multimodal Parkinson's disease classification "
            "(Makarious et al., npj Parkinson's Disease 2022)."
        )
    )
    parser.add_argument(
        "--ppmi-root",
        type=str,
        default=None,
        help=(
            "Directory containing ppmi_multimodal.csv "
            "(uses synthetic data if omitted)."
        ),
    )
    parser.add_argument(
        "--pdbp-root",
        type=str,
        default=None,
        help="Optional directory containing external PDBP ppmi_multimodal.csv.",
    )
    parser.add_argument(
        "--num-patients",
        type=int,
        default=360,
        help="Synthetic cohort size when --ppmi-root is omitted (default: 360).",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Enable RandomizedSearchCV hyperparameter tuning on each winning model.",
    )
    parser.add_argument(
        "--include-confounders",
        action="store_true",
        help="OLS-residualize genetics and transcriptomics against WGS PCs.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (default: 42).",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        if args.ppmi_root is None:
            ppmi_dir = tmp_path / "synthetic_ppmi"
            pdbp_dir = tmp_path / "synthetic_pdbp"
            generate_synthetic_ppmi(
                ppmi_dir,
                num_patients=args.num_patients,
                cohort="ppmi",
                seed=args.seed,
            )
            generate_synthetic_ppmi(
                pdbp_dir,
                num_patients=max(120, args.num_patients // 2),
                cohort="pdbp",
                seed=args.seed + 100,
            )
            ppmi_root: str | Path = ppmi_dir
            pdbp_root: str | Path | None = pdbp_dir
            source_note = "synthetic PPMI + PDBP cohorts (offline demo)"
        else:
            ppmi_root = args.ppmi_root
            pdbp_root = args.pdbp_root
            source_note = f"PPMI={ppmi_root}" + (
                f", PDBP={pdbp_root}" if pdbp_root else ""
            )

        rows = run_benchmark(
            ppmi_root=ppmi_root,
            pdbp_root=pdbp_root,
            cache_root=tmp_path / "cache",
            tune=args.tune,
            include_confounders=args.include_confounders,
            seed=args.seed,
        )

    print(f"GenoML Parkinson's Disease Benchmark ({source_note})")
    print("-" * 92)
    header = (
        f"{'Modality':<28} {'Winner':<28} {'Feats':>5} "
        f"{'PPMI AUC':>9} {'PDBP AUC':>9} {'Thresh':>7}"
    )
    print(header)
    print("-" * 92)
    for row in rows:
        pdbp_auc = (
            f"{row['pdbp_roc_auc']:.4f}"
            if "pdbp_roc_auc" in row
            else "   n/a"
        )
        print(
            f"{row['modality']!s:<28} "
            f"{row['winner']!s:<28} "
            f"{int(row['n_selected_features']):>5d} "
            f"{float(row['ppmi_roc_auc']):>9.4f} "
            f"{pdbp_auc:>9} "
            f"{float(row['threshold']):>7.3f}"
        )


if __name__ == "__main__":
    main()
