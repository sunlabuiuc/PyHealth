# Contributors: Yiming Sun (yiming54), Caleb Brinkman (cbrin5),
# Ansh Tomar (atoma6)
# Paper: Decision-Informed Online Conformal Prediction for ICU Resource Allocation
# https://proceedings.mlr.press/v340/dronavajjala26a.html
"""Partial LOS-prediction reproduction and matched 6/12/24h observation study.

No arguments for data selects tiny invented fixtures, never downloads data.
For the public demo, provide --mimic-root with hosp/ and icu/ CSV/CSV.GZ tables.
All outputs stay local: never commit clinical data, assignments or predictions.
See docs/examples/mimic4_icu_los_lightgbm.rst for results and limitations.

Example:
    python examples/mimic4_icu_los_lightgbm.py --output-dir /tmp/los-example
"""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from icu_los import _experiment as experiment
from icu_los import _features as features
from icu_los._synthetic import write_fixtures
from icu_los._windows import run as run_windows


def run_example(
    output: Path,
    mimic_root: Path | None = None,
    study: str = "both",
    assignments: Path | None = None,
    folds: int | None = None,
    bootstrap: int = 2000,
) -> dict:
    """Run fixed configuration selection and/or training-only window comparison.

    Args:
        output: New or empty local output directory.
        mimic_root: Optional documented MIMIC table root; None uses invented data.
        study: ``configurations``, ``windows`` or ``both``.
        assignments: Optional previous split CSV, for ``windows`` only.
        folds: Patient CV folds; defaults to 3 for tiny fixtures, 5 for demo.
        bootstrap: Patient bootstrap replicates for paired window differences.

    Returns:
        Aggregate experiment summaries; patient-level outputs are local files.

    Example:
        >>> run_example(Path('/tmp/los-example'))  # doctest: +SKIP
    """
    if study not in ("configurations", "windows", "both"):
        raise ValueError("Unknown study")
    if assignments is not None and study != "windows":
        raise ValueError("--assignments applies only to --study windows")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output must be new or empty")
    output.mkdir(parents=True, exist_ok=True)
    results = {}
    with TemporaryDirectory(prefix="pyhealth-los-") as temporary:
        scratch = Path(temporary)
        root = mimic_root
        if root is None:
            root = scratch / "synthetic"
            write_fixtures(root)
        paths = {
            name: features.table_path(root, name) for name in features.TABLE_COLUMNS
        }

        def read(name: str):
            return features.csv_rows(paths[name], features.TABLE_COLUMNS[name])

        features.validate_items(read("icu/d_items"))
        cohort, _ = features.prepare_stays(
            list(read("icu/icustays")), read("hosp/patients"), 24
        )
        if assignments is None:
            assignments = scratch / "assignments.csv"
            split_rows = experiment._split(list(cohort.values()))
            experiment._csv(
                assignments,
                [
                    {
                        k: r[k]
                        for k in (
                            "subject_id",
                            "hadm_id",
                            "stay_id",
                            "split",
                            "selection_role",
                        )
                    }
                    for r in split_rows
                ],
            )
        if study in ("configurations", "both"):
            rows, _ = features.extract_features(cohort, read("icu/chartevents"))
            cohort_csv = scratch / "cohort.csv"
            experiment._csv(cohort_csv, rows)
            results["configurations"] = experiment.run(
                output / "configurations", cohort_csv
            )
            results["configurations"]["synthetic"] = mimic_root is None
            experiment._json(
                output / "configurations/results.json", results["configurations"]
            )
        if study in ("windows", "both"):
            results["windows"] = run_windows(
                root,
                assignments,
                output / "windows",
                n_folds=folds
                if folds is not None
                else (3 if mimic_root is None else 5),
                bootstrap=bootstrap,
            )
        results["synthetic"] = mimic_root is None
        experiment._json(output / "results.json", results)
    return results


def main() -> None:
    """Run the CLI. Example: ``python examples/mimic4_icu_los_lightgbm.py --help``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--mimic-root", type=Path)
    parser.add_argument(
        "--study", choices=["configurations", "windows", "both"], default="both"
    )
    parser.add_argument("--assignments", type=Path)
    parser.add_argument("--folds", type=int)
    parser.add_argument("--bootstrap", type=int, default=2000)
    args = parser.parse_args()
    result = run_example(
        args.output_dir,
        args.mimic_root,
        args.study,
        args.assignments,
        args.folds,
        args.bootstrap,
    )
    import json

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
