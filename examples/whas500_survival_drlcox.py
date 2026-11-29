# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""Reproduce WHAS500 covariate shift and ablate the DRL-Cox constraint window.

Run from an installed PyHealth checkout with the optional example dependencies
(CVXPY and CLARABEL for fitting, lifelines for the Cox baselines,
scikit-survival for WHAS500 and iAUC, and matplotlib for plots):

    python -m pip install cvxpy clarabel lifelines scikit-survival matplotlib
    python examples/whas500_survival_drlcox.py --profile smoke
    python examples/whas500_survival_drlcox.py --profile quick
    python examples/whas500_survival_drlcox.py --profile reproduction --trials 50
    python examples/whas500_survival_drlcox.py --profile ablation

The smoke profile generates synthetic data and exercises the actual dataset,
task, solver, forward pass, baselines, and survival metrics. Real data are
loaded from scikit-survival locally; no patient records are committed. Every
trial is saved incrementally. See whas500_survival_drlcox_README.md for the
experimental protocol and how to interpret the generated results.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from .whas500_survival_drlcox_utils import (
        AUCDesign,
        fit_cox_baselines,
        fit_train_scaling,
        import_optional,
        prepare_auc_design,
        shift_covariates,
        split_patients,
        strict_c_index,
    )
else:
    from whas500_survival_drlcox_utils import (
        AUCDesign,
        fit_cox_baselines,
        fit_train_scaling,
        import_optional,
        prepare_auc_design,
        shift_covariates,
        split_patients,
        strict_c_index,
    )


REFERENCE_RADII = [0, 0.001, 0.005, 0.01, 0.05, 0.09, 0.1, 0.11, 0.2, 0.3, 0.4, 0.5, 1]
PROFILES = {
    "smoke": {
        "data": "synthetic",
        "trials": 1,
        "gammas": [1, 3, 5, 10],
        "shifts": [0, 4, 8],
        "epsilons": [0.01],
        "auc_mode": "train",
        "tie_mode": "inclusive",
    },
    "quick": {
        "data": "whas500",
        "trials": 5,
        "gammas": [1, 3, 5, 10],
        "shifts": [0, 1, 4, 8],
        "epsilons": [0.005, 0.01, 0.05, 0.1],
        "auc_mode": "train",
        "tie_mode": "inclusive",
    },
    "reproduction": {
        "data": "whas500",
        "trials": 50,
        "gammas": [3],
        "shifts": list(range(9)),
        "epsilons": REFERENCE_RADII,
        "auc_mode": "reference",
        "tie_mode": "prefix",
    },
    "ablation": {
        "data": "whas500",
        "trials": 10,
        "gammas": [1, 3, 5, 10],
        "shifts": [0, 1, 4, 8],
        "epsilons": [0.001, 0.005, 0.01, 0.05, 0.1],
        "auc_mode": "train",
        "tie_mode": "inclusive",
    },
}
METRIC_COLUMNS = [
    "seed", "model", "gamma", "series", "shift", "epsilon", "validation_iauc",
    "c_index", "iauc", "fit_path_seconds", "selected_solve_seconds",
]
FIT_COLUMNS = [
    "seed", "model", "gamma", "epsilon", "status", "solver", "objective",
    "alpha", "constraint_count", "solve_seconds", "path_seconds", "warning",
]
FAIL_COLUMNS = ["seed", "stage", "model", "gamma", "shift", "epsilon", "error"]
SPLIT_COLUMNS = [
    "seed", "n_train", "n_validation", "n_test", "train_events", "validation_events",
    "test_events", "duration_factor", "validation_auc_grid", "test_auc_grid",
    "validation_horizon", "test_horizon",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Resolve reproducible profiles and explicit overrides."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--profile", choices=tuple(PROFILES), default="smoke")
    parser.add_argument("--data", choices=("synthetic", "whas500", "csv"))
    parser.add_argument("--data-dir", type=Path, help="Directory with whas500.csv")
    parser.add_argument(
        "--results-dir", type=Path, help="New or empty output directory"
    )
    parser.add_argument("--trials", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gammas", type=int, nargs="+")
    parser.add_argument("--shifts", type=int, nargs="+")
    parser.add_argument("--epsilons", type=float, nargs="+")
    parser.add_argument("--solver", default="CLARABEL", help="CVXPY solver name")
    parser.add_argument("--tie-mode", choices=("inclusive", "prefix"))
    parser.add_argument("--auc-mode", choices=("train", "reference"))
    parser.add_argument("--validation", choices=("shifted", "clean"), default="shifted")
    parser.add_argument(
        "--epsilon-policy", choices=("shared", "per-gamma"), default="shared",
        help="Shared uses gamma=3's validation-selected radius for all gammas.",
    )
    parser.add_argument(
        "--feature-set", choices=("all", "no-los", "continuous"), default="all"
    )
    parser.add_argument("--synthetic-n", type=int, default=120)
    parser.add_argument("--synthetic-seed", type=int, default=2026)
    parser.add_argument(
        "--strict", action="store_true", help="Fail on missing evaluation rows"
    )
    args = parser.parse_args(argv)
    for key, value in PROFILES[args.profile].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    if args.trials < 1 or args.seed < 0:
        parser.error("--trials must be positive and --seed nonnegative")
    if not args.gammas or min(args.gammas) < 1:
        parser.error("--gammas must be positive")
    if not args.shifts or min(args.shifts) < 0:
        parser.error("--shifts must be nonnegative")
    if not args.epsilons or any(not np.isfinite(v) or v < 0 for v in args.epsilons):
        parser.error("--epsilons must be finite and nonnegative")
    if args.data == "csv" and args.data_dir is None:
        parser.error("--data csv requires --data-dir")
    if args.synthetic_n < 60 or args.synthetic_seed < 0:
        parser.error("synthetic runs need at least 60 rows and a nonnegative seed")
    args.gammas = sorted(set(args.gammas))
    args.shifts = sorted(set(args.shifts))
    args.epsilons = sorted(set(args.epsilons))
    if args.results_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        args.results_dir = (
            Path("results/whas500_drlcox") / f"{args.data}_{args.profile}_{stamp}"
        )
    if args.data_dir is None:
        args.data_dir = (
            args.results_dir / "synthetic_data"
            if args.data == "synthetic"
            else Path("data/whas500")
        )
    return args


def record_failure(
    failures: list[dict[str, Any]], seed: int, stage: str, error: Any,
    *, model: str = "", gamma: int | None = None, shift: int | None = None,
    epsilon: float | None = None,
) -> None:
    """Preserve the exact configuration and reason for a missing result."""
    message = str(error)
    failures.append(dict(seed=seed, stage=stage, model=model, gamma=gamma,
                         shift=shift, epsilon=epsilon, error=message))
    print(f"  [{stage}] seed={seed}, {model}, gamma={gamma}, shift={shift}: {message}",
          file=sys.stderr, flush=True)


def score_model(model: Any, features: np.ndarray) -> np.ndarray:
    """Use the contributed PyHealth model's actual forward pass."""
    return model(features=features)["risk_score"].detach().cpu().numpy()


def choose_radius(
    model: Any, validation_x: np.ndarray, auc: AUCDesign,
    seed: int, gamma: int, shift: int, failures: list[dict[str, Any]],
) -> tuple[float, float] | None:
    """Maximize validation iAUC; break exact ties by smaller epsilon."""
    candidates = []
    for epsilon in sorted(model.fit_path_.solutions):
        try:
            model.select_epsilon(epsilon)
            value = auc.score(score_model(model, validation_x))
            candidates.append((epsilon, value))
        except Exception as exc:
            record_failure(failures, seed, "validation", exc, model="DRL-Cox",
                           gamma=gamma, shift=shift, epsilon=epsilon)
    if not candidates:
        return None
    return max(candidates, key=lambda pair: (pair[1], -pair[0]))


def evaluate_risk(
    risk: np.ndarray, duration: np.ndarray, event: np.ndarray, auc: AUCDesign,
    failures: list[dict[str, Any]], seed: int, method: str, gamma: int | None,
    shift: int, epsilon: float | None,
) -> tuple[float, float]:
    """Evaluate both metrics independently; undefined values stay missing."""
    c_index, iauc = float("nan"), float("nan")
    try:
        c_index = strict_c_index(duration, event, risk)
    except Exception as exc:
        record_failure(failures, seed, "test_c_index", exc, model=method,
                       gamma=gamma, shift=shift, epsilon=epsilon)
    try:
        iauc = auc.score(risk)
    except Exception as exc:
        record_failure(failures, seed, "test_iauc", exc, model=method,
                       gamma=gamma, shift=shift, epsilon=epsilon)
    return c_index, iauc


def run_trial(
    args: argparse.Namespace, seed: int, samples: Any, x: np.ndarray,
    duration: np.ndarray, event: np.ndarray, feature_names: tuple[str, ...],
    continuous_names: tuple[str, ...], metric_rows: list[dict[str, Any]],
    fit_rows: list[dict[str, Any]], failures: list[dict[str, Any]],
    split_rows: list[dict[str, Any]],
) -> None:
    """Fit on a clean cohort, then evaluate paired validation/test shifts."""
    from pyhealth.models.drl_cox import DRLCox

    train, val, test = split_patients(len(x), seed)
    scaling = fit_train_scaling(
        x[train], duration[train], feature_names, continuous_names
    )
    train_x, val_x, test_x = (
        scaling.features(x[index]) for index in (train, val, test)
    )
    train_t, val_t, test_t = (
        scaling.duration(duration[index]) for index in (train, val, test)
    )
    train_e, val_e, test_e = (event[index] for index in (train, val, test))
    try:
        val_auc = prepare_auc_design(train_t, train_e, val_t, val_e, args.auc_mode)
        test_auc = prepare_auc_design(train_t, train_e, test_t, test_e, args.auc_mode)
    except Exception as exc:
        record_failure(failures, seed, "auc_design", exc)
        return
    split_rows.append(dict(
        seed=seed, n_train=len(train), n_validation=len(val), n_test=len(test),
        train_events=int(train_e.sum()), validation_events=int(val_e.sum()),
        test_events=int(test_e.sum()), duration_factor=scaling.duration_factor,
        validation_auc_grid=json.dumps(val_auc.times.tolist()),
        test_auc_grid=json.dumps(test_auc.times.tolist()),
        validation_horizon=val_auc.horizon, test_horizon=test_auc.horizon,
    ))
    baselines, baseline_errors = fit_cox_baselines(
        train_x, train_t, train_e, feature_names
    )
    for name, baseline in baselines.items():
        fit_rows.append(dict(
            seed=seed, model=name, status="ok", solver="lifelines",
            solve_seconds=baseline.seconds, path_seconds=baseline.seconds,
            warning=baseline.warning,
        ))
    for name, error in baseline_errors.items():
        fit_rows.append(dict(seed=seed, model=name, status="failed", warning=error))
        record_failure(failures, seed, "baseline_fit", error, model=name)

    cohort = {"features": train_x, "duration": train_t, "event": train_e}
    models = {}
    for gamma in args.gammas:
        model = DRLCox(dataset=samples, epsilon=args.epsilons[0], gamma=gamma,
                       q=2, solver=args.solver, tie_mode=args.tie_mode)
        try:
            model.fit(cohort, epsilons=args.epsilons)
            models[gamma] = model
        except Exception as exc:
            record_failure(failures, seed, "drl_fit", exc, model="DRL-Cox", gamma=gamma)
        path = model.fit_path_
        if path is None:
            continue
        for epsilon, fit in path.solutions.items():
            fit_rows.append(dict(
                seed=seed, model="DRL-Cox", gamma=gamma, epsilon=epsilon,
                status=fit.status, solver=fit.solver, objective=fit.objective,
                alpha=fit.alpha, constraint_count=fit.constraint_count,
                solve_seconds=fit.seconds, path_seconds=path.seconds,
                warning=" | ".join(fit.attempts) if len(fit.attempts) > 1 else "",
            ))
        for epsilon, error in path.errors.items():
            fit_rows.append(dict(
                seed=seed, model="DRL-Cox", gamma=gamma, epsilon=epsilon,
                status="failed", solver=args.solver,
                path_seconds=path.seconds, warning=error,
            ))
            record_failure(failures, seed, "epsilon_fit", error, model="DRL-Cox",
                           gamma=gamma, epsilon=epsilon)
        print(f"  gamma={gamma}: {len(path.solutions)}/{len(args.epsilons)} fits; "
              f"path {path.seconds:.2f}s", flush=True)

    # Fixed split and shared random draws across levels, methods, and gammas.
    validation_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0])
    test_seed = int(np.random.SeedSequence([seed, 2]).generate_state(1)[0])
    anchor = 3 if 3 in args.gammas else args.gammas[0]
    for shift in args.shifts:
        shifted_val = shift_covariates(
            val_x, shift if args.validation == "shifted" else 0, validation_seed
        )
        shifted_test = shift_covariates(test_x, shift, test_seed)
        for name, baseline in baselines.items():
            c_index, iauc = evaluate_risk(
                shifted_test @ baseline.beta, test_t, test_e, test_auc,
                failures, seed, name, None, shift, None,
            )
            metric_rows.append(dict(
                seed=seed, model=name, series=name, shift=shift, c_index=c_index,
                iauc=iauc, fit_path_seconds=baseline.seconds,
                selected_solve_seconds=baseline.seconds,
            ))

        shared: tuple[float, float] | None = None
        if args.epsilon_policy == "shared" and anchor in models:
            shared = choose_radius(models[anchor], shifted_val, val_auc, seed,
                                   anchor, shift, failures)
        for gamma, model in models.items():
            if args.epsilon_policy == "shared":
                chosen = shared
            else:
                chosen = choose_radius(model, shifted_val, val_auc, seed,
                                       gamma, shift, failures)
            if chosen is None:
                record_failure(
                    failures, seed, "epsilon_selection", "no valid validation radius",
                    model="DRL-Cox", gamma=gamma, shift=shift,
                )
                continue
            epsilon, validation_iauc = chosen
            if epsilon not in model.fit_path_.solutions:
                record_failure(
                    failures, seed, "epsilon_selection", "shared radius did not fit",
                    model="DRL-Cox", gamma=gamma, shift=shift, epsilon=epsilon,
                )
                continue
            model.select_epsilon(epsilon)
            if args.epsilon_policy == "shared" and gamma != anchor:
                try:
                    validation_iauc = val_auc.score(score_model(model, shifted_val))
                except Exception as exc:
                    validation_iauc = float("nan")
                    record_failure(failures, seed, "validation", exc, model="DRL-Cox",
                                   gamma=gamma, shift=shift, epsilon=epsilon)
            c_index, iauc = evaluate_risk(
                score_model(model, shifted_test), test_t, test_e, test_auc,
                failures, seed, "DRL-Cox", gamma, shift, epsilon,
            )
            fit = model.fit_path_.solutions[epsilon]
            metric_rows.append(dict(
                seed=seed, model="DRL-Cox", gamma=gamma,
                series=f"DRL-Cox (gamma={gamma})",
                shift=shift, epsilon=epsilon, validation_iauc=validation_iauc,
                c_index=c_index, iauc=iauc, fit_path_seconds=model.fit_path_.seconds,
                selected_solve_seconds=fit.seconds,
            ))


def write_csv_atomic(frame: pd.DataFrame, path: Path) -> None:
    """Replace only a result file produced by this run, after a complete write."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, na_rep="")
    temporary.replace(path)


def write_tables(
    out: Path, metric_rows: list[dict[str, Any]], fit_rows: list[dict[str, Any]],
    failures: list[dict[str, Any]], split_rows: list[dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Save raw, aggregated, and strictly paired results after every seed."""
    raw = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    fits = pd.DataFrame(fit_rows, columns=FIT_COLUMNS)
    write_csv_atomic(raw, out / "raw_metrics.csv")
    write_csv_atomic(fits, out / "fit_details.csv")
    write_csv_atomic(pd.DataFrame(failures, columns=FAIL_COLUMNS), out / "failures.csv")
    write_csv_atomic(
        pd.DataFrame(split_rows, columns=SPLIT_COLUMNS), out / "splits.csv"
    )
    if raw.empty:
        summary = pd.DataFrame()
        paired = pd.DataFrame()
        paired_summary = pd.DataFrame()
        degradation = pd.DataFrame()
        degradation_summary = pd.DataFrame()
    else:
        summary = raw.groupby(["series", "model", "gamma", "shift"], dropna=False).agg(
            trials=("seed", "nunique"), c_index_n=("c_index", "count"),
            c_index_mean=("c_index", "mean"), c_index_std=("c_index", "std"),
            iauc_n=("iauc", "count"), iauc_mean=("iauc", "mean"),
            iauc_std=("iauc", "std"),
            fit_path_seconds_mean=("fit_path_seconds", "mean"),
            epsilon_median=("epsilon", "median"),
        ).reset_index()
        regular = raw.loc[
            raw["model"] == "Regular Cox", ["seed", "shift", "c_index", "iauc"]
        ]
        regular = regular.rename(columns={
            "c_index": "regular_c_index", "iauc": "regular_iauc"
        })
        paired = raw.loc[raw["model"] == "DRL-Cox"].merge(
            regular, on=["seed", "shift"], how="inner", validate="many_to_one"
        )
        paired["delta_c_index_pp"] = 100 * (
            paired["c_index"] - paired["regular_c_index"]
        )
        paired["delta_iauc_pp"] = 100 * (paired["iauc"] - paired["regular_iauc"])
        clean_pairs = paired.loc[
            paired["shift"] == 0,
            ["seed", "gamma", "delta_c_index_pp", "delta_iauc_pp"],
        ].rename(columns={
            "delta_c_index_pp": "clean_delta_c_index_pp",
            "delta_iauc_pp": "clean_delta_iauc_pp",
        })
        paired = paired.merge(
            clean_pairs, on=["seed", "gamma"], how="left", validate="many_to_one"
        )
        paired["advantage_change_c_index_pp"] = (
            paired["delta_c_index_pp"] - paired["clean_delta_c_index_pp"]
        )
        paired["advantage_change_iauc_pp"] = (
            paired["delta_iauc_pp"] - paired["clean_delta_iauc_pp"]
        )
        paired_summary = paired.groupby(["gamma", "shift"]).agg(
            c_index_pairs=("delta_c_index_pp", "count"),
            delta_c_index_pp_mean=("delta_c_index_pp", "mean"),
            delta_c_index_pp_std=("delta_c_index_pp", "std"),
            iauc_pairs=("delta_iauc_pp", "count"),
            delta_iauc_pp_mean=("delta_iauc_pp", "mean"),
            delta_iauc_pp_std=("delta_iauc_pp", "std"),
            advantage_change_c_index_pp_mean=("advantage_change_c_index_pp", "mean"),
            advantage_change_iauc_pp_mean=("advantage_change_iauc_pp", "mean"),
        ).reset_index()
        clean = raw.loc[
            raw["shift"] == 0, ["seed", "series", "c_index", "iauc"]
        ].rename(columns={"c_index": "clean_c_index", "iauc": "clean_iauc"})
        degradation = raw.merge(
            clean, on=["seed", "series"], how="inner", validate="many_to_one"
        )
        degradation["c_index_drop_pp"] = 100 * (
            degradation["clean_c_index"] - degradation["c_index"]
        )
        degradation["iauc_drop_pp"] = 100 * (
            degradation["clean_iauc"] - degradation["iauc"]
        )
        degradation_summary = degradation.groupby(["series", "shift"]).agg(
            c_index_pairs=("c_index_drop_pp", "count"),
            c_index_drop_pp_mean=("c_index_drop_pp", "mean"),
            c_index_drop_pp_std=("c_index_drop_pp", "std"),
            iauc_pairs=("iauc_drop_pp", "count"),
            iauc_drop_pp_mean=("iauc_drop_pp", "mean"),
            iauc_drop_pp_std=("iauc_drop_pp", "std"),
        ).reset_index()
    write_csv_atomic(summary, out / "summary.csv")
    write_csv_atomic(paired, out / "paired_advantage.csv")
    write_csv_atomic(paired_summary, out / "paired_summary.csv")
    write_csv_atomic(degradation, out / "degradation.csv")
    write_csv_atomic(degradation_summary, out / "degradation_summary.csv")
    drl_fits = fits.loc[
        (fits["model"] == "DRL-Cox") & fits["path_seconds"].notna()
    ]
    if not drl_fits.empty:
        path_stats = drl_fits.groupby(["seed", "gamma"]).agg(
            path_seconds=("path_seconds", "first"),
            constraint_count=("constraint_count", "max"),
            fitted_radii=("objective", "count"),
            attempted_radii=("epsilon", "count"),
        ).reset_index()
        gamma_summary = path_stats.groupby("gamma").agg(
            trials=("seed", "nunique"),
            mean_path_seconds=("path_seconds", "mean"),
            std_path_seconds=("path_seconds", "std"),
            mean_constraint_count=("constraint_count", "mean"),
            fitted_radii=("fitted_radii", "sum"),
            attempted_radii=("attempted_radii", "sum"),
        ).reset_index()
    else:
        gamma_summary = pd.DataFrame()
    write_csv_atomic(gamma_summary, out / "gamma_fit_summary.csv")
    return raw, fits, summary, paired_summary


def plot_results(summary: pd.DataFrame, fits: pd.DataFrame, out: Path) -> None:
    """Generate readable performance curves and a solver-time comparison."""
    if summary.empty:
        return
    matplotlib = import_optional("matplotlib", "matplotlib")
    matplotlib.use("Agg")
    plt = import_optional("matplotlib.pyplot", "matplotlib")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), layout="constrained")
    for series, values in summary.groupby("series"):
        values = values.sort_values("shift")
        metrics = ("c_index", "iauc")
        labels = ("C-index", "Integrated AUC")
        for ax, metric, label in zip(axes, metrics, labels):
            ax.errorbar(values["shift"], values[f"{metric}_mean"],
                        yerr=values[f"{metric}_std"].fillna(0), marker="o",
                        markersize=4, linewidth=1.4, capsize=2, label=series)
            ax.set_xlabel("Number of replaced covariates")
            ax.set_ylabel(label)
            ax.set_xticks(sorted(summary["shift"].unique()))
            ax.grid(alpha=0.2)
    axes[1].legend(fontsize=8, loc="best")
    fig.savefig(out / "robustness_curves.png", dpi=180)
    plt.close(fig)
    drl = fits.loc[(fits["model"] == "DRL-Cox") & fits["path_seconds"].notna()]
    if not drl.empty:
        # Path time repeats per epsilon; count it only once per trial/gamma.
        runtimes = drl.drop_duplicates(["seed", "gamma"]).groupby("gamma")[
            "path_seconds"
        ]
        means, stds = runtimes.mean(), runtimes.std().fillna(0)
        fig, ax = plt.subplots(figsize=(6.5, 4), layout="constrained")
        ax.bar([str(int(g)) for g in means.index], means, yerr=stds, capsize=4)
        ax.set_xlabel("Constraint window (gamma)")
        ax.set_ylabel("Complete epsilon-path time (seconds)")
        ax.set_title("Conic fitting cost, including solver setup")
        ax.grid(axis="y", alpha=0.2)
        fig.savefig(out / "gamma_runtime.png", dpi=180)
        plt.close(fig)


def format_metric(value: Any) -> str:
    """Format a measured number without inventing a missing estimate."""
    return "—" if pd.isna(value) else f"{float(value):.4f}"


def write_report(
    args: argparse.Namespace, raw: pd.DataFrame, summary: pd.DataFrame,
    paired: pd.DataFrame, failures: list[dict[str, Any]], out: Path,
    expected: int,
) -> None:
    """Write actual measured findings (not a placeholder or promised result)."""
    complete = int(raw[["c_index", "iauc"]].notna().all(axis=1).sum())
    text = [
        "# DRL-Cox WHAS500 experiment results", "",
        f"- Data source: **{args.data}**; profile: `{args.profile}`.",
        f"- Evaluated configurations with both metrics: **{complete}/{expected}**.",
        f"- Logged solver/evaluation failures: {len(failures)} (see `failures.csv`).",
        f"- Gamma: {args.gammas}; epsilon candidates: {args.epsilons}.",
        f"- AUC protocol: {args.auc_mode}; ties: {args.tie_mode}; "
        f"validation: {args.validation}.",
        f"- Radius selection: {args.epsilon_policy}; "
        f"feature set: {args.feature_set}.", "",
        "Synthetic results demonstrate software execution only, not paper replication."
        if args.data == "synthetic" else
        "Compare measured curves with the authors' Figure 1; "
        "exact equality is not assumed.",
        "", "## Mean performance by method and shift", "",
        "| Method | Replaced columns | Successful C/iAUC | "
        "C-index mean ± SD | iAUC mean ± SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        text.append(
            f"| {row.series} | {row.shift} | {row.c_index_n}/{row.iauc_n} | "
            f"{format_metric(row.c_index_mean)} ± {format_metric(row.c_index_std)} | "
            f"{format_metric(row.iauc_mean)} ± {format_metric(row.iauc_std)} |"
        )
    text.extend(["", "## Paired difference from regular Cox (percentage points)", "",
                 "| Gamma | Shift | C-index difference | iAUC difference |",
                 "|---:|---:|---:|---:|"])
    for row in paired.itertuples(index=False):
        text.append(f"| {int(row.gamma)} | {row.shift} | "
                    f"{format_metric(row.delta_c_index_pp_mean)} | "
                    f"{format_metric(row.delta_iauc_pp_mean)} |")
    text.extend(["", "Positive differences favor DRL-Cox; negative ones do not. The "
                 "comparison is paired by seed and shift, with missing pairs excluded "
                 "and counted in `paired_summary.csv`.", "",
                 "`degradation_summary.csv` measures the score drop relative to the "
                 "same method's clean test set (positive = degradation). The "
                 "advantage-change columns in `paired_summary.csv` measure whether "
                 "DRL-Cox's advantage over regular Cox increases under shift.", "",
                 "The standard deviations describe variation across split seeds; they "
                 "are not confidence intervals. Inspect `gamma_runtime.png` and "
                 "`gamma_fit_summary.csv` and `fit_details.csv` for the "
                 "constraint-window cost trade-off.", "",
                 "Use `config.json`, `splits.csv`, and the raw rows to verify "
                 "what was run."])
    (out / "results.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    """Execute the end-to-end PyHealth contribution and write evidence files."""
    args = parse_args(argv)
    from pyhealth.datasets.whas500 import WHAS500Dataset, prepare_whas500_csv
    from pyhealth.datasets._whas500_data import (
        CONTINUOUS_FEATURES, FEATURE_NAMES, synthetic_whas500, write_whas500_csv,
    )
    from pyhealth.models.drl_cox import collect_survival_arrays
    from pyhealth.models._drl_cox_solver import _require_cvxpy
    from pyhealth.tasks.whas500_survival import WHAS500SurvivalPrediction

    # Fail early with a useful dependency message rather than after dataset caching.
    cp = _require_cvxpy(args.solver)
    import_optional("lifelines", "lifelines")
    import_optional("sksurv.metrics", "scikit-survival")
    import_optional("sksurv.util", "scikit-survival")
    import_optional("matplotlib", "matplotlib")

    feature_names = tuple(FEATURE_NAMES)
    if args.feature_set == "no-los":
        feature_names = tuple(name for name in feature_names if name != "los")
    elif args.feature_set == "continuous":
        feature_names = tuple(CONTINUOUS_FEATURES)
    if max(args.shifts) > len(feature_names):
        raise ValueError("a shift level exceeds the selected feature count")

    out = args.results_dir.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Choose a new results directory, not {out}")
    out.mkdir(parents=True, exist_ok=True)
    if args.data == "synthetic":
        features, times, events = synthetic_whas500(
            args.synthetic_n, args.synthetic_seed
        )
        write_whas500_csv(args.data_dir, features, times, events)
    elif args.data == "whas500":
        prepare_whas500_csv(args.data_dir)
    else:
        print(f"Reading canonical CSV at {args.data_dir}")

    dataset = WHAS500Dataset(
        args.data_dir, cache_dir=out / "pyhealth_cache", num_workers=1
    )
    task = WHAS500SurvivalPrediction(feature_names=feature_names)
    samples = dataset.set_task(task, num_workers=1)
    rows = [samples[i] for i in range(len(samples))]
    ids = [str(row["patient_id"]) for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("expected one unique sample per patient")
    # PyHealth's cache order can differ across machines. Stable IDs make the
    # independent seeds reproduce the same split on any input order.
    rows.sort(key=lambda row: str(row["patient_id"]))
    x, duration, event = collect_survival_arrays(rows)
    if args.data == "whas500" and (len(x) != 500 or int(event.sum()) != 215):
        raise ValueError(
            "Expected 500 WHAS500 rows and 215 events; use --data csv for subsets"
        )
    print(f"Dataset -> task: {len(x)} patients, {x.shape[1]} features, "
          f"{event.sum()} events, {len(x) - event.sum()} censored", flush=True)

    config = vars(args).copy()
    config["data_dir"] = str(args.data_dir.resolve())
    config["results_dir"] = str(out)
    config["feature_names"] = list(feature_names)
    config["n_patients"] = len(x)
    config["n_features"] = x.shape[1]
    config["n_events"] = int(event.sum())
    config["censoring_rate"] = float(1 - event.mean())
    config["solver_available"] = cp.installed_solvers()
    config["q"] = 2
    config["run_command"] = [sys.executable, *sys.argv]
    packages = ("pyhealth", "torch", "numpy", "pandas", "cvxpy", "clarabel",
                "lifelines", "scikit-survival", "matplotlib")
    versions = {}
    for package in packages:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = "not installed"
    config["versions"] = versions
    try:
        config["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        config["git_commit"] = None
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    metric_rows: list[dict[str, Any]] = []
    fit_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    split_rows: list[dict[str, Any]] = []
    expected = args.trials * (4 + len(args.gammas)) * len(args.shifts)
    try:
        for index in range(args.trials):
            seed = args.seed + index
            print(f"Trial {index + 1}/{args.trials} (seed={seed})", flush=True)
            run_trial(
                args, seed, samples, x, duration, event, feature_names,
                tuple(CONTINUOUS_FEATURES), metric_rows, fit_rows, failures, split_rows,
            )
            write_tables(out, metric_rows, fit_rows, failures, split_rows)
    finally:
        # Leave verifiable partial results even on interruption or a later error.
        raw, fits, summary, paired = write_tables(
            out, metric_rows, fit_rows, failures, split_rows
        )
        write_report(args, raw, summary, paired, failures, out, expected)
        plot_results(summary, fits, out)

    complete = int(raw[["c_index", "iauc"]].notna().all(axis=1).sum())
    n_drl = int((raw["model"] == "DRL-Cox").sum())
    print(
        f"Measured both metrics for {complete}/{expected} rows. Results: {out}",
        flush=True,
    )
    if n_drl == 0:
        raise RuntimeError("No successful DRL-Cox evaluations; inspect failures.csv")
    if complete < expected:
        print(
            "INCOMPLETE experiment; inspect failures.csv and results.md",
            file=sys.stderr,
        )
        if args.strict or args.profile == "smoke":
            raise RuntimeError("Some required evaluation rows are missing")


if __name__ == "__main__":
    main()
