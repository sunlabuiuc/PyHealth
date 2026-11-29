# Contributors: Kaiwen Xu, Jianning Jiang
# Georgia Tech: kxu47@gatech.edu, jjiang412@gatech.edu
# Paper: Imputation Strategies Under Clinical Presence:
#        Impact on Algorithmic Fairness (Jeanselme et al., 2022)
# Paper link: https://proceedings.mlr.press/v193/jeanselme22a.html
# arXiv: https://arxiv.org/abs/2208.06648
# Research code: https://github.com/Jeanselme/ClinicalPresenceFairness
# Description: Imputation reproduction and subgroup fairness evaluation.

"""
Original research: https://github.com/Jeanselme/ClinicalPresenceFairness
Run from repository root: python -m examples.short_term_survival_experiment
Only aggregate results are exported.
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import ParameterSampler, train_test_split
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from examples.short_term_survival_imputation import (
    STRATEGIES,
    get_observed_feature_mask,
    multiple_imputations,
)
from pyhealth.datasets import MIMIC3Dataset
from pyhealth.tasks import ShortTermSurvivalMIMIC3

C_VALUES = (0.01, 0.1, 1.0, 10.0)
PUBLISHED_AUC = dict(zip(STRATEGIES, [np.nan, 0.748, 0.742, 0.738, 0.786]))
COMPARISONS = (
    ("Ethnicity", "Black", "Non-Black", "Black", True),
    ("Gender", "Female", "Male", "Male", False),
    ("Insurance", "Non-private", "Private", "Private", False),
)
METRICS = (
    "auc",
    "fnr",
    "prioritization_rate",
    "fpr",
    "brier",
    "fpr_at_90_tpr",
    "tpr_at_10_fpr",
)


def load_lab_mapping(mapping_file, data_dir):
    """Load the MIMIC-Extract laboratory mapping."""
    mapping = pd.read_csv(mapping_file, dtype={"ITEMID": "Int64"})
    selected = mapping.loc[
        mapping["LEVEL2"].fillna("").str.strip().ne("")
        & pd.to_numeric(mapping["COUNT"], errors="coerce").gt(0)
        & mapping["STATUS"].eq("ready")
    ].copy()
    lab_file = data_dir / "D_LABITEMS.csv.gz"
    if not lab_file.exists():
        lab_file = data_dir / "D_LABITEMS.csv"
    labs = pd.read_csv(lab_file, usecols=["ITEMID"], dtype={"ITEMID": "Int64"})
    selected = (
        selected.loc[selected.ITEMID.isin(labs.ITEMID)]
        .dropna(subset=["ITEMID", "LEVEL1"])
        .copy()
    )
    selected["LEVEL1"] = selected.LEVEL1.astype(str).str.strip()
    selected = selected.loc[selected.LEVEL1.ne("")]
    if (selected.groupby("ITEMID").LEVEL1.nunique() > 1).any():
        raise ValueError("Conflicting laboratory mappings.")
    return {
        str(int(r.ITEMID)): r.LEVEL1
        for r in selected.drop_duplicates("ITEMID").itertuples(index=False)
    }


def load_samples(args):
    """Retrieve the validated PyHealth task samples."""
    dataset = MIMIC3Dataset(
        root=str(args.data_dir),
        tables=["labevents"],
        dataset_name="survival_dev" if args.dev else "survival_full",
        cache_dir=str(args.cache_dir),
        dev=args.dev,
        num_workers=1,
    )
    task = ShortTermSurvivalMIMIC3(
        lab_mapping=load_lab_mapping(args.mapping_file, args.data_dir),
        observation_anchor=args.anchor,
        observation_hours=args.hours,
        prediction_days=7,
        admission_selection="last",
    )
    sample_dataset = dataset.set_task(task, num_workers=1)
    samples = sorted(
        (sample_dataset[i] for i in range(len(sample_dataset))),
        key=lambda row: str(row["patient_id"]),
    )
    if len({str(s["patient_id"]) for s in samples}) != len(samples):
        raise ValueError("Expected one sample per patient.")
    X = np.asarray([s["lab_values"] for s in samples], dtype=float)
    y = np.asarray([int(s["label"]) for s in samples], dtype=int)
    demographics = pd.DataFrame(
        [{k: s[k] for k in ("ethnicity", "gender", "insurance")} for s in samples]
    )
    groups = pd.DataFrame(
        {
            "Black": demographics.ethnicity.fillna("")
            .str.upper()
            .str.contains("BLACK", regex=False),
            "Male": demographics.gender.fillna("").str.upper().eq("M"),
            "Private": demographics.insurance.fillna("").str.upper().eq("PRIVATE"),
        }
    )
    return X, y, groups, task.feature_names


def split_patients(y, seed):
    """Reproduce nested source, training, validation and test splitting."""
    indices = np.arange(len(y))
    # Preserve original row order after drawing the outer membership mask.
    source = np.sort(pd.Series(indices).sample(frac=0.8, random_state=seed).to_numpy())
    external = np.setdiff1d(indices, source)
    remaining, internal = train_test_split(source, train_size=0.9, random_state=seed)
    train, validation = train_test_split(remaining, train_size=0.9, random_state=seed)
    assert len(
        np.unique(np.concatenate([train, validation, internal, external]))
    ) == len(y)
    return train, validation, internal, external


def safe_auc(y, probabilities):
    return (
        float(roc_auc_score(y, probabilities))
        if np.unique(y).size == 2
        else float("nan")
    )


def fit_strategy(X, y, groups, train, validation, test, strategy, args):
    """Tune each draw independently and average its probabilities."""
    val_predictions, test_predictions, selected_cs = [], [], []
    candidates = list(
        ParameterSampler(
            {"C": list(C_VALUES)}, n_iter=len(C_VALUES), random_state=args.seed
        )
    )
    draws = multiple_imputations(
        X=X,
        train_indices=train,
        strategy=strategy,
        groups=groups.to_numpy(dtype=float),
        n_imputations=args.imputations,
        max_iter=args.iterations,
        seed=args.seed,
    )
    for number, completed in enumerate(draws, 1):
        if not np.isfinite(completed).all():
            raise ValueError(f"Invalid imputation: {strategy}")
        Z = StandardScaler().fit(completed[train]).transform(completed)
        best_score, best_model, best_c = -np.inf, None, None
        for candidate in candidates:
            model = LogisticRegression(
                C=candidate["C"], solver="sag", max_iter=1000, random_state=args.seed
            ).fit(Z[train], y[train])
            prediction = model.predict_proba(Z[validation])[:, 1]
            score = (
                model.score(Z[validation], y[validation])
                if args.selection_metric == "accuracy"
                else safe_auc(y[validation], prediction)
            )
            if np.isfinite(score) and score > best_score:
                best_score, best_model, best_c = score, model, candidate["C"]
        if best_model is None:
            raise ValueError("No valid validation model.")
        selected_cs.append(best_c)
        val_predictions.append(best_model.predict_proba(Z[validation])[:, 1])
        test_predictions.append(best_model.predict_proba(Z[test])[:, 1])
        print(
            f"  Draw {number}: C={best_c}, {args.selection_metric}={best_score:.4f}",
            flush=True,
        )
    return (
        np.mean(test_predictions, axis=0),
        selected_cs,
        safe_auc(y[validation], np.mean(val_predictions, axis=0)),
        np.std(test_predictions, axis=0),
    )


def risk_threshold(probabilities, fraction=0.3):
    """Fixed top-fraction threshold, rounding down and including ties."""
    count = int(len(probabilities) * fraction)
    if count == 0:
        return np.inf
    return float(pd.Series(probabilities).nlargest(count, keep="all").min())


def prioritize(probabilities, fraction=0.3):
    return probabilities >= risk_threshold(probabilities, fraction)


def operating_thresholds(y, probabilities):
    """Derive population ROC operating thresholds as in the notebook."""
    if np.unique(y).size != 2:
        return np.nan, np.nan
    fpr, tpr, thresholds = roc_curve(y, probabilities)
    # Modern sklearn uses infinity for the first ROC threshold. The older
    # finite sentinel is restored for interpolation compatibility.
    thresholds = thresholds.copy()
    if np.isinf(thresholds[0]):
        thresholds[0] = np.max(probabilities) + 1
    ts, fs = np.argsort(tpr), np.argsort(fpr)
    return np.interp(0.9, tpr[ts], thresholds[ts]), np.interp(
        0.1, fpr[fs], thresholds[fs]
    )


def calculate_metrics(y, probabilities, selected, mask, operating=None):
    labels, scores, decisions = y[mask], probabilities[mask], selected[mask]
    pos, neg = labels == 1, labels == 0
    result = {
        "n": len(labels),
        "deaths": int(pos.sum()),
        "auc": safe_auc(labels, scores),
        "fnr": float((~decisions[pos]).mean()) if pos.any() else np.nan,
        "prioritization_rate": float(decisions.mean()) if len(labels) else np.nan,
        "fpr": float(decisions[neg].mean()) if neg.any() else np.nan,
        "brier": float(np.mean((scores - labels) ** 2)) if len(labels) else np.nan,
        "fpr_at_90_tpr": np.nan,
        "tpr_at_10_fpr": np.nan,
    }
    if (
        operating is not None
        and pos.any()
        and neg.any()
        and np.isfinite(operating).all()
    ):
        fpr, tpr, thresholds = roc_curve(labels, scores)
        thresholds = thresholds.copy()
        if np.isinf(thresholds[0]):
            thresholds[0] = np.max(scores) + 1
        order = np.argsort(thresholds)
        result["fpr_at_90_tpr"] = float(
            np.interp(operating[0], thresholds[order], fpr[order])
        )
        result["tpr_at_10_fpr"] = float(
            np.interp(operating[1], thresholds[order], tpr[order])
        )
    return result


def group_masks(groups, n):
    yield "Overall", "All", np.ones(n, dtype=bool)
    for attribute, target, reference, column, positive in COMPARISONS:
        mask = groups[column].to_numpy(dtype=bool) == positive
        yield attribute, target, mask
        yield attribute, reference, ~mask


def evaluate_groups(y, probabilities, groups, strategy):
    selected = prioritize(probabilities)
    operating = operating_thresholds(y, probabilities)
    return [
        {
            "strategy": strategy,
            "attribute": attribute,
            "group": name,
            **calculate_metrics(y, probabilities, selected, mask, operating),
        }
        for attribute, name, mask in group_masks(groups, len(y))
    ]


def calculate_gaps(metrics):
    rows = []
    for strategy, subset in metrics.groupby("strategy", sort=False):
        for attribute, target, reference, _, _ in COMPARISONS:
            a = subset.loc[
                (subset.attribute == attribute) & (subset.group == target)
            ].iloc[0]
            b = subset.loc[
                (subset.attribute == attribute) & (subset.group == reference)
            ].iloc[0]
            rows.append(
                {
                    "strategy": strategy,
                    "attribute": attribute,
                    "target": target,
                    "reference": reference,
                    **{f"{m}_gap": a[m] - b[m] for m in METRICS},
                }
            )
    return pd.DataFrame(rows)


def bootstrap_metrics(y, probabilities, groups, strategy, repetitions, seed=42):
    """Resample within groups, retaining a fixed population threshold."""
    if repetitions <= 0:
        return []
    selected = prioritize(probabilities)
    operating = operating_thresholds(y, probabilities)
    draws = {}
    # Reset seed for each attribute, as in the original analysis notebook.
    previous = None
    for attribute, name, mask in group_masks(groups, len(y)):
        if attribute != previous:
            rng = np.random.RandomState(seed)
            previous = attribute
        indices = np.flatnonzero(mask)
        values = {m: [] for m in METRICS}
        for _ in range(repetitions):
            idx = (
                rng.choice(indices, size=len(indices), replace=True)
                if len(indices)
                else indices
            )
            metrics = calculate_metrics(
                y[idx],
                probabilities[idx],
                selected[idx],
                np.ones(len(idx), dtype=bool),
                operating,
            )
            for m in METRICS:
                values[m].append(metrics[m])
        draws[(attribute, name)] = {m: np.asarray(v) for m, v in values.items()}
    for attribute, target, reference, _, _ in COMPARISONS:
        draws[(attribute, f"{target} minus {reference}")] = {
            f"{m}_gap": draws[(attribute, target)][m] - draws[(attribute, reference)][m]
            for m in METRICS
        }
    rows = []
    for (attribute, name), metrics in draws.items():
        for metric, values in metrics.items():
            valid = values[np.isfinite(values)]
            n = len(valid)
            mean, std = (
                (float(valid.mean()), float(valid.std())) if n else (np.nan, np.nan)
            )
            low, high = np.percentile(valid, [2.5, 97.5]) if n else (np.nan, np.nan)
            half = 1.96 * std / np.sqrt(n) if n else np.nan
            rows.append(
                {
                    "strategy": strategy,
                    "attribute": attribute,
                    "group": name,
                    "metric": metric,
                    "bootstrap_mean": mean,
                    "bootstrap_std": std,
                    "lower_95": low,
                    "upper_95": high,
                    "authors_mean_lower_95": mean - half,
                    "authors_mean_upper_95": mean + half,
                    "valid_bootstraps": n,
                }
            )
    return rows


def run_experiment(args):
    started = time.perf_counter()
    X, y, groups, names = load_samples(args)
    train, validation, internal, external = split_patients(y, args.seed)
    test = np.sort(np.concatenate([internal, external]))
    print(
        f"Patients: {len(y)}; features: {X.shape[1]}; "
        f"deaths: {y.sum()}; missingness: {np.isnan(X).mean():.2%}"
    )
    for name, idx in [
        ("Training", train),
        ("Validation", validation),
        ("Internal", internal),
        ("External", external),
        ("Combined test", test),
    ]:
        print(f"{name}: {len(idx)} patients, {y[idx].sum()} deaths")
    keep = get_observed_feature_mask(X, train)
    print(
        "Excluded training features:",
        [name for name, flag in zip(names, keep) if not flag],
    )
    overall, subgroups, intervals = [], [], []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=args.threads):
        for strategy in args.strategies:
            start = time.perf_counter()
            print(f"\nStrategy: {strategy}", flush=True)
            p, cs, val_auc, pred_std = fit_strategy(
                X, y, groups, train, validation, test, strategy, args
            )
            metrics = evaluate_groups(y[test], p, groups.iloc[test], strategy)
            boot = bootstrap_metrics(
                y[test],
                p,
                groups.iloc[test],
                strategy,
                args.bootstrap,
                args.bootstrap_seed,
            )
            boot_auc = next(
                (
                    r["bootstrap_mean"]
                    for r in boot
                    if r["attribute"] == "Overall" and r["metric"] == "auc"
                ),
                np.nan,
            )
            auc = safe_auc(y[test], p)
            overall.append(
                {
                    "strategy": strategy,
                    "best_c": ",".join(map(str, cs)),
                    "validation_auc": val_auc,
                    "test_auc": auc,
                    "bootstrap_mean_auc": boot_auc,
                    "internal_auc": safe_auc(
                        y[test][np.isin(test, internal)], p[np.isin(test, internal)]
                    ),
                    "external_auc": safe_auc(
                        y[test][np.isin(test, external)], p[np.isin(test, external)]
                    ),
                    "published_auc": PUBLISHED_AUC[strategy],
                    "auc_difference": boot_auc - PUBLISHED_AUC[strategy],
                    "mean_prediction_std": float(pred_std.mean()),
                    "runtime_seconds": time.perf_counter() - start,
                }
            )
            subgroups.extend(metrics)
            intervals.extend(boot)
            # Checkpoint aggregate outputs after every completed strategy.
            pd.DataFrame(overall).to_csv(
                args.output_dir / "overall_results.csv", index=False
            )
            frame = pd.DataFrame(subgroups)
            frame.to_csv(args.output_dir / "subgroup_results.csv", index=False)
            calculate_gaps(frame).to_csv(
                args.output_dir / "fairness_gaps.csv", index=False
            )
            if intervals:
                pd.DataFrame(intervals).to_csv(
                    args.output_dir / "bootstrap_intervals.csv", index=False
                )
            print(
                f"Combined AUC: {auc:.4f}; bootstrap mean AUC: {boot_auc:.4f}",
                flush=True,
            )
    print(pd.DataFrame(overall).round(4).to_string(index=False))
    print(
        f"\nResults: {args.output_dir}\n"
        f"Runtime: {time.perf_counter() - started:.2f} seconds\n"
        "[OK] Experiment complete"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data-dir", "mapping-file", "cache-dir", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--anchor", choices=["hospital", "icu"], default="hospital")
    for name, default in [
        ("hours", 24),
        ("imputations", 10),
        ("iterations", 10),
        ("bootstrap", 100),
        ("seed", 0),
        ("bootstrap-seed", 42),
        ("threads", 4),
    ]:
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument(
        "--strategies", nargs="+", choices=STRATEGIES, default=list(STRATEGIES)
    )
    parser.add_argument(
        "--selection-metric", choices=["accuracy", "auc"], default="accuracy"
    )
    return parser.parse_args()


if __name__ == "__main__":
    run_experiment(parse_args())
