"""Full SUPPORT2 experiment; run from package root with python -m examples.support2_survival_deepcoxph."""

from pprint import pprint
from deepcoxph import *
from deepcoxph.training import train_dcph
from deepcoxph.evaluation import evaluate_survival_model
from deepcoxph.censoring import simulate_additional_censoring
import copy, time
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
display = print

from ucimlrepo import fetch_ucirepo

support2 = fetch_ucirepo(id=880)

df = support2.data.original

print("Dataset shape:", df.shape)
print("Columns:", df.columns.tolist())

display(df.head())

import numpy as np
import pandas as pd
import torch

SEED = 2026

np.random.seed(SEED)
torch.manual_seed(SEED)

# Survival outcomes
T_raw = df["d.time"].to_numpy(dtype=np.float32)
D_raw = df["death"].to_numpy(dtype=np.float32)

# Validate survival outcomes
assert np.isfinite(T_raw).all()
assert np.isfinite(D_raw).all()
assert (T_raw > 0).all()
assert set(np.unique(D_raw)) == {0, 1}

print("Total patients:", len(df))
print("Death events:", int(D_raw.sum()))
print("Censored patients:", int((D_raw == 0).sum()))
print(f"Censoring rate: {(D_raw == 0).mean():.2%}")

print("Minimum follow-up:", T_raw.min())
print("Maximum follow-up:", T_raw.max())

print("Unique follow-up times:", len(np.unique(T_raw)))
print("Repeated follow-up times:", len(T_raw) - len(np.unique(T_raw)))

feature_cols = [
    # Demographics
    "age", "sex", "race",

    # Diagnosis
    "dzgroup", "dzclass",

    # Comorbidities
    "num.co", "diabetes", "dementia", "ca",

    # Neurological
    "scoma",

    # Vital signs
    "meanbp", "hrt", "resp", "temp",

    # Laboratory results
    "wblc", "pafi", "alb", "bili",
    "crea", "sod", "ph", "glucose", "bun"
]

X_raw = df[feature_cols].copy()

print("Number of patients:", len(X_raw))
print("Number of raw features:", len(feature_cols))
print("Feature matrix shape:", X_raw.shape)

print("\nMissing values (%):")
print(
    (X_raw.isna().mean() * 100)
    .sort_values(ascending=False)
    .round(2)
)

print("\nCategorical features:")
print(X_raw.select_dtypes(
    include=["object", "category", "string"]
).columns.tolist())

print("\nNumerical features:")
print(X_raw.select_dtypes(
    include=["number"]
).columns.tolist())

from sklearn.model_selection import train_test_split

(
    X_train_raw, X_test_raw,
    T_train_raw, T_test_raw,
    D_train_raw, D_test_raw
) = train_test_split(
    X_raw,
    T_raw,
    D_raw,
    test_size=0.2,
    random_state=SEED,
    stratify=D_raw
)

print("Development patients:", len(X_train_raw))
print("Test patients:", len(X_test_raw))

print(f"Development censoring rate: "f"{(D_train_raw == 0).mean():.2%}")

print(f"Test censoring rate: "f"{(D_test_raw == 0).mean():.2%}")

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

categorical_cols = [
    "sex", "race", "dzgroup", "dzclass", "ca"
]

numerical_cols = [
    col for col in feature_cols
    if col not in categorical_cols
]

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    ))
])

preprocessor = ColumnTransformer([
    ("numerical", numerical_pipeline, numerical_cols),
    ("categorical", categorical_pipeline, categorical_cols)
])

print("Numerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))
print("Preprocessing pipeline created successfully!")

test_log_risk = torch.log(
    torch.tensor([2.0, 3.0, 4.0])
).requires_grad_()

test_times = torch.tensor([100.0, 100.0, 200.0])
test_events = torch.tensor([1.0, 1.0, 1.0])

loss = cox_partial_llk_loss(
    test_log_risk,
    test_times,
    test_events
)

expected_loss = -(
    np.log(2 / 9)
    + np.log(3 / 9)
    + np.log(4 / 4)
) / 3

print(f"Computed loss: {loss.item():.6f}")
print(f"Expected loss: {expected_loss:.6f}")

assert np.isclose(
    loss.item(), expected_loss, atol=1e-6
)

loss.backward()

print("Gradients:", test_log_risk.grad)

assert torch.isfinite(test_log_risk.grad).all()

print("Breslow tie handling test passed!")

(
    X_fit_raw, X_val_raw,
    T_fit_raw, T_val_raw,
    D_fit_raw, D_val_raw
) = train_test_split(
    X_train_raw,
    T_train_raw,
    D_train_raw,
    test_size=0.2,
    random_state=SEED,
    stratify=D_train_raw
)

print("Training patients:", len(X_fit_raw))
print("Validation patients:", len(X_val_raw))
print("Independent test patients:", len(X_test_raw))

from sklearn.base import clone

baseline_preprocessor = clone(preprocessor)

X_fit_processed = baseline_preprocessor.fit_transform(
    X_fit_raw
)

X_val_processed = baseline_preprocessor.transform(
    X_val_raw
)

print("Training shape:", X_fit_processed.shape)
print("Validation shape:", X_val_processed.shape)

print("Processed feature names:")
print(baseline_preprocessor.get_feature_names_out())

X_fit = torch.tensor(
    X_fit_processed, dtype=torch.float32
)

X_val = torch.tensor(
    X_val_processed, dtype=torch.float32
)

T_fit = torch.tensor(T_fit_raw, dtype=torch.float32)
D_fit = torch.tensor(D_fit_raw, dtype=torch.float32)

T_val = torch.tensor(T_val_raw, dtype=torch.float32)
D_val = torch.tensor(D_val_raw, dtype=torch.float32)

assert torch.isfinite(X_fit).all()
assert torch.isfinite(X_val).all()

print("X_fit:", X_fit.shape)
print("T_fit:", T_fit.shape)
print("D_fit:", D_fit.shape)

print("X_val:", X_val.shape)
print("T_val:", T_val.shape)
print("D_val:", D_val.shape)

print("Input dimensions:", X_fit.shape[1])
print("Data preparation completed!")

import copy
import time



# Train baseline using the reusable function
best_model, baseline_history = train_dcph(
    X_fit, T_fit, D_fit,
    X_val, T_val, D_val
)

from sksurv.metrics import concordance_index_censored

best_model.eval()

with torch.no_grad():
    val_log_risk = best_model(X_val).cpu().numpy()

val_c_index = concordance_index_censored(
    D_val.cpu().numpy().astype(bool),
    T_val.cpu().numpy(),
    val_log_risk
)[0]

print(f"Harrell's C-index: {val_c_index:.4f}")

base_times, base_cumhaz = fit_breslow_hazard(
    best_model,
    X_fit,
    T_fit,
    D_fit
)

eval_times = np.array([30, 90, 180, 365, 730])

val_survival = predict_survival(
    best_model,
    X_val,
    eval_times,
    base_times,
    base_cumhaz
)

print("Baseline event times:", len(base_times))
print("Survival prediction shape:", val_survival.shape)
print("Evaluation times:", eval_times)

print("\nFirst 5 patients:")
print(val_survival[:5].round(4))

print("\nMaximum training follow-up:", T_fit.max().item())
print("Maximum validation follow-up:", T_val.max().item())

from sksurv.util import Surv
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    brier_score,
    integrated_brier_score
)



# Evaluate baseline model on validation data
baseline_results = evaluate_survival_model(
    best_model,
    X_fit, T_fit, D_fit,
    X_val, T_val, D_val
)

print("===== SUPPORT2 DeepCoxPH Baseline =====")

print(f"Harrell's C-index: {baseline_results['harrell_c']:.4f}")
print(f"Uno's IPCW C-index: {baseline_results['uno_c']:.4f}")
print(f"Mean tAUC:         {baseline_results['mean_auc']:.4f}")
print(f"Integrated Brier:  {baseline_results['ibs']:.4f}")

print("\n===== Time-specific Metrics =====")

display(pd.DataFrame({
    "Time (days)": baseline_results["eval_times"],
    "Time-dependent AUC": baseline_results["auc_scores"],
    "Brier Score": baseline_results["brier_scores"]
}).round(4))

from itertools import product

param_grid = {
    "hidden_layers": [
        (32,),
        (64,),
        (100,),
        (128,),
        (64, 32),
        (128, 64)
    ],
    "dropout": [0.0, 0.1, 0.3],
    "lr": [1e-4, 1e-3, 3e-3]
}

configs = [
    dict(zip(param_grid.keys(), values))
    for values in product(*param_grid.values())
]

tuning_results = []
tuned_best_model = None
tuned_best_config = None
tuned_best_history = None
tuned_best_ibs = float("inf")

start_time = time.perf_counter()

print("Total configurations:", len(configs))

for i, config in enumerate(configs, start=1):

    candidate_model, history = train_dcph(
        X_fit, T_fit, D_fit,
        X_val, T_val, D_val,
        **config,
        weight_decay=1e-4,
        max_epochs=300,
        patience=20,
        seed=SEED,
        verbose=False
    )

    metrics = evaluate_survival_model(
        candidate_model,
        X_fit, T_fit, D_fit,
        X_val, T_val, D_val
    )

    result = {
        **config,
        "best_epoch": history["best_epoch"],
        "val_loss": history["best_val_loss"],
        "harrell_c": metrics["harrell_c"],
        "uno_c": metrics["uno_c"],
        "mean_auc": metrics["mean_auc"],
        "ibs": metrics["ibs"],
        "training_time": history["training_time"]
    }

    tuning_results.append(result)

    # Select the model with the lowest validation IBS
    if metrics["ibs"] < tuned_best_ibs:
        tuned_best_ibs = metrics["ibs"]
        tuned_best_model = copy.deepcopy(candidate_model)
        tuned_best_config = config.copy()
        tuned_best_history = copy.deepcopy(history)

    print(
        f"[{i:02d}/{len(configs)}] "
        f"{config} | "
        f"C-index: {metrics['harrell_c']:.4f} | "
        f"AUC: {metrics['mean_auc']:.4f} | "
        f"IBS: {metrics['ibs']:.4f}"
    )

tuning_df = (
    pd.DataFrame(tuning_results)
    .sort_values("ibs")
    .reset_index(drop=True)
)

# Save experimental results
tuning_df.to_csv(
    "support2_dcph_tuning_results.csv",
    index=False
)

print(
    f"\nTotal tuning time: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

print("\n===== Best Configuration =====")
print(tuned_best_config)

print("\n===== Top 10 Configurations =====")
display(tuning_df.head(10).round(6))

import matplotlib.pyplot as plt

# Best IBS for each hyperparameter value
fig, axes = plt.subplots(1, 3, figsize=(17, 5))

parameters = [
    ("hidden_layers", "Hidden Layer Architecture"),
    ("dropout", "Dropout Rate"),
    ("lr", "Learning Rate")
]

for ax, (param, title) in zip(axes, parameters):

    grouped = tuning_df.groupby(param)["ibs"].agg(
        ["min", "mean", "std"]
    )

    labels = grouped.index.astype(str)

    ax.bar(
        labels,
        grouped["mean"],
        yerr=grouped["std"],
        capsize=4,
        alpha=0.7,
        label="Mean ± SD"
    )

    ax.scatter(
        labels,
        grouped["min"],
        marker="D",
        label="Best IBS",
        zorder=3
    )

    ax.axhline(
        baseline_results["ibs"],
        linestyle="--",
        label="Baseline IBS"
    )

    ax.set_title(title)
    ax.set_ylabel("Integrated Brier Score")
    ax.tick_params(axis="x", rotation=30)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)

plt.suptitle(
    "DeepCoxPH Hyperparameter Sensitivity on SUPPORT2"
)

plt.tight_layout()

plt.savefig(
    "support2_hyperparameter_sensitivity.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

from sklearn.model_selection import StratifiedKFold
from sklearn.base import clone

cv_configs = {
    "Baseline": {
        "hidden_layers": (100,),
        "dropout": 0.1,
        "lr": 1e-3
    },
    "Tuned A": {
        "hidden_layers": (64, 32),
        "dropout": 0.3,
        "lr": 1e-3
    },
    "Tuned B": {
        "hidden_layers": (64,),
        "dropout": 0.3,
        "lr": 1e-3
    }
}

skf = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=SEED
)

cv_results = []
start_time = time.perf_counter()

for fold, (dev_idx, eval_idx) in enumerate(
    skf.split(X_train_raw, D_train_raw),
    start=1
):
    print(f"\n===== Fold {fold}/5 =====")

    # Outer fold split
    X_dev_raw = X_train_raw.iloc[dev_idx]
    T_dev = T_train_raw[dev_idx]
    D_dev = D_train_raw[dev_idx]

    X_fold_eval_raw = X_train_raw.iloc[eval_idx]
    T_fold_eval_raw = T_train_raw[eval_idx]
    D_fold_eval_raw = D_train_raw[eval_idx]

    # Inner split for early stopping
    (
        X_inner_train_raw,
        X_inner_val_raw,
        T_inner_train_raw,
        T_inner_val_raw,
        D_inner_train_raw,
        D_inner_val_raw
    ) = train_test_split(
        X_dev_raw,
        T_dev,
        D_dev,
        test_size=0.2,
        random_state=SEED + fold,
        stratify=D_dev
    )

    # Fit preprocessing on inner training data only
    fold_preprocessor = clone(preprocessor)

    X_inner_train = torch.tensor(
        fold_preprocessor.fit_transform(X_inner_train_raw),
        dtype=torch.float32
    )

    X_inner_val = torch.tensor(
        fold_preprocessor.transform(X_inner_val_raw),
        dtype=torch.float32
    )

    X_fold_eval = torch.tensor(
        fold_preprocessor.transform(X_fold_eval_raw),
        dtype=torch.float32
    )

    # Convert survival outcomes to tensors
    T_inner_train = torch.tensor(
        T_inner_train_raw, dtype=torch.float32
    )
    D_inner_train = torch.tensor(
        D_inner_train_raw, dtype=torch.float32
    )

    T_inner_val = torch.tensor(
        T_inner_val_raw, dtype=torch.float32
    )
    D_inner_val = torch.tensor(
        D_inner_val_raw, dtype=torch.float32
    )

    T_fold_eval = torch.tensor(
        T_fold_eval_raw, dtype=torch.float32
    )
    D_fold_eval = torch.tensor(
        D_fold_eval_raw, dtype=torch.float32
    )

    # Evaluate all three configurations
    for config_name, config in cv_configs.items():

        fold_model, history = train_dcph(
            X_inner_train,
            T_inner_train,
            D_inner_train,
            X_inner_val,
            T_inner_val,
            D_inner_val,
            **config,
            weight_decay=1e-4,
            max_epochs=300,
            patience=20,
            seed=SEED + fold,
            verbose=False
        )

        metrics = evaluate_survival_model(
            fold_model,
            X_inner_train,
            T_inner_train,
            D_inner_train,
            X_fold_eval,
            T_fold_eval,
            D_fold_eval
        )

        cv_results.append({
            "configuration": config_name,
            "fold": fold,
            "best_epoch": history["best_epoch"],
            "harrell_c": metrics["harrell_c"],
            "uno_c": metrics["uno_c"],
            "mean_auc": metrics["mean_auc"],
            "ibs": metrics["ibs"]
        })

        print(
            f"{config_name:10s} | "
            f"Epoch: {history['best_epoch']:3d} | "
            f"C-index: {metrics['harrell_c']:.4f} | "
            f"AUC: {metrics['mean_auc']:.4f} | "
            f"IBS: {metrics['ibs']:.4f}"
        )

cv_df = pd.DataFrame(cv_results)

cv_summary = cv_df.groupby("configuration")[
    ["harrell_c", "uno_c", "mean_auc", "ibs"]
].agg(["mean", "std"])

cv_df.to_csv(
    "support2_dcph_cv_results.csv",
    index=False
)

cv_summary.to_csv(
    "support2_dcph_cv_summary.csv"
)

print("\n===== 5-Fold CV Summary =====")
display(cv_summary.round(4))

print(
    f"\nTotal CV time: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

final_config = {
    "hidden_layers": (64,),
    "dropout": 0.3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "max_epochs": 300,
    "patience": 20
}

print("Final selected configuration:")
print(final_config)

original_censoring = 1.0 - D_fit.mean().item()

censoring_levels = [
    original_censoring,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8
]

censoring_datasets = {}
censoring_stats = []

for target in censoring_levels:

    T_censored, D_censored = (
        simulate_additional_censoring(
            T_fit,
            D_fit,
            target_censoring=target,
            seed=SEED
        )
    )

    # Validate censoring logic
    assert torch.all(T_censored > 0)
    assert torch.all(T_censored <= T_fit)
    assert torch.all(D_censored <= D_fit)

    actual_rate = 1.0 - D_censored.mean().item()

    censoring_datasets[target] = (
        T_censored,
        D_censored
    )

    censoring_stats.append({
        "target_censoring": target,
        "actual_censoring": actual_rate,
        "total_patients": len(T_censored),
        "observed_events": int(D_censored.sum().item()),
        "censored_patients": int(
            (D_censored == 0).sum().item()
        ),
        "median_followup": T_censored.median().item(),
        "max_followup": T_censored.max().item(),
        "at_risk_day_730": int(
            (T_censored >= 730).sum().item()
        ),
        "last_event_time": T_censored[
            D_censored == 1
        ].max().item()
    })

censoring_stats_df = pd.DataFrame(censoring_stats)

display(censoring_stats_df.round(4))

ablation_seeds = [
    2026, 2027, 2028, 2029, 2030
]

short_horizons = (30, 60, 90)
long_horizons = (30, 90, 180, 365, 730)

ablation_results = []

start_time = time.perf_counter()

for seed in ablation_seeds:

    print(f"\n===== Seed {seed} =====")

    for target in censoring_levels:

        # Introduce additional censoring
        T_censored, D_censored = (
            simulate_additional_censoring(
                T_fit,
                D_fit,
                target_censoring=target,
                seed=seed
            )
        )

        actual_rate = (
            1.0 - D_censored.mean().item()
        )

        # Train with fixed model configuration
        ablation_model, history = train_dcph(
            X_fit,
            T_censored,
            D_censored,
            X_val,
            T_val,
            D_val,
            **final_config,
            seed=seed,
            verbose=False
        )

        last_event = T_censored[
            D_censored == 1
        ].max().item()

        evaluation_groups = {
            "Short-term": short_horizons
        }

        if target <= 0.5:
            evaluation_groups["Long-term"] = long_horizons

        for group, horizons in evaluation_groups.items():

            # Check training follow-up support
            if last_event < horizons[-1]:
                print(
                    f"Skipping {group}: "
                    f"insufficient event-time support"
                )
                continue

            metrics = evaluate_survival_model(
                ablation_model,
                X_fit,
                T_censored,
                D_censored,
                X_val,
                T_val,
                D_val,
                eval_times=horizons,
                T_reference=T_fit,
                D_reference=D_fit
            )

            ablation_results.append({
                "seed": seed,
                "target_censoring": target,
                "actual_censoring": actual_rate,
                "evaluation_group": group,
                "observed_events": int(
                    D_censored.sum().item()
                ),
                "at_risk_at_horizon": int(
                    (T_censored >= horizons[-1]).sum().item()
                ),
                "best_epoch": history["best_epoch"],
                "harrell_c": metrics["harrell_c"],
                "uno_c": metrics["uno_c"],
                "mean_auc": metrics["mean_auc"],
                "ibs": metrics["ibs"]
            })

            print(
                f"Censoring: {actual_rate:.1%} | "
                f"{group:10s} | "
                f"C-index: {metrics['harrell_c']:.4f} | "
                f"AUC: {metrics['mean_auc']:.4f} | "
                f"IBS: {metrics['ibs']:.4f}"
            )

ablation_df = pd.DataFrame(ablation_results)

ablation_summary = ablation_df.groupby(
    ["evaluation_group", "target_censoring"]
)[
    ["harrell_c", "uno_c", "mean_auc", "ibs"]
].agg(["mean", "std", "count"])

ablation_df.to_csv(
    "support2_censoring_ablation_results.csv",
    index=False
)

ablation_summary.to_csv(
    "support2_censoring_ablation_summary.csv"
)

print("\n===== Censoring Ablation Summary =====")

display(ablation_summary.round(4))

print(
    f"\nTotal ablation time: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

import matplotlib.pyplot as plt

metric_labels = {
    "harrell_c": "Harrell's C-index",
    "uno_c": "Uno's IPCW C-index",
    "mean_auc": "Mean Time-dependent AUC",
    "ibs": "Integrated Brier Score"
}

fig, axes = plt.subplots(
    2, 2,
    figsize=(13, 9)
)

for ax, (metric, label) in zip(
    axes.flat,
    metric_labels.items()
):

    for group in ["Short-term", "Long-term"]:

        subset = ablation_df[
            ablation_df["evaluation_group"] == group
        ]

        stats = (
            subset.groupby("target_censoring")[metric]
            .agg(["mean", "std"])
            .sort_index()
        )

        x = stats.index.to_numpy() * 100
        mean = stats["mean"].to_numpy()
        std = stats["std"].to_numpy()

        ax.errorbar(
            x,
            mean,
            yerr=std,
            marker="o",
            linewidth=2,
            capsize=4,
            label=group
        )

    ax.set_xlabel("Training Censoring Rate (%)")
    ax.set_ylabel(label)
    ax.set_title(label)
    ax.set_xticks([31.9, 40, 50, 60, 70, 80])
    ax.grid(alpha=0.3)
    ax.legend()

fig.suptitle(
    "Effect of Additional Censoring on DeepCoxPH\n"
    "SUPPORT2 Dataset — Five Random Seeds",
    fontsize=15
)

plt.tight_layout()

plt.savefig(
    "support2_censoring_ablation.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "support2_censoring_ablation.svg",
    bbox_inches="tight"
)

plt.show()

final_preprocessor = clone(preprocessor)

X_final_train = torch.tensor(
    final_preprocessor.fit_transform(X_train_raw),
    dtype=torch.float32
)

X_final_test = torch.tensor(
    final_preprocessor.transform(X_test_raw),
    dtype=torch.float32
)

T_final_train = torch.tensor(
    T_train_raw, dtype=torch.float32
)

D_final_train = torch.tensor(
    D_train_raw, dtype=torch.float32
)

T_final_test = torch.tensor(
    T_test_raw, dtype=torch.float32
)

D_final_test = torch.tensor(
    D_test_raw, dtype=torch.float32
)

assert torch.isfinite(X_final_train).all()
assert torch.isfinite(X_final_test).all()

final_epochs = int(
    cv_df.loc[
        cv_df["configuration"] == "Tuned B",
        "best_epoch"
    ].median()
)

print("Training shape:", X_final_train.shape)
print("Test shape:", X_final_test.shape)

print(
    "Training censoring:",
    f"{1 - D_final_train.mean().item():.2%}"
)

print(
    "Test censoring:",
    f"{1 - D_final_test.mean().item():.2%}"
)

print("Final training epochs:", final_epochs)

torch.manual_seed(SEED)

final_model = DeepCoxPH(
    in_features=X_final_train.shape[1],
    hidden_layers=[64],
    dropout=0.3
)

final_optimizer = torch.optim.Adam(
    final_model.parameters(),
    lr=1e-3,
    weight_decay=1e-4
)

final_train_losses = []

start_time = time.perf_counter()

for epoch in range(final_epochs):

    final_model.train()
    final_optimizer.zero_grad()

    log_risk = final_model(X_final_train)

    loss = cox_partial_llk_loss(
        log_risk,
        T_final_train,
        D_final_train
    )

    loss.backward()
    final_optimizer.step()

    final_train_losses.append(loss.item())

    if (
        epoch == 0
        or (epoch + 1) % 10 == 0
        or epoch + 1 == final_epochs
    ):
        print(
            f"Epoch [{epoch+1}/{final_epochs}] | "
            f"Loss: {loss.item():.6f}"
        )

final_model.eval()

print("\nFinal model training completed.")

print(
    f"Training time: "
    f"{time.perf_counter() - start_time:.2f} seconds"
)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in final_model.parameters()
        if p.requires_grad
    )
)

final_test_results = evaluate_survival_model(
    final_model,
    X_final_train,
    T_final_train,
    D_final_train,
    X_final_test,
    T_final_test,
    D_final_test,
    eval_times=(30, 90, 180, 365, 730)
)

final_metrics_df = pd.DataFrame({
    "Metric": [
        "Harrell's C-index",
        "Uno's IPCW C-index",
        "Mean Time-dependent AUC",
        "Integrated Brier Score"
    ],
    "Test Performance": [
        final_test_results["harrell_c"],
        final_test_results["uno_c"],
        final_test_results["mean_auc"],
        final_test_results["ibs"]
    ]
})

final_horizon_df = pd.DataFrame({
    "Time (days)": final_test_results["eval_times"],
    "Time-dependent AUC": final_test_results["auc_scores"],
    "Brier Score": final_test_results["brier_scores"]
})

print("===== Independent Test Results =====")
display(final_metrics_df.round(6))

print("\n===== Time-specific Performance =====")
display(final_horizon_df.round(6))

# Save final experimental results
final_metrics_df.to_csv(
    "support2_final_test_metrics.csv",
    index=False
)

final_horizon_df.to_csv(
    "support2_final_test_horizons.csv",
    index=False
)

from sksurv.nonparametric import kaplan_meier_estimator

# Estimate baseline cumulative hazard
final_base_times, final_base_cumhaz = fit_breslow_hazard(
    final_model,
    X_final_train,
    T_final_train,
    D_final_train
)

# Predict log-risk scores
final_model.eval()

with torch.no_grad():
    train_log_risk = (
        final_model(X_final_train).cpu().numpy()
    )

    test_log_risk = (
        final_model(X_final_test).cpu().numpy()
    )

# Define risk thresholds using training data only
low_threshold, high_threshold = np.quantile(
    train_log_risk,
    [1/3, 2/3]
)

risk_groups = np.where(
    test_log_risk <= low_threshold,
    "Low Risk",
    np.where(
        test_log_risk <= high_threshold,
        "Medium Risk",
        "High Risk"
    )
)

# Predict survival probabilities
plot_times = np.linspace(0, 730, 300)

test_survival = predict_survival(
    final_model,
    X_final_test,
    plot_times,
    final_base_times,
    final_base_cumhaz
)

# Plot predicted and observed survival
fig, ax = plt.subplots(figsize=(10, 7))

for group in [
    "Low Risk",
    "Medium Risk",
    "High Risk"
]:

    mask = risk_groups == group

    # Mean predicted survival
    mean_survival = test_survival[mask].mean(axis=0)

    line, = ax.step(
        plot_times,
        mean_survival,
        where="post",
        linewidth=2,
        label=f"{group}: Predicted (n={mask.sum()})"
    )

    # Observed Kaplan-Meier survival
    km_times, km_survival = kaplan_meier_estimator(
        D_final_test.cpu().numpy()[mask].astype(bool),
        T_final_test.cpu().numpy()[mask]
    )

    ax.step(
        np.r_[0, km_times],
        np.r_[1, km_survival],
        where="post",
        linestyle="--",
        color=line.get_color(),
        linewidth=1.8,
        label=f"{group}: Kaplan-Meier"
    )

ax.set_xlabel("Time (days)")
ax.set_ylabel("Survival Probability")

ax.set_title(
    "DeepCoxPH: Predicted vs. Observed Survival\n"
    "SUPPORT2 Independent Test Set"
)

ax.set_xlim(0, 730)
ax.set_ylim(0, 1.05)
ax.legend()
ax.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "support2_final_survival_curves.png",
    dpi=300,
    bbox_inches="tight"
)

plt.savefig(
    "support2_final_survival_curves.svg",
    bbox_inches="tight"
)

plt.show()

print("\n===== Risk Group Distribution =====")
print(pd.Series(risk_groups).value_counts())

fig, axes = plt.subplots(1, 3, figsize=(17, 5))

# Training loss
axes[0].plot(
    np.arange(1, len(final_train_losses) + 1),
    final_train_losses
)

axes[0].set_title("Final Model Training Loss")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Cox Partial Likelihood Loss")

# Time-dependent AUC
axes[1].plot(
    final_test_results["eval_times"],
    final_test_results["auc_scores"],
    marker="o",
    linewidth=2
)

axes[1].set_title("Time-dependent AUC")
axes[1].set_xlabel("Time (days)")
axes[1].set_ylabel("AUC")
axes[1].set_ylim(0.5, 1.0)

# Brier Score
axes[2].plot(
    final_test_results["eval_times"],
    final_test_results["brier_scores"],
    marker="o",
    linewidth=2
)

axes[2].set_title("Time-dependent Brier Score")
axes[2].set_xlabel("Time (days)")
axes[2].set_ylabel("Brier Score")
axes[2].set_ylim(0, 0.3)

for ax in axes:
    ax.grid(alpha=0.3)

fig.suptitle(
    "DeepCoxPH Final Model Performance on SUPPORT2",
    fontsize=15
)

plt.tight_layout()

for extension in ["png", "svg"]:
    plt.savefig(
        f"support2_final_performance.{extension}",
        dpi=300,
        bbox_inches="tight"
    )

plt.show()

import os
import joblib
import json

os.makedirs("support2_artifacts", exist_ok=True)

# 1. Save model weights and configuration
torch.save(
    {
        "model_state_dict": final_model.state_dict(),
        "in_features": X_final_train.shape[1],
        "hidden_layers": [64],
        "dropout": 0.3,
        "epochs": final_epochs,
        "learning_rate": 1e-3,
        "weight_decay": 1e-4,
        "seed": SEED
    },
    "support2_artifacts/deepcoxph_model.pt"
)

# 2. Save fitted preprocessor
joblib.dump(
    final_preprocessor,
    "support2_artifacts/preprocessor.joblib"
)

# 3. Save baseline cumulative hazard
np.savez(
    "support2_artifacts/baseline_hazard.npz",
    base_times=final_base_times,
    base_cumhaz=final_base_cumhaz
)

# 4. Save feature configuration
feature_config = {
    "raw_features": feature_cols,
    "categorical_features": categorical_cols,
    "numerical_features": numerical_cols,
    "processed_features": (
        final_preprocessor
        .get_feature_names_out()
        .tolist()
    )
}

with open(
    "support2_artifacts/feature_config.json",
    "w"
) as f:
    json.dump(feature_config, f, indent=4)

# 5. Save training history
pd.DataFrame({
    "epoch": np.arange(1, final_epochs + 1),
    "training_loss": final_train_losses
}).to_csv(
    "support2_artifacts/training_history.csv",
    index=False
)

# 6. Save final evaluation results
final_metrics_df.to_csv(
    "support2_artifacts/test_metrics.csv",
    index=False
)

final_horizon_df.to_csv(
    "support2_artifacts/test_horizons.csv",
    index=False
)

print("All model artifacts saved successfully.\n")

for filename in sorted(
    os.listdir("support2_artifacts")
):
    size = os.path.getsize(
        os.path.join("support2_artifacts", filename)
    )

    print(f"{filename:30s} {size / 1024:.2f} KB")

# 1. Reload model checkpoint
checkpoint = torch.load(
    "support2_artifacts/deepcoxph_model.pt",
    map_location="cpu",
    weights_only=True
)

reloaded_model = DeepCoxPH(
    in_features=checkpoint["in_features"],
    hidden_layers=checkpoint["hidden_layers"],
    dropout=checkpoint["dropout"]
)

reloaded_model.load_state_dict(
    checkpoint["model_state_dict"]
)

reloaded_model.eval()

# 2. Reload preprocessor
reloaded_preprocessor = joblib.load(
    "support2_artifacts/preprocessor.joblib"
)

# 3. Reload baseline hazard
with np.load(
    "support2_artifacts/baseline_hazard.npz"
) as hazard_data:

    reloaded_base_times = hazard_data["base_times"]
    reloaded_base_cumhaz = hazard_data["base_cumhaz"]

# 4. Transform raw test data again
X_reloaded_test = torch.tensor(
    reloaded_preprocessor.transform(X_test_raw),
    dtype=torch.float32
)

# 5. Verify preprocessing consistency
torch.testing.assert_close(
    X_reloaded_test,
    X_final_test,
    rtol=0,
    atol=0
)

print("PASS: Preprocessing consistency")

# 6. Verify risk predictions
with torch.no_grad():

    original_risk = final_model(X_final_test)

    reloaded_risk = reloaded_model(X_reloaded_test)

torch.testing.assert_close(
    original_risk,
    reloaded_risk,
    rtol=1e-6,
    atol=1e-7
)

print("PASS: Risk prediction consistency")

# 7. Verify survival predictions
verification_times = np.array(
    [30, 90, 180, 365, 730]
)

original_survival = predict_survival(
    final_model,
    X_final_test,
    verification_times,
    final_base_times,
    final_base_cumhaz
)

reloaded_survival = predict_survival(
    reloaded_model,
    X_reloaded_test,
    verification_times,
    reloaded_base_times,
    reloaded_base_cumhaz
)

np.testing.assert_allclose(
    original_survival,
    reloaded_survival,
    rtol=1e-6,
    atol=1e-7
)

print("PASS: Survival prediction consistency")

print(
    "Maximum survival prediction difference:",
    np.max(
        np.abs(original_survival - reloaded_survival)
    )
)

print("\nAll reload verification tests passed.")
